//! 异步 OCR 单工作线程模块（带 `screen_epoch` 过期快速跳过）。
//!
//! 为什么把 PP-OCRv4 移出主帧循环到专用后台线程：
//! - 全屏 `det+rec` 单次耗时可达 150~400ms，若在主帧循环同步执行会直接阻塞高危视觉熔断；
//! - 通过 `Arc<AtomicU64>` 共享 `current_epoch`，切屏瞬间就能让排队中的旧屏任务免推理跳过，
//!   并在推理结束后二次核验，避免过期文字回填污染新屏决策；
//! - `in_flight` 硬上限为 2，防止低端机积压多份 12MB 级 RGBA 帧缓冲引发 OOM。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::world::{OcrResultKind, OcrSnapshot};
use crate::perception::ocr::{OcrEngine, OcrError, OcrLine};

/// 最多同时允许 2 个在途 OCR 任务（含正在推理的 1 个 + 排队的 1 个），控制 RGBA 内存峰值。
pub const MAX_IN_FLIGHT: usize = 2;

/// OCR 异步作业类型。
#[derive(Clone, Debug, PartialEq)]
pub enum OcrJobKind {
    /// 裁剪归一化 ROI `[x0, y0, x1, y1]` 执行快速 `rec-only` 识别。
    RecRoi { roi: [f32; 4] },
    /// 全屏 `det + rec` 文本检测与识别（`max_side == 0` 时沿用引擎默认值）。
    DetRec { max_side: u32 },
    /// 裁剪归一化 ROI `[x0, y0, x1, y1]` 后再运行 `det + rec`（加速关卡地图/公招标签/弹窗寻字）。
    DetRecRoi { roi: [f32; 4], max_side: u32 },
    /// 单帧共享同一份 RGBA 批量识别多个带标签 ROI（仅占 1 个 `in_flight` 配额，单个 ROI 失败回填空行不拖垮整批）。
    BatchRecRois { rois: Vec<(String, [f32; 4])> },
}

/// 底层 OCR 执行抽象：生产环境由 `OcrEngine` 实现，单测可注入 Mock 验证异步并发与过期跳过。
pub(crate) trait OcrExecutor: Send + Sync + 'static {
    fn execute(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        kind: &OcrJobKind,
    ) -> Result<OcrResultKind, OcrError>;
}

impl OcrExecutor for OcrEngine {
    fn execute(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        kind: &OcrJobKind,
    ) -> Result<OcrResultKind, OcrError> {
        match kind {
            OcrJobKind::RecRoi { roi } => {
                self.rec_roi_rgba(rgba, w, h, *roi).map(OcrResultKind::Line)
            }
            OcrJobKind::DetRec { max_side } => self
                .detect_and_rec_rgba(rgba, w, h, *max_side)
                .map(OcrResultKind::Boxes),
            OcrJobKind::DetRecRoi { roi, max_side } => self
                .detect_and_rec_roi_rgba(rgba, w, h, *roi, *max_side)
                .map(OcrResultKind::Boxes),
            OcrJobKind::BatchRecRois { rois } => {
                // 逐项隔离识别错误：单个噪声裁剪失败仅回填空行，绝不让 1 个坏框丢弃其余 11 个好框
                let mut out = Vec::with_capacity(rois.len());
                for (tag, roi) in rois {
                    let line = match self.rec_roi_rgba(rgba, w, h, *roi) {
                        Ok(l) => l,
                        Err(_) => OcrLine {
                            text: String::new(),
                            score: 0.0,
                            infer_ms: 0.0,
                        },
                    };
                    out.push((tag.clone(), line));
                }
                Ok(OcrResultKind::BatchLines(out))
            }
        }
    }
}

struct OcrJob {
    request_id: u64,
    screen_epoch: u64,
    captured_at_ms: u64,
    key: String,
    rgba: Arc<Vec<u8>>,
    w: u32,
    h: u32,
    kind: OcrJobKind,
}

enum WorkerMsg {
    Job(OcrJob),
    Shutdown,
}

struct InFlightEntry {
    request_id: u64,
    screen_epoch: u64,
    key: String,
}

/// RAII 守卫：保证任务无论正常完成、推理失败、过期跳过或线程退出，都会立即释放 `in_flight` 槽位。
struct InFlightGuard {
    in_flight: Arc<Mutex<Vec<InFlightEntry>>>,
    request_id: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut guard = self
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|e| e.request_id != self.request_id);
    }
}

/// 异步 OCR 单线程工人：非阻塞提交、按 `screen_epoch` 跳过陈旧推理、按 epoch 过滤回填。
pub struct OcrWorker {
    tx: Mutex<Option<mpsc::Sender<WorkerMsg>>>,
    rx: Mutex<mpsc::Receiver<OcrSnapshot>>,
    current_epoch: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    in_flight: Arc<Mutex<Vec<InFlightEntry>>>,
    next_request_id: AtomicU64,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl OcrWorker {
    /// 基于离线 `OcrEngine` 启动 `mower-ocr` 后台线程。
    pub fn new(engine: Arc<OcrEngine>) -> Self {
        Self::try_new(engine).expect("创建 mower-ocr 后台线程失败")
    }

    /// 可返回线程启动错误的版本，便于需要显式降级处理的调用方使用。
    pub fn try_new(engine: Arc<OcrEngine>) -> std::io::Result<Self> {
        Self::try_with_executor(engine)
    }

    #[cfg(test)]
    pub(crate) fn with_executor(executor: Arc<dyn OcrExecutor>) -> Self {
        Self::try_with_executor(executor).expect("创建 mower-ocr 后台线程失败")
    }

    fn try_with_executor(executor: Arc<dyn OcrExecutor>) -> std::io::Result<Self> {
        let (job_tx, job_rx) = mpsc::channel::<WorkerMsg>();
        let (res_tx, res_rx) = mpsc::channel::<OcrSnapshot>();
        let current_epoch = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(Mutex::new(Vec::<InFlightEntry>::with_capacity(
            MAX_IN_FLIGHT,
        )));

        let worker_epoch = Arc::clone(&current_epoch);
        let worker_shutdown = Arc::clone(&shutdown);
        let worker_in_flight = Arc::clone(&in_flight);

        let handle = thread::Builder::new()
            .name("mower-ocr".into())
            .spawn(move || {
                while let Ok(msg) = job_rx.recv() {
                    let WorkerMsg::Job(job) = msg else {
                        break;
                    };

                    // 任务出队后绑定 RAII 槽位释放，确保任何路径都不泄漏容量配额
                    let _slot_guard = InFlightGuard {
                        in_flight: Arc::clone(&worker_in_flight),
                        request_id: job.request_id,
                    };

                    if worker_shutdown.load(Ordering::Acquire) {
                        break;
                    }

                    // 推理前核对 epoch：若主线程已切屏，直接跳过昂贵的 ONNX 推理
                    if job.screen_epoch != worker_epoch.load(Ordering::Acquire) {
                        continue;
                    }

                    let result = match executor.execute(&job.rgba, job.w, job.h, &job.kind) {
                        Ok(res) => res,
                        Err(_) => continue,
                    };

                    // 推理后再核对一次 epoch，避免耗时期间已切屏的陈旧结果进入回填队列
                    if worker_shutdown.load(Ordering::Acquire)
                        || job.screen_epoch != worker_epoch.load(Ordering::Acquire)
                    {
                        continue;
                    }

                    let snapshot = OcrSnapshot {
                        request_id: job.request_id,
                        screen_epoch: job.screen_epoch,
                        key: job.key,
                        result,
                        collected_at_ms: now_unix_ms(),
                        captured_at_ms: job.captured_at_ms,
                    };
                    if res_tx.send(snapshot).is_err() {
                        break;
                    }
                }
            })?;

        Ok(Self {
            tx: Mutex::new(Some(job_tx)),
            rx: Mutex::new(res_rx),
            current_epoch,
            shutdown,
            in_flight,
            next_request_id: AtomicU64::new(1),
            handle: Mutex::new(Some(handle)),
        })
    }

    /// 通知后台工人当前有效 `screen_epoch` 已变更，立即令旧时代排队任务失效。
    pub fn on_epoch_changed(&self, new_epoch: u64) {
        self.current_epoch.store(new_epoch, Ordering::Release);
    }

    /// 读取工人当前跟踪的 `screen_epoch`。
    pub fn current_epoch(&self) -> u64 {
        self.current_epoch.load(Ordering::Acquire)
    }

    /// 当前在途任务数（含正在推理与排队等待中的任务）。
    pub fn in_flight_len(&self) -> usize {
        self.in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// 非阻塞提交一个异步 OCR 任务，返回分配的 `request_id`。
    ///
    /// 以下情况直接返回 `None`：
    /// - 提交的 `screen_epoch` 已落后于当前 `current_epoch`；
    /// - `in_flight` 中已存在同 `(screen_epoch, key)` 任务（去重）；
    /// - `in_flight` 已达上限 `MAX_IN_FLIGHT`（2），防止帧缓冲积压爆内存；
    /// - 后台线程已关闭。
    pub fn submit(
        &self,
        screen_epoch: u64,
        key: impl Into<String>,
        rgba: Arc<Vec<u8>>,
        w: u32,
        h: u32,
        kind: OcrJobKind,
    ) -> Option<u64> {
        self.submit_at(screen_epoch, key, rgba, w, h, kind, 0)
    }

    /// 非阻塞提交带采图时间戳的异步 OCR 任务（供实时战斗 DP OCR 与批量 ROI 识别使用）。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_at(
        &self,
        screen_epoch: u64,
        key: impl Into<String>,
        rgba: Arc<Vec<u8>>,
        w: u32,
        h: u32,
        kind: OcrJobKind,
        captured_at_ms: u64,
    ) -> Option<u64> {
        let cur = self.current_epoch.load(Ordering::Acquire);
        if screen_epoch < cur {
            return None;
        }
        if screen_epoch > cur {
            self.current_epoch.fetch_max(screen_epoch, Ordering::AcqRel);
        }

        let key = key.into();
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);

        {
            let mut in_flight = self
                .in_flight
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if in_flight.len() >= MAX_IN_FLIGHT {
                return None;
            }
            if in_flight
                .iter()
                .any(|e| e.screen_epoch == screen_epoch && e.key == key)
            {
                return None;
            }
            in_flight.push(InFlightEntry {
                request_id,
                screen_epoch,
                key: key.clone(),
            });
        }

        let job = OcrJob {
            request_id,
            screen_epoch,
            captured_at_ms,
            key,
            rgba,
            w,
            h,
            kind,
        };

        let sent = {
            let tx_guard = self
                .tx
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tx_guard
                .as_ref()
                .is_some_and(|tx| tx.send(WorkerMsg::Job(job)).is_ok())
        };

        if !sent {
            let mut in_flight = self
                .in_flight
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            in_flight.retain(|e| e.request_id != request_id);
            return None;
        }

        Some(request_id)
    }

    /// 非阻塞取回所有与 `current_epoch` 匹配的有效 OCR 快照，自动丢弃过期 epoch 的结果。
    pub fn drain_valid(&self, current_epoch: u64) -> Vec<OcrSnapshot> {
        let rx = self
            .rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut valid = Vec::new();
        while let Ok(snap) = rx.try_recv() {
            if snap.screen_epoch == current_epoch {
                valid.push(snap);
            }
        }
        valid
    }
}

impl Drop for OcrWorker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(tx) = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            let _ = tx.send(WorkerMsg::Shutdown);
        }
        if let Some(handle) = self
            .handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Condvar;
    use std::time::{Duration, Instant};

    use crate::perception::ocr::{OcrBox, OcrLine};

    use super::*;

    struct SimpleMockExecutor {
        calls: Arc<AtomicUsize>,
    }

    impl OcrExecutor for SimpleMockExecutor {
        fn execute(
            &self,
            _rgba: &[u8],
            _w: u32,
            _h: u32,
            kind: &OcrJobKind,
        ) -> Result<OcrResultKind, OcrError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match kind {
                OcrJobKind::RecRoi { .. } => Ok(OcrResultKind::Line(OcrLine {
                    text: "98/135".into(),
                    score: 0.99,
                    infer_ms: 3.5,
                })),
                OcrJobKind::DetRec { .. } | OcrJobKind::DetRecRoi { .. } => {
                    Ok(OcrResultKind::Boxes(vec![OcrBox {
                    text: "开始行动".into(),
                    score: 0.97,
                    x0: 0.8,
                    y0: 0.8,
                    x1: 0.95,
                    y1: 0.92,
                    cx: 0.875,
                    cy: 0.86,
                }]))
                }
                OcrJobKind::BatchRecRois { rois } => {
                    let mut out = Vec::with_capacity(rois.len());
                    for (tag, _) in rois {
                        // 模拟 1 个噪声 ROI 失败回填空行，其余 ROI 正常返回
                        let line = if tag == "bad_roi" {
                            OcrLine {
                                text: String::new(),
                                score: 0.0,
                                infer_ms: 0.0,
                            }
                        } else {
                            OcrLine {
                                text: format!("txt-{tag}"),
                                score: 0.96,
                                infer_ms: 2.0,
                            }
                        };
                        out.push((tag.clone(), line));
                    }
                    Ok(OcrResultKind::BatchLines(out))
                }
            }
        }
    }

    /// 带闸门的 Mock：首次调用先通知主线程“已进入推理”，再阻塞等待主线程放行。
    struct GatedMockExecutor {
        entered: Arc<(Mutex<usize>, Condvar)>,
        gate: Arc<(Mutex<bool>, Condvar)>,
        calls: Arc<AtomicUsize>,
    }

    impl OcrExecutor for GatedMockExecutor {
        fn execute(
            &self,
            _rgba: &[u8],
            _w: u32,
            _h: u32,
            _kind: &OcrJobKind,
        ) -> Result<OcrResultKind, OcrError> {
            let call_idx = self.calls.fetch_add(1, Ordering::SeqCst);
            {
                let (lock, cvar) = &*self.entered;
                let mut count = lock.lock().unwrap();
                *count += 1;
                cvar.notify_all();
            }
            if call_idx == 0 {
                let (lock, cvar) = &*self.gate;
                let mut open = lock.lock().unwrap();
                while !*open {
                    open = cvar.wait(open).unwrap();
                }
            }
            Ok(OcrResultKind::Line(OcrLine {
                text: format!("call-{call_idx}"),
                score: 0.95,
                infer_ms: 1.0,
            }))
        }
    }

    fn wait_until<F: FnMut() -> bool>(timeout: Duration, mut cond: F) {
        let deadline = Instant::now() + timeout;
        while !cond() {
            assert!(Instant::now() < deadline, "等待异步条件超时");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn dummy_frame() -> Arc<Vec<u8>> {
        Arc::new(vec![0u8; 16 * 16 * 4])
    }

    #[test]
    fn async_submit_and_drain_valid_results() {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = OcrWorker::with_executor(Arc::new(SimpleMockExecutor {
            calls: Arc::clone(&calls),
        }));
        worker.on_epoch_changed(5);

        let id1 = worker
            .submit(
                5,
                "sanity",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .expect("应成功提交 RecRoi");
        let id2 = worker
            .submit(
                5,
                "full_screen",
                dummy_frame(),
                16,
                16,
                OcrJobKind::DetRec { max_side: 960 },
            )
            .expect("应成功提交 DetRec");
        assert!(id2 > id1);

        let mut collected = Vec::new();
        wait_until(Duration::from_secs(2), || {
            collected.extend(worker.drain_valid(5));
            collected.len() == 2
        });

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let sanity = collected.iter().find(|s| s.key == "sanity").unwrap();
        assert_eq!(sanity.request_id, id1);
        assert_eq!(sanity.screen_epoch, 5);
        assert_eq!(sanity.as_line().unwrap().text, "98/135");

        let full = collected.iter().find(|s| s.key == "full_screen").unwrap();
        assert_eq!(full.request_id, id2);
        assert_eq!(full.as_boxes().unwrap()[0].text, "开始行动");
    }

    #[test]
    fn stale_epoch_skips_queued_inference_and_drops_in_progress_result() {
        let entered = Arc::new((Mutex::new(0usize), Condvar::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let calls = Arc::new(AtomicUsize::new(0));

        let worker = OcrWorker::with_executor(Arc::new(GatedMockExecutor {
            entered: Arc::clone(&entered),
            gate: Arc::clone(&gate),
            calls: Arc::clone(&calls),
        }));
        worker.on_epoch_changed(1);

        // 任务 1 进入后台推理后被闸门卡住
        assert!(worker
            .submit(
                1,
                "blocker",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());

        // 等待后台线程确已开始执行任务 1
        {
            let (lock, cvar) = &*entered;
            let mut count = lock.lock().unwrap();
            while *count < 1 {
                count = cvar.wait(count).unwrap();
            }
        }

        // 任务 2 在队列中等待（同为旧 epoch=1）
        assert!(worker
            .submit(
                1,
                "queued_stale",
                dummy_frame(),
                16,
                16,
                OcrJobKind::DetRec { max_side: 640 },
            )
            .is_some());

        // 主线程切屏到 epoch=2，随后放行闸门
        worker.on_epoch_changed(2);
        {
            let (lock, cvar) = &*gate;
            let mut open = lock.lock().unwrap();
            *open = true;
            cvar.notify_all();
        }

        // 等待两个旧任务彻底退出 in_flight
        wait_until(Duration::from_secs(2), || worker.in_flight_len() == 0);

        // 任务 2 必须在推理前即被跳过，因此底层执行器仅被调用 1 次（只有任务 1）
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // 任务 1 推理完二次核对发现已过期，也不得推回结果
        assert!(worker.drain_valid(1).is_empty());
        assert!(worker.drain_valid(2).is_empty());
    }

    #[test]
    fn dedup_same_epoch_key_and_enforce_capacity_two() {
        let entered = Arc::new((Mutex::new(0usize), Condvar::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let calls = Arc::new(AtomicUsize::new(0));

        let worker = OcrWorker::with_executor(Arc::new(GatedMockExecutor {
            entered: Arc::clone(&entered),
            gate: Arc::clone(&gate),
            calls,
        }));
        worker.on_epoch_changed(3);

        assert!(worker
            .submit(
                3,
                "k1",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());

        // 同 (epoch, key) 去重拒绝
        assert!(worker
            .submit(
                3,
                "k1",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_none());

        // 第 2 个不同 key 允许入队，占满容量 2
        assert!(worker
            .submit(
                3,
                "k2",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());

        // 第 3 个任务因容量满被拒绝
        assert!(worker
            .submit(
                3,
                "k3",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_none());

        // 放行并回收全部结果
        {
            let (lock, cvar) = &*gate;
            let mut open = lock.lock().unwrap();
            *open = true;
            cvar.notify_all();
        }
        wait_until(Duration::from_secs(2), || worker.in_flight_len() == 0);
        let snaps = worker.drain_valid(3);
        assert_eq!(snaps.len(), 2);
    }

    #[test]
    fn drain_valid_drops_results_from_older_epoch() {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = OcrWorker::with_executor(Arc::new(SimpleMockExecutor { calls }));
        worker.on_epoch_changed(1);

        assert!(worker
            .submit(
                1,
                "sanity",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());
        wait_until(Duration::from_secs(2), || worker.in_flight_len() == 0);

        // 在未取回前切到 epoch=2，旧结果应被 drain_valid 自动过滤丢弃
        worker.on_epoch_changed(2);
        assert!(worker.drain_valid(2).is_empty());
        assert!(worker.drain_valid(1).is_empty());
    }

    #[test]
    fn drop_shuts_down_worker_without_running_queued_jobs() {
        let entered = Arc::new((Mutex::new(0usize), Condvar::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let calls = Arc::new(AtomicUsize::new(0));

        let worker = OcrWorker::with_executor(Arc::new(GatedMockExecutor {
            entered: Arc::clone(&entered),
            gate: Arc::clone(&gate),
            calls: Arc::clone(&calls),
        }));
        worker.on_epoch_changed(1);

        assert!(worker
            .submit(
                1,
                "first",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());
        {
            let (lock, cvar) = &*entered;
            let mut count = lock.lock().unwrap();
            while *count < 1 {
                count = cvar.wait(count).unwrap();
            }
        }
        assert!(worker
            .submit(
                1,
                "second_queued",
                dummy_frame(),
                16,
                16,
                OcrJobKind::RecRoi {
                    roi: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .is_some());

        // 另起线程稍后放行闸门，同时主线程立即 drop(worker) 验证优雅退出
        let gate_unblock = Arc::clone(&gate);
        let unblocker = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let (lock, cvar) = &*gate_unblock;
            let mut open = lock.lock().unwrap();
            *open = true;
            cvar.notify_all();
        });

        drop(worker);
        unblocker.join().unwrap();

        // 排队中的第 2 个任务因 shutdown 标志已置位，不应被执行
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn batch_rec_rois_runs_12_rois_in_single_in_flight_slot_with_partial_fallback_and_epoch_skip() {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = OcrWorker::with_executor(Arc::new(SimpleMockExecutor {
            calls: Arc::clone(&calls),
        }));
        worker.on_epoch_changed(7);

        // 12 个带标签 ROI（其中 1 个模拟损坏返回空行）仅占 1 个在途任务并保留 captured_at_ms
        let mut rois = Vec::with_capacity(12);
        for i in 0..12usize {
            let tag = if i == 5 {
                "bad_roi".to_string()
            } else {
                format!("slot_{i}")
            };
            rois.push((tag, [0.05, 0.05, 0.5, 0.5]));
        }
        let req_id = worker
            .submit_at(
                7,
                "squad_batch",
                dummy_frame(),
                16,
                16,
                OcrJobKind::BatchRecRois { rois: rois.clone() },
                123_456,
            )
            .expect("BatchRecRois 应仅占 1 槽成功入队");

        let mut collected = Vec::new();
        wait_until(Duration::from_secs(2), || {
            collected.extend(worker.drain_valid(7));
            collected.len() == 1
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let snap = &collected[0];
        assert_eq!(snap.request_id, req_id);
        assert_eq!(snap.captured_at_ms, 123_456);
        let lines = snap.as_batch_lines().expect("应为 BatchLines 载荷");
        assert_eq!(lines.len(), 12);
        assert_eq!(lines[5].0, "bad_roi");
        assert!(lines[5].1.text.is_empty());
        assert_eq!(lines[5].1.score, 0.0);
        assert_eq!(lines[0].1.text, "txt-slot_0");
        assert_eq!(lines[11].1.text, "txt-slot_11");

        // 过期的 screen_epoch 提交直接被拒绝，不触发推理
        worker.on_epoch_changed(8);
        assert!(worker
            .submit_at(
                7,
                "stale_batch",
                dummy_frame(),
                16,
                16,
                OcrJobKind::BatchRecRois { rois },
                123_999,
            )
            .is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

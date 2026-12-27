//! 轻量化环形事件回放日志（`EventLog`，零像素、确定性 JSONL 回放）。
//!
//! 为什么用 `SessionHeader + VecDeque<LogEntry> + TaskCheckpoint` 记录决策事件：
//! - 不存任何原始像素，常驻内存仅数十 KB（默认保留最近 600 条事件，约 2.5 分钟 @ 4fps）；
//! - 完整记录 `DailyPlan`、初始 `AccountLedger`、每帧 `frame_w/h`、`drained_ocr`（含 `OcrBox` 坐标）、
//!   `SetForeground` 与 `Resync` 非帧事件，在 `FAIL_SAFE` 落盘后可在纯 Rust 单测中 100% 离线复现真机现场；
//! - 任务推进时追加 `TaskCheckpoint`，即便长跑发生环形覆盖，也能定位当前段起始任务索引与账本快照。

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::engine::nav::ScreenGraph;
use crate::engine::pipeline::PipelineEngine;
use crate::engine::safety::{ActionGuard, SafetyPreGate};
use crate::engine::task::DailyPlan;
use crate::engine::world::{AccountLedger, LocalProbes, OcrSnapshot, UiFlags, WorldState};
use crate::perception::motion::MotionState;
use crate::tasks::build_tasks;
use crate::types::StopReason;
use crate::Action;

/// 环形日志默认容量（约 2.5 分钟 @ 4fps，内存占用 < 256 KB）。
pub const DEFAULT_EVENT_LOG_CAPACITY: usize = 600;
/// 事件日志 JSONL 格式版本号。
pub const EVENT_LOG_SCHEMA_VERSION: u32 = 1;

/// 始终置于 JSONL 第一行的会话头（不受环形覆盖影响）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionHeader {
    pub schema_version: u32,
    pub started_at_ms: u64,
    pub plan: DailyPlan,
    pub initial_ledger: AccountLedger,
    /// 记录是否因超过容量丢弃过早期事件（供回放器判断是否从头完整复现）。
    pub truncated: bool,
}

/// 环形事件流条目（每行 1 条 JSON）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LogEntry {
    Frame {
        now_ms: u64,
        frame_w: u32,
        frame_h: u32,
        stable_screen: Option<String>,
        screen_epoch: u64,
        screen_entered_ms: u64,
        raw_screen: Option<String>,
        raw_similarity: f32,
        danger_now: bool,
        flags: UiFlags,
        motion: MotionState,
        #[serde(default)]
        probes: LocalProbes,
        drained_ocr: Vec<OcrSnapshot>,
        task_id: String,
        task_index: usize,
        status_glyph: String,
        action: Action,
        stop: Option<StopReason>,
        note: String,
    },
    SetForeground {
        now_ms: u64,
        in_foreground: bool,
    },
    Resync {
        now_ms: u64,
    },
    TaskCheckpoint {
        now_ms: u64,
        task_index: usize,
        ledger: AccountLedger,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum JsonlLine {
    Header(SessionHeader),
    Event(LogEntry),
}

/// 固定容量环形决策事件日志。
#[derive(Clone, Debug)]
pub struct EventLog {
    header: SessionHeader,
    capacity: usize,
    entries: VecDeque<LogEntry>,
}

impl EventLog {
    /// 使用默认容量（600 条）初始化环形事件日志。
    pub fn new(plan: DailyPlan, initial_ledger: AccountLedger, started_at_ms: u64) -> Self {
        Self::with_capacity(
            plan,
            initial_ledger,
            started_at_ms,
            DEFAULT_EVENT_LOG_CAPACITY,
        )
    }

    /// 使用自定义容量初始化环形事件日志。
    pub fn with_capacity(
        plan: DailyPlan,
        initial_ledger: AccountLedger,
        started_at_ms: u64,
        capacity: usize,
    ) -> Self {
        let cap = capacity.max(1);
        Self {
            header: SessionHeader {
                schema_version: EVENT_LOG_SCHEMA_VERSION,
                started_at_ms,
                plan,
                initial_ledger,
                truncated: false,
            },
            capacity: cap,
            entries: VecDeque::with_capacity(cap.min(DEFAULT_EVENT_LOG_CAPACITY)),
        }
    }

    /// 追加一条事件；超出容量时弹出最旧一条并标记 `truncated = true`。
    pub fn push(&mut self, entry: LogEntry) {
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
            self.header.truncated = true;
        }
        self.entries.push_back(entry);
    }

    /// 当前已缓存事件数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 导出紧凑 JSONL（首行为 `Header`，后续每行 1 条 `Event`），供真机故障落盘与离线回放。
    pub fn export_jsonl(&self) -> String {
        let mut out = String::with_capacity(256 + self.entries.len() * 220);
        if let Ok(h) = serde_json::to_string(&JsonlLine::Header(self.header.clone())) {
            out.push_str(&h);
            out.push('\n');
        }
        for entry in &self.entries {
            if let Ok(line) = serde_json::to_string(&JsonlLine::Event(entry.clone())) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        out
    }
}

/// 离线回放结果报告。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    pub frames_replayed: usize,
    pub mismatches: Vec<String>,
    pub final_done: bool,
    pub final_stop: Option<StopReason>,
}

/// 从 JSONL 字符串离线重建 `PipelineEngine` 并逐事件回放校验决策一致性。
///
/// 仅适用于未截断（`header.truncated == false`）的完整会话日志；若日志曾截断将返回错误提示。
pub fn replay_event_log_jsonl(jsonl: &str) -> Result<ReplayReport, String> {
    let mut lines = jsonl.lines().filter(|l| !l.trim().is_empty());
    let first = lines.next().ok_or_else(|| "事件日志为空".to_string())?;
    let header = match serde_json::from_str::<JsonlLine>(first)
        .map_err(|e| format!("解析 SessionHeader 失败: {e}"))?
    {
        JsonlLine::Header(h) => h,
        JsonlLine::Event(_) => return Err("首行必须是 Header 记录".into()),
    };
    if header.truncated {
        return Err("事件日志已发生环形截断，无法从头完整重放".into());
    }

    let tasks = build_tasks(&header.plan);
    let mut engine = PipelineEngine::new(
        tasks,
        ScreenGraph::arknights_default(),
        SafetyPreGate::new(),
        ActionGuard::new(),
        header.initial_ledger,
    );
    let mut world = WorldState {
        now_ms: header.started_at_ms,
        ..Default::default()
    };

    let mut frames_replayed = 0usize;
    let mut mismatches = Vec::new();
    let mut final_done = false;
    let mut final_stop = None;

    for (idx, raw) in lines.enumerate() {
        let ev = match serde_json::from_str::<JsonlLine>(raw)
            .map_err(|e| format!("第 {} 行事件解析失败: {e}", idx + 2))?
        {
            JsonlLine::Event(e) => e,
            JsonlLine::Header(_) => continue,
        };
        match ev {
            LogEntry::SetForeground { in_foreground, .. } => {
                engine.set_target_in_foreground(in_foreground);
            }
            LogEntry::Resync { now_ms } => {
                world.stable_screen = None;
                world.prune_stale_ocr();
                engine.on_resync(now_ms);
            }
            LogEntry::TaskCheckpoint { .. } => {}
            LogEntry::Frame {
                now_ms,
                frame_w,
                frame_h,
                stable_screen,
                screen_epoch,
                screen_entered_ms,
                raw_screen,
                raw_similarity,
                danger_now,
                flags,
                motion,
                probes,
                drained_ocr,
                action: recorded_action,
                stop: recorded_stop,
                ..
            } => {
                world.now_ms = now_ms;
                world.frame_w = frame_w;
                world.frame_h = frame_h;
                world.stable_screen = stable_screen;
                world.screen_epoch = screen_epoch;
                world.screen_entered_ms = screen_entered_ms;
                world.raw_screen = raw_screen;
                world.raw_similarity = raw_similarity;
                world.danger_now = danger_now;
                world.flags = flags;
                world.motion = motion;
                world.probes = probes;
                world.prune_stale_ocr();
                for snap in drained_ocr {
                    world.insert_ocr(snap);
                }

                let tick = engine.tick(&world);
                frames_replayed += 1;
                final_done = tick.done;
                final_stop = tick.stop;

                if !actions_approx_eq(tick.action, recorded_action) || tick.stop != recorded_stop {
                    mismatches.push(format!(
                        "frame#{frames_replayed} @ {now_ms}ms: expected action={recorded_action:?} stop={recorded_stop:?}, got action={:?} stop={:?}",
                        tick.action, tick.stop
                    ));
                }
            }
        }
    }

    Ok(ReplayReport {
        frames_replayed,
        mismatches,
        final_done,
        final_stop,
    })
}

/// 比较回放动作与录制动作是否等价（容忍 `serde_json` f64 十进制往返的 `1e-9` 浮点尾差）。
fn actions_approx_eq(a: Action, b: Action) -> bool {
    const EPS: f64 = 1e-9;
    match (a, b) {
        (Action::Tap { x: x1, y: y1 }, Action::Tap { x: x2, y: y2 }) => {
            (x1 - x2).abs() <= EPS && (y1 - y2).abs() <= EPS
        }
        (
            Action::Swipe {
                x0: a0,
                y0: b0,
                x1: a1,
                y1: b1,
                ms: m1,
            },
            Action::Swipe {
                x0: c0,
                y0: d0,
                x1: c1,
                y1: d1,
                ms: m2,
            },
        ) => {
            m1 == m2
                && (a0 - c0).abs() <= EPS
                && (b0 - d0).abs() <= EPS
                && (a1 - c1).abs() <= EPS
                && (b1 - d1).abs() <= EPS
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::task::TaskConfig;

    #[test]
    fn event_log_exports_and_replays_bit_exactly() {
        let plan = DailyPlan {
            tasks: vec![TaskConfig::CheckinMailMissions {
                enabled: true,
                claim_mail: true,
                claim_missions: false,
            }],
            shadow_mode: false,
        };
        let initial_ledger = AccountLedger::default();
        let mut log = EventLog::new(plan.clone(), initial_ledger.clone(), 0);
        let mut engine = PipelineEngine::new(
            build_tasks(&plan),
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            initial_ledger,
        );
        let mut world = WorldState {
            frame_w: 2400,
            frame_h: 1080,
            motion: MotionState {
                changed_ratio: 0.0,
                still_for_ms: 400,
                is_settled: true,
            },
            ..Default::default()
        };

        // 模拟真实帧序列：公告弹窗(L1) → 切后台挂起 → 恢复重同步 → 主页导航 → 邮件一键领取 → 奖励弹窗 → 完成
        let steps: Vec<(u64, Option<&str>, u64)> = vec![
            (1_000, Some("announcement"), 1),
            (2_500, Some("home"), 2),
        ];
        for (now, scr, ep) in steps {
            world.now_ms = now;
            world.stable_screen = scr.map(str::to_string);
            world.screen_epoch = ep;
            world.screen_entered_ms = now;
            let tick = engine.tick(&world);
            log.push(LogEntry::Frame {
                now_ms: now,
                frame_w: world.frame_w,
                frame_h: world.frame_h,
                stable_screen: world.stable_screen.clone(),
                screen_epoch: ep,
                screen_entered_ms: now,
                raw_screen: world.stable_screen.clone(),
                raw_similarity: 0.92,
                danger_now: false,
                flags: world.flags,
                motion: world.motion,
                probes: world.probes,
                drained_ocr: Vec::new(),
                task_id: tick.task_id,
                task_index: tick.task_index,
                status_glyph: tick.status_glyph,
                action: tick.action,
                stop: tick.stop,
                note: tick.note,
            });
        }

        // 切后台再恢复重同步
        engine.set_target_in_foreground(false);
        log.push(LogEntry::SetForeground {
            now_ms: 3_000,
            in_foreground: false,
        });
        world.now_ms = 3_200;
        let held = engine.tick(&world);
        log.push(LogEntry::Frame {
            now_ms: 3_200,
            frame_w: world.frame_w,
            frame_h: world.frame_h,
            stable_screen: world.stable_screen.clone(),
            screen_epoch: 2,
            screen_entered_ms: 2_500,
            raw_screen: world.stable_screen.clone(),
            raw_similarity: 0.92,
            danger_now: false,
            flags: world.flags,
            motion: world.motion,
            probes: world.probes,
            drained_ocr: Vec::new(),
            task_id: held.task_id,
            task_index: held.task_index,
            status_glyph: held.status_glyph,
            action: held.action,
            stop: held.stop,
            note: held.note,
        });

        engine.set_target_in_foreground(true);
        log.push(LogEntry::SetForeground {
            now_ms: 4_000,
            in_foreground: true,
        });
        engine.on_resync(4_000);
        log.push(LogEntry::Resync { now_ms: 4_000 });

        for (now, scr, ep) in [
            (4_500, Some("mail"), 3),
            (5_500, Some("reward_popup"), 4),
            (7_000, Some("mail"), 5),
        ] {
            world.now_ms = now;
            world.stable_screen = scr.map(str::to_string);
            world.screen_epoch = ep;
            world.screen_entered_ms = now;
            let tick = engine.tick(&world);
            log.push(LogEntry::Frame {
                now_ms: now,
                frame_w: world.frame_w,
                frame_h: world.frame_h,
                stable_screen: world.stable_screen.clone(),
                screen_epoch: ep,
                screen_entered_ms: now,
                raw_screen: world.stable_screen.clone(),
                raw_similarity: 0.95,
                danger_now: false,
                flags: world.flags,
                motion: world.motion,
                probes: world.probes,
                drained_ocr: Vec::new(),
                task_id: tick.task_id,
                task_index: tick.task_index,
                status_glyph: tick.status_glyph,
                action: tick.action,
                stop: tick.stop,
                note: tick.note,
            });
        }

        let jsonl = log.export_jsonl();
        let report = replay_event_log_jsonl(&jsonl).expect("离线回放不应失败");
        assert_eq!(report.frames_replayed, 6);
        assert!(
            report.mismatches.is_empty(),
            "回放出现分歧: {:?}",
            report.mismatches
        );
        assert!(report.final_done);
        assert_eq!(report.final_stop, Some(StopReason::RoundsDone));
    }

    #[test]
    fn ring_buffer_caps_memory_and_marks_truncated() {
        let mut log = EventLog::with_capacity(DailyPlan::default(), AccountLedger::default(), 0, 3);
        for i in 0..5u64 {
            log.push(LogEntry::Resync { now_ms: i * 100 });
        }
        assert_eq!(log.len(), 3);
        let jsonl = log.export_jsonl();
        let err = replay_event_log_jsonl(&jsonl).unwrap_err();
        assert!(err.contains("截断"));
    }

    /// 按需离线复现真机导出的 `fail_*_events.jsonl`：
    /// `MOWER_REPLAY_JSONL=/path/to/fail_events.jsonl cargo test replay_real_device_jsonl -- --nocapture`
    #[test]
    fn replay_real_device_jsonl_when_env_set() {
        let Ok(path) = std::env::var("MOWER_REPLAY_JSONL") else {
            return;
        };
        let content = std::fs::read_to_string(&path).expect("读取 MOWER_REPLAY_JSONL 失败");
        let report = replay_event_log_jsonl(&content).expect("真机事件日志离线回放失败");
        eprintln!(
            "replayed {} frames, mismatches={}, done={}, stop={:?}",
            report.frames_replayed,
            report.mismatches.len(),
            report.final_done,
            report.final_stop
        );
        assert!(
            report.mismatches.is_empty(),
            "真机事件日志回放存在分歧: {:?}",
            report.mismatches
        );
        assert!(report.frames_replayed > 0);
    }
}

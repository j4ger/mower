//! 公开招募自动化子状态机（`RecruitTask`）。
//!
//! 为什么公招需要独立强类型多阶段状态机 + 非阻塞 `AttentionItem` 保留策略：
//! - 公开招募包含 4 个独立槽位，需要依次执行「大厅扫菜 → 收菜/跳动画 → 进空槽读 5 词条 → 组合决策 → 调时长确认」；
//! - 遇到「高级资深干员」「资深干员」或 5★+ 稀有保底时，绝不能替用户刷新或盲目提交，
//!   同时也不应把整条日常流水线直接停死——正确做法是写入一条 `AttentionLevel::Highlight` 关注项、
//!   发出 `Action::Back` 保留该槽位，继续处理其余槽位与后续日常任务！

pub mod data;
pub mod solver;

use crate::engine::task::{DailyTask, Expect, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::types::{FrameRateMode, Pos, NAV_BASE_H, NAV_BASE_W};
use crate::perception::ocr::OcrBox;
use crate::tasks::recruit::solver::{decide_recruit, normalize_tag, RecruitDecision, RecruitDuration};
use crate::Action;

/// 公招大厅 4 槽位扫描 OCR 键。
pub const OCR_KEY_RECRUIT_LOBBY: &str = "recruit_lobby";
/// 公招大厅 4 槽位全区 ROI（覆盖 2×2 网格所有槽位按钮）。
pub const RECRUIT_LOBBY_ROI: [f32; 4] = [0.04, 0.16, 0.96, 0.92];
/// 选词条界面 5 个标签按钮区域 OCR 键。
pub const OCR_KEY_RECRUIT_TAGS: &str = "recruit_tags";
/// 选词条界面 5 标签按钮区 ROI（按 Unity CanvasScaler 居中面板标定）。
pub const RECRUIT_TAGS_ROI: [f32; 4] = [0.22, 0.44, 0.78, 0.76];
/// 公招局部 `DetRec` 长边上限。
pub const RECRUIT_OCR_MAX_SIDE: u32 = 768;

const NAV_TIMEOUT_MS: u64 = 25_000;
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
const MAX_SLOT_COUNT: usize = 4;
/// 单个槽位最多尝试点入次数，防止招聘许可不足时反复点空槽死循环。
const MAX_ENTER_RETRIES: u8 = 2;

/// 选词条界面的交互步骤明细，承载在 `RecruitPhase::ApplyCombo` 中。
struct ComboExecution {
    /// 需依次点击的标签 `(规范标签名, cx, cy)`。
    tag_taps: Vec<(String, f64, f64)>,
    /// 已完成点击的标签数量。
    next_tag_idx: usize,
    /// 时长调整按钮点击序列（9:00 = 1 次「时-」；3:50 = 2 次「时+」+ 5 次「分+」）。
    duration_taps: Vec<(Pos, &'static str)>,
    /// 已完成的时长调整点击次数。
    next_duration_idx: usize,
    /// 是否已点击右下角「✓」提交招募。
    confirm_sent: bool,
    /// 刷新模式下是否已点击「刷新标签」按钮。
    refresh_sent: bool,
}

/// 公开招募强类型阶段。
enum RecruitPhase {
    /// 导航至 `recruit` 大厅。
    NavToRecruit,
    /// 在 `recruit` 大厅扫描 4 个槽位，优先收菜再进空槽。
    ScanLobby,
    /// 进入第 `slot_idx` 槽位的选词条页，等待 OCR 读取 5 个词条并决策。
    InspectSlot { slot_idx: usize, enter_retries: u8 },
    /// 按 `RecruitDecision` 执行点选标签、调时长并确认，或刷新标签。
    ApplyCombo {
        slot_idx: usize,
        decision: RecruitDecision,
        exec: ComboExecution,
    },
    /// 所有目标槽位处理完毕。
    Done,
}

/// 公开招募自动化任务。
pub struct RecruitTask {
    max_slots: usize,
    allow_refresh: bool,

    phase: RecruitPhase,
    handled_slots: [bool; MAX_SLOT_COUNT],
    refreshed_slots: [bool; MAX_SLOT_COUNT],
    claimed_count: u32,
    recruited_count: u32,
    preserved_count: u32,

    /// 已消费的 `(screen_epoch, request_id)`，避免同屏状态更新后复用陈旧 OCR 框。
    consumed_lobby_ocr: Option<(u64, u64)>,
    consumed_tags_ocr: Option<(u64, u64)>,
    ocr_wait_since_ms: Option<u64>,
}

impl RecruitTask {
    /// 构造公开招募任务。`max_slots` 自动夹紧到 `1..=4`。
    pub fn new(max_slots: u8, allow_refresh: bool) -> Self {
        let clamped = (max_slots as usize).clamp(1, MAX_SLOT_COUNT);
        Self {
            max_slots: clamped,
            allow_refresh,
            phase: RecruitPhase::NavToRecruit,
            handled_slots: [false; MAX_SLOT_COUNT],
            refreshed_slots: [false; MAX_SLOT_COUNT],
            claimed_count: 0,
            recruited_count: 0,
            preserved_count: 0,
            consumed_lobby_ocr: None,
            consumed_tags_ocr: None,
            ocr_wait_since_ms: None,
        }
    }

    /// 已被保留（含高资/资深/5★+ 保底）的槽位数量。
    pub fn preserved_count(&self) -> u32 {
        self.preserved_count
    }

    /// 已成功发起招募的槽位数量。
    pub fn recruited_count(&self) -> u32 {
        self.recruited_count
    }

    fn safe_frame(world: &WorldState) -> (u32, u32) {
        if world.frame_w == 0 || world.frame_h == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            (world.frame_w, world.frame_h)
        }
    }

    /// 按 2×2 网格象限将大厅中 OCR 框坐标映射到 `0..4` 槽位索引。
    fn slot_index_from_xy(cx: f32, cy: f32) -> usize {
        let col = usize::from(cx >= 0.50);
        let row = usize::from(cy >= 0.54);
        row * 2 + col
    }

    /// 按 Unity `CanvasScaler` 标定的 4 个空槽位备用锚点（用于辅助定位校验）。
    fn slot_fallback_anchor(slot_idx: usize) -> Pos {
        match slot_idx {
            0 => Pos::Rel {
                anchor: "lc",
                dx: 420,
                dy: -160,
            },
            1 => Pos::Rel {
                anchor: "rc",
                dx: -420,
                dy: -160,
            },
            2 => Pos::Rel {
                anchor: "lc",
                dx: 420,
                dy: 200,
            },
            _ => Pos::Rel {
                anchor: "rc",
                dx: -420,
                dy: 200,
            },
        }
    }

    /// 生成从默认 `01:00` 调整到目标招募时长的点击序列。
    fn duration_taps_for(duration: &RecruitDuration) -> Vec<(Pos, &'static str)> {
        // 选词条页默认 01:00：
        // - 9:00 只需点 1 次「时-」即可环绕到 09:00；
        // - 3:50 需要点 2 次「时+」（01→03）+ 5 次「分+」（00→50）。
        let hour_minus = Pos::Rel {
            anchor: "cc",
            dx: -175,
            dy: -115,
        };
        let hour_plus = Pos::Rel {
            anchor: "cc",
            dx: -175,
            dy: -265,
        };
        let min_plus = Pos::Rel {
            anchor: "cc",
            dx: 45,
            dy: -265,
        };
        match duration {
            RecruitDuration::H9_00 => vec![(hour_minus, "调时长：时-（01:00 → 09:00）")],
            RecruitDuration::H3_50 => vec![
                (hour_plus, "调时长：时+（1/2）"),
                (hour_plus, "调时长：时+（2/2）"),
                (min_plus, "调时长：分+（1/5）"),
                (min_plus, "调时长：分+（2/5）"),
                (min_plus, "调时长：分+（3/5）"),
                (min_plus, "调时长：分+（4/5）"),
                (min_plus, "调时长：分+（5/5）"),
            ],
        }
    }

    fn finish_summary(&self) -> String {
        format!(
            "公招完成：收菜 {} / 招募 {} / 保留稀有 {}",
            self.claimed_count, self.recruited_count, self.preserved_count
        )
    }

    /// 处理收菜过程中出现的跳动画与新干员结算页。
    fn maybe_handle_claim_overlay(&self, world: &WorldState) -> Option<TaskStep> {
        let (fw, fh) = Self::safe_frame(world);
        match world.stable_screen.as_deref() {
            Some("recruit_skip") => {
                let (x, y) = Pos::Rel {
                    anchor: "rt",
                    dx: -110,
                    dy: 65,
                }
                .resolve(fw, fh);
                Some(TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["recruit_result", "recruit"]),
                    timeout_ms: 3_500,
                    label: "点击跳过公开招募寻访动画".into(),
                })
            }
            Some("recruit_result" | "reward_popup") => {
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 180,
                }
                .resolve(fw, fh);
                Some(TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["recruit", "recruit_skip"]),
                    timeout_ms: 3_000,
                    label: "确认公开招募干员结果".into(),
                })
            }
            _ => None,
        }
    }

    fn handle_nav(&mut self, world: &WorldState) -> TaskStep {
        if let Some(step) = self.maybe_handle_claim_overlay(world) {
            return step;
        }
        if world.stable_screen.as_deref() == Some("recruit") {
            self.phase = RecruitPhase::ScanLobby;
            return self.handle_scan_lobby(world);
        }
        TaskStep::NavigateTo {
            goals: &["recruit"],
            timeout_ms: NAV_TIMEOUT_MS,
        }
    }

    fn handle_scan_lobby(&mut self, world: &WorldState) -> TaskStep {
        if let Some(step) = self.maybe_handle_claim_overlay(world) {
            return step;
        }
        if world.stable_screen.as_deref() != Some("recruit") {
            self.phase = RecruitPhase::NavToRecruit;
            return TaskStep::NavigateTo {
                goals: &["recruit"],
                timeout_ms: NAV_TIMEOUT_MS,
            };
        }
        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: "等待公开招募大厅画面稳定".into(),
                rate: FrameRateMode::Low,
            };
        }

        let fresh_snap = world.ocr_for(OCR_KEY_RECRUIT_LOBBY).filter(|snap| {
            self.consumed_lobby_ocr != Some((snap.screen_epoch, snap.request_id))
                && snap.as_boxes().is_some()
        });
        let Some(snap) = fresh_snap else {
            let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
            if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                return TaskStep::NeedOcr(OcrRequest::det_rec_roi(
                    OCR_KEY_RECRUIT_LOBBY,
                    RECRUIT_LOBBY_ROI,
                    RECRUIT_OCR_MAX_SIDE,
                ));
            }
            self.ocr_wait_since_ms = None;
            self.phase = RecruitPhase::Done;
            return TaskStep::Finish(TaskOutcome::Done {
                summary: format!("{}（大厅 OCR 超时收尾）", self.finish_summary()),
            });
        };

        self.ocr_wait_since_ms = None;
        self.consumed_lobby_ocr = Some((snap.screen_epoch, snap.request_id));
        let boxes = snap.as_boxes().unwrap_or(&[]);

        // 1. 优先收菜：寻找「聘用候选人」按钮
        if let Some(claim_box) = find_lobby_box(boxes, &["聘用候选人", "聘用"], |slot| {
            slot < self.max_slots
        }) {
            self.claimed_count += 1;
            return TaskStep::Act {
                action: Action::Tap {
                    x: claim_box.cx as f64,
                    y: claim_box.cy as f64,
                },
                expect: Expect::ScreenIn(&["recruit_skip", "recruit_result", "recruit"]),
                timeout_ms: 4_000,
                label: "点击「聘用候选人」收取招募结果".into(),
            };
        }

        // 2. 再依次进入未处理的空槽位：寻找「开始招募干员」按钮
        if let Some(empty_box) =
            find_lobby_box(boxes, &["开始招募干员", "开始招募"], |slot| {
                slot < self.max_slots && !self.handled_slots[slot]
            })
        {
            let slot_idx = Self::slot_index_from_xy(empty_box.cx, empty_box.cy);
            self.phase = RecruitPhase::InspectSlot {
                slot_idx,
                enter_retries: 1,
            };
            return TaskStep::Act {
                action: Action::Tap {
                    x: empty_box.cx as f64,
                    y: empty_box.cy as f64,
                },
                expect: Expect::ScreenIn(&["recruit_tag_select"]),
                timeout_ms: 4_000,
                label: format!("进入第 {} 招募槽选择词条", slot_idx + 1),
            };
        }

        // 全部槽位均已处理或在招募倒计时中，干净完成
        self.phase = RecruitPhase::Done;
        TaskStep::Finish(TaskOutcome::Done {
            summary: self.finish_summary(),
        })
    }

    fn handle_inspect_slot(
        &mut self,
        slot_idx: usize,
        enter_retries: u8,
        world: &WorldState,
        ledger: &mut AccountLedger,
    ) -> TaskStep {
        match world.stable_screen.as_deref() {
            Some("recruit_tag_select") => {}
            Some("recruit") => {
                // 点击进入空槽未生效（可能是招募许可不足或动画刚结束）：有限重试一次后放弃该槽
                if enter_retries < MAX_ENTER_RETRIES {
                    let (fw, fh) = Self::safe_frame(world);
                    let (x, y) = Self::slot_fallback_anchor(slot_idx).resolve(fw, fh);
                    self.phase = RecruitPhase::InspectSlot {
                        slot_idx,
                        enter_retries: enter_retries + 1,
                    };
                    return TaskStep::Act {
                        action: Action::Tap { x, y },
                        expect: Expect::ScreenIn(&["recruit_tag_select"]),
                        timeout_ms: 3_500,
                        label: format!("重试进入第 {} 招募槽", slot_idx + 1),
                    };
                }
                self.handled_slots[slot_idx] = true;
                self.phase = RecruitPhase::ScanLobby;
                return TaskStep::Wait {
                    reason: format!("第 {} 槽未能打开选词条页，跳过该槽", slot_idx + 1),
                    rate: FrameRateMode::Low,
                };
            }
            _ => {
                self.phase = RecruitPhase::NavToRecruit;
                return TaskStep::NavigateTo {
                    goals: &["recruit"],
                    timeout_ms: NAV_TIMEOUT_MS,
                };
            }
        }

        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: format!("等待第 {} 槽词条界面稳定", slot_idx + 1),
                rate: FrameRateMode::Low,
            };
        }

        let fresh_snap = world.ocr_for(OCR_KEY_RECRUIT_TAGS).filter(|snap| {
            self.consumed_tags_ocr != Some((snap.screen_epoch, snap.request_id))
                && snap.as_boxes().is_some()
        });
        let Some(snap) = fresh_snap else {
            let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
            if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                return TaskStep::NeedOcr(OcrRequest::det_rec_roi(
                    OCR_KEY_RECRUIT_TAGS,
                    RECRUIT_TAGS_ROI,
                    RECRUIT_OCR_MAX_SIDE,
                ));
            }
            self.ocr_wait_since_ms = None;
            self.handled_slots[slot_idx] = true;
            self.phase = RecruitPhase::ScanLobby;
            ledger.push_attention(AttentionItem {
                task_id: self.id().to_string(),
                level: AttentionLevel::Warning,
                title: "公招词条识别超时".into(),
                detail: format!("第 {} 槽未读出词条，已保留槽位并退回大厅", slot_idx + 1),
                created_at_ms: world.now_ms,
            });
            return TaskStep::Act {
                action: Action::Back,
                expect: Expect::ScreenIn(&["recruit"]),
                timeout_ms: 3_500,
                label: format!("第 {} 槽读字超时，安全退回大厅", slot_idx + 1),
            };
        };

        self.ocr_wait_since_ms = None;
        self.consumed_tags_ocr = Some((snap.screen_epoch, snap.request_id));
        let boxes = snap.as_boxes().unwrap_or(&[]);

        // 从 OCR 文本框提取规范词条及其归一化中心坐标（同词条保留最高置信度者）。
        let mut parsed_tags: Vec<(&'static str, f32, f64, f64)> = Vec::new();
        for b in boxes {
            if let Some(canonical) = normalize_tag(&b.text) {
                if let Some(existing) = parsed_tags.iter_mut().find(|(t, _, _, _)| *t == canonical)
                {
                    if b.score > existing.1 {
                        *existing = (canonical, b.score, b.cx as f64, b.cy as f64);
                    }
                } else {
                    parsed_tags.push((canonical, b.score, b.cx as f64, b.cy as f64));
                }
            }
        }

        if parsed_tags.is_empty() {
            // 宁停不乱点：未识别出任何合法词条时绝不乱点刷新或提交，安全退回大厅并继续下一槽。
            self.handled_slots[slot_idx] = true;
            self.phase = RecruitPhase::ScanLobby;
            ledger.push_attention(AttentionItem {
                task_id: self.id().to_string(),
                level: AttentionLevel::Warning,
                title: "未识别到合法公招词条".into(),
                detail: format!("第 {} 槽未能解析词条，已保留并退回大厅", slot_idx + 1),
                created_at_ms: world.now_ms,
            });
            return TaskStep::Act {
                action: Action::Back,
                expect: Expect::ScreenIn(&["recruit"]),
                timeout_ms: 3_500,
                label: format!("第 {} 槽无合法词条，安全退回大厅", slot_idx + 1),
            };
        }

        let available: Vec<&str> = parsed_tags.iter().map(|(t, _, _, _)| *t).collect();
        let can_refresh = self.allow_refresh && !self.refreshed_slots[slot_idx];
        let decision = decide_recruit(&available, can_refresh);

        match decision {
            RecruitDecision::PreserveAttention {
                title,
                detail,
                highlight_tags: _,
                min_rarity: _,
            } => {
                // 核心安全与高价值保留红线：绝不点刷新、绝不点确认招募！
                // 写入 Highlight 关注项，发 Action::Back 退回大厅，继续推进后续槽位与日常任务。
                ledger.push_attention(AttentionItem {
                    task_id: self.id().to_string(),
                    level: AttentionLevel::Highlight,
                    title,
                    detail: format!("第 {} 槽保留：{}", slot_idx + 1, detail),
                    created_at_ms: world.now_ms,
                });
                self.handled_slots[slot_idx] = true;
                self.preserved_count += 1;
                self.phase = RecruitPhase::ScanLobby;
                TaskStep::Act {
                    action: Action::Back,
                    expect: Expect::ScreenIn(&["recruit"]),
                    timeout_ms: 3_500,
                    label: format!("第 {} 槽发现稀有词条，保留并退回大厅", slot_idx + 1),
                }
            }
            RecruitDecision::SelectCombo {
                ref tags,
                ref duration,
                guarantee: _,
                pool_size: _,
            } => {
                let mut tag_taps = Vec::with_capacity(tags.len());
                for tag in tags {
                    let Some(&(_, _, cx, cy)) =
                        parsed_tags.iter().find(|(t, _, _, _)| *t == tag.as_str())
                    else {
                        // 找不到目标标签坐标时不猜点，安全退回大厅
                        self.handled_slots[slot_idx] = true;
                        self.phase = RecruitPhase::ScanLobby;
                        return TaskStep::Act {
                            action: Action::Back,
                            expect: Expect::ScreenIn(&["recruit"]),
                            timeout_ms: 3_500,
                            label: format!("第 {} 槽缺失词条坐标，安全退回大厅", slot_idx + 1),
                        };
                    };
                    tag_taps.push((tag.clone(), cx, cy));
                }
                let duration_taps = Self::duration_taps_for(duration);
                self.phase = RecruitPhase::ApplyCombo {
                    slot_idx,
                    decision,
                    exec: ComboExecution {
                        tag_taps,
                        next_tag_idx: 0,
                        duration_taps,
                        next_duration_idx: 0,
                        confirm_sent: false,
                        refresh_sent: false,
                    },
                };
                self.tick_apply_combo(world)
            }
            RecruitDecision::PlainRecruit { ref duration } => {
                let duration_taps = Self::duration_taps_for(duration);
                self.phase = RecruitPhase::ApplyCombo {
                    slot_idx,
                    decision,
                    exec: ComboExecution {
                        tag_taps: Vec::new(),
                        next_tag_idx: 0,
                        duration_taps,
                        next_duration_idx: 0,
                        confirm_sent: false,
                        refresh_sent: false,
                    },
                };
                self.tick_apply_combo(world)
            }
            RecruitDecision::Refresh => {
                self.phase = RecruitPhase::ApplyCombo {
                    slot_idx,
                    decision,
                    exec: ComboExecution {
                        tag_taps: Vec::new(),
                        next_tag_idx: 0,
                        duration_taps: Vec::new(),
                        next_duration_idx: 0,
                        confirm_sent: false,
                        refresh_sent: false,
                    },
                };
                self.tick_apply_combo(world)
            }
        }
    }

    fn tick_apply_combo(&mut self, world: &WorldState) -> TaskStep {
        let (fw, fh) = Self::safe_frame(world);
        let (slot_idx, is_refresh, confirm_sent) = match &self.phase {
            RecruitPhase::ApplyCombo {
                slot_idx,
                decision,
                exec,
            } => (
                *slot_idx,
                matches!(decision, RecruitDecision::Refresh),
                exec.confirm_sent,
            ),
            _ => {
                return TaskStep::Wait {
                    reason: "公招状态同步中".into(),
                    rate: FrameRateMode::Low,
                };
            }
        };

        match world.stable_screen.as_deref() {
            Some("recruit") if confirm_sent => {
                self.handled_slots[slot_idx] = true;
                self.recruited_count += 1;
                self.phase = RecruitPhase::ScanLobby;
                return self.handle_scan_lobby(world);
            }
            Some("dialog_confirm") if is_refresh => {
                // 刷新标签二次确认框：点击右侧「✓」确认刷新，随后回到 InspectSlot 重读新词条
                let (x, y) = Pos::Rel {
                    anchor: "cc",
                    dx: 240,
                    dy: 170,
                }
                .resolve(fw, fh);
                self.refreshed_slots[slot_idx] = true;
                self.phase = RecruitPhase::InspectSlot {
                    slot_idx,
                    enter_retries: 1,
                };
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["recruit_tag_select"]),
                    timeout_ms: 3_500,
                    label: format!("确认刷新第 {} 槽公开招募词条", slot_idx + 1),
                };
            }
            Some("recruit_tag_select") => {}
            _ => {
                self.phase = RecruitPhase::NavToRecruit;
                return TaskStep::NavigateTo {
                    goals: &["recruit"],
                    timeout_ms: NAV_TIMEOUT_MS,
                };
            }
        }

        // 刷新分支：点击「点击刷新标签」，标记已刷新后退回 InspectSlot 重新扫描新词条
        if is_refresh {
            let need_send = match &mut self.phase {
                RecruitPhase::ApplyCombo { exec, .. } if !exec.refresh_sent => {
                    exec.refresh_sent = true;
                    true
                }
                _ => false,
            };
            if need_send {
                self.refreshed_slots[slot_idx] = true;
                let (x, y) = Pos::Rel {
                    anchor: "cc",
                    dx: 350,
                    dy: 30,
                }
                .resolve(fw, fh);
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::UiSettled { min_wait_ms: 700 },
                    timeout_ms: 3_500,
                    label: format!("刷新第 {} 槽公开招募词条", slot_idx + 1),
                };
            }
            self.phase = RecruitPhase::InspectSlot {
                slot_idx,
                enter_retries: 1,
            };
            return TaskStep::Wait {
                reason: format!("等待第 {} 槽刷新后重新识别词条", slot_idx + 1),
                rate: FrameRateMode::Low,
            };
        }

        if let RecruitPhase::ApplyCombo { exec, .. } = &mut self.phase {
            // 1. 依次点击需要选中的词条
            if exec.next_tag_idx < exec.tag_taps.len() {
                let (tag_name, x, y) = exec.tag_taps[exec.next_tag_idx].clone();
                exec.next_tag_idx += 1;
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ElapsedMs(350),
                    timeout_ms: 1_500,
                    label: format!("第 {} 槽点选词条「{tag_name}」", slot_idx + 1),
                };
            }

            // 2. 依次调整招募时长
            if exec.next_duration_idx < exec.duration_taps.len() {
                let (pos, desc) = exec.duration_taps[exec.next_duration_idx];
                exec.next_duration_idx += 1;
                let (x, y) = pos.resolve(fw, fh);
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ElapsedMs(300),
                    timeout_ms: 1_500,
                    label: format!("第 {} 槽{desc}", slot_idx + 1),
                };
            }

            // 3. 点击右下「✓」确认发起招募
            if !exec.confirm_sent {
                exec.confirm_sent = true;
                let (x, y) = Pos::Rel {
                    anchor: "rb",
                    dx: -200,
                    dy: -120,
                }
                .resolve(fw, fh);
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["recruit"]),
                    timeout_ms: 4_000,
                    label: format!("确认提交第 {} 槽公开招募", slot_idx + 1),
                };
            }
        }

        // 已发确认但仍停留在选词条页（如龙门币或招聘许可不足）：安全退回大厅并标记跳过
        self.handled_slots[slot_idx] = true;
        self.phase = RecruitPhase::ScanLobby;
        TaskStep::Act {
            action: Action::Back,
            expect: Expect::ScreenIn(&["recruit"]),
            timeout_ms: 3_500,
            label: format!("第 {} 槽提交未生效，安全退回大厅", slot_idx + 1),
        }
    }
}

/// 在大厅 OCR 框中按关键词与槽位过滤条件挑选最靠前（按槽位号升序）的目标按钮。
fn find_lobby_box<F>(boxes: &[OcrBox], keywords: &[&str], pred: F) -> Option<OcrBox>
where
    F: Fn(usize) -> bool,
{
    let mut best: Option<(usize, &OcrBox)> = None;
    for b in boxes {
        if !keywords.iter().any(|kw| b.text.contains(kw)) {
            continue;
        }
        let slot = RecruitTask::slot_index_from_xy(b.cx, b.cy);
        if !pred(slot) {
            continue;
        }
        let better = match best {
            None => true,
            Some((best_slot, best_box)) => {
                slot < best_slot || (slot == best_slot && b.score > best_box.score)
            }
        };
        if better {
            best = Some((slot, b));
        }
    }
    best.map(|(_, b)| b.clone())
}

impl DailyTask for RecruitTask {
    fn id(&self) -> &'static str {
        "recruit"
    }

    fn label(&self) -> &'static str {
        "公开招募"
    }

    fn reset(&mut self, _now_ms: u64) {
        self.phase = RecruitPhase::NavToRecruit;
        self.handled_slots = [false; MAX_SLOT_COUNT];
        self.refreshed_slots = [false; MAX_SLOT_COUNT];
        self.claimed_count = 0;
        self.recruited_count = 0;
        self.preserved_count = 0;
        self.consumed_lobby_ocr = None;
        self.consumed_tags_ocr = None;
        self.ocr_wait_since_ms = None;
    }

    fn on_resync(&mut self, _now_ms: u64) {
        // 遵守“恢复一律重同步”铁律：丢弃半途点击序列与 OCR 缓存假设，但保留已处理/已刷新槽位事实。
        self.consumed_lobby_ocr = None;
        self.consumed_tags_ocr = None;
        self.ocr_wait_since_ms = None;
        if matches!(
            self.phase,
            RecruitPhase::InspectSlot { .. } | RecruitPhase::ApplyCombo { .. }
        ) {
            self.phase = RecruitPhase::NavToRecruit;
        }
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        match self.phase {
            RecruitPhase::NavToRecruit => self.handle_nav(world),
            RecruitPhase::ScanLobby => self.handle_scan_lobby(world),
            RecruitPhase::InspectSlot {
                slot_idx,
                enter_retries,
            } => self.handle_inspect_slot(slot_idx, enter_retries, world, ledger),
            RecruitPhase::ApplyCombo { .. } => self.tick_apply_combo(world),
            RecruitPhase::Done => TaskStep::Finish(TaskOutcome::Done {
                summary: self.finish_summary(),
            }),
        }
    }

    fn progress_summary(&self) -> String {
        format!(
            "收菜 {} / 招募 {} / 保留 {}",
            self.claimed_count, self.recruited_count, self.preserved_count
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::motion::MotionState;
    use crate::engine::world::{OcrResultKind, OcrSnapshot};

    fn settled_world(now_ms: u64, screen: &str, epoch: u64) -> WorldState {
        WorldState {
            now_ms,
            frame_w: NAV_BASE_W,
            frame_h: NAV_BASE_H,
            stable_screen: Some(screen.to_string()),
            screen_epoch: epoch,
            motion: MotionState {
                changed_ratio: 0.0,
                still_for_ms: 400,
                is_settled: true,
            },
            ..Default::default()
        }
    }

    fn make_box(text: &str, cx: f32, cy: f32) -> OcrBox {
        OcrBox {
            text: text.to_string(),
            score: 0.98,
            x0: cx - 0.05,
            y0: cy - 0.03,
            x1: cx + 0.05,
            y1: cy + 0.03,
            cx,
            cy,
        }
    }

    fn insert_boxes(world: &mut WorldState, req_id: u64, key: &str, boxes: Vec<OcrBox>) {
        world.insert_ocr(OcrSnapshot {
            request_id: req_id,
            screen_epoch: world.screen_epoch,
            key: key.to_string(),
            result: OcrResultKind::Boxes(boxes),
            collected_at_ms: world.now_ms,
        });
    }

    #[test]
    fn top_operator_tag_preserves_slot_with_zero_refresh_or_confirm_and_emits_highlight() {
        let mut task = RecruitTask::new(4, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在大厅发现第 1 槽可开始招募
        let mut lobby1 = settled_world(1_000, "recruit", 1);
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_RECRUIT_LOBBY
        ));
        insert_boxes(
            &mut lobby1,
            1,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 2) 进入选词条页，识别出「高级资深干员」
        let mut tag_screen = settled_world(2_000, "recruit_tag_select", 2);
        assert!(matches!(
            task.tick(&tag_screen, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_RECRUIT_TAGS
        ));
        insert_boxes(
            &mut tag_screen,
            2,
            OCR_KEY_RECRUIT_TAGS,
            vec![
                make_box("高级资深干员", 0.32, 0.52),
                make_box("狙击干员", 0.48, 0.52),
                make_box("输出", 0.64, 0.52),
                make_box("生存", 0.32, 0.65),
                make_box("近战位", 0.48, 0.65),
            ],
        );

        // 核心断言：零刷新/零确认点击，直接发 Action::Back，并往 ledger 写入 Highlight 关注项
        match task.tick(&tag_screen, &mut ledger) {
            TaskStep::Act {
                action: Action::Back,
                expect: Expect::ScreenIn(screens),
                ..
            } => {
                assert!(screens.contains(&"recruit"));
            }
            other => panic!("遇高级资深干员必须直接 Back 保留，实得 {other:?}"),
        }
        assert_eq!(task.preserved_count(), 1);
        assert_eq!(task.recruited_count(), 0);
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].task_id, "recruit");
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Highlight);
        assert!(ledger.attentions[0].detail.contains("第 1 槽保留"));

        // 3) 退回大厅后不再重复进入已保留的第 1 槽，无其他空槽则正常 Done
        let mut lobby2 = settled_world(3_500, "recruit", 3);
        let _ = task.tick(&lobby2, &mut ledger);
        insert_boxes(
            &mut lobby2,
            3,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby2, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn four_star_tag_selects_tag_adjusts_duration_and_confirms() {
        let mut task = RecruitTask::new(1, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 大厅进入第 1 槽
        let mut lobby1 = settled_world(1_000, "recruit", 1);
        let _ = task.tick(&lobby1, &mut ledger);
        insert_boxes(
            &mut lobby1,
            1,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 2) 选词条页包含保底 4★ 词条「快速复活」
        let mut tag_screen = settled_world(2_000, "recruit_tag_select", 2);
        assert!(matches!(
            task.tick(&tag_screen, &mut ledger),
            TaskStep::NeedOcr(_)
        ));
        insert_boxes(
            &mut tag_screen,
            2,
            OCR_KEY_RECRUIT_TAGS,
            vec![
                make_box("快速复活", 0.34, 0.54),
                make_box("狙击干员", 0.50, 0.54),
                make_box("医疗干员", 0.66, 0.54),
                make_box("术师干员", 0.34, 0.66),
                make_box("费用回复", 0.50, 0.66),
            ],
        );

        // 第一下点击应精准命中「快速复活」坐标 (0.34, 0.54)
        match task.tick(&tag_screen, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.34).abs() < 1e-6);
                assert!((y - 0.54).abs() < 1e-6);
                assert!(label.contains("快速复活"));
            }
            other => panic!("应点击 4★ 词条「快速复活」，实得 {other:?}"),
        }

        // 后续依次调整时长（9:00 按 1 次时-）并点击确认「✓」
        let step_dur = task.tick(&tag_screen, &mut ledger);
        assert!(matches!(
            step_dur,
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("调时长")
        ));

        let step_confirm = task.tick(&tag_screen, &mut ledger);
        assert!(matches!(
            step_confirm,
            TaskStep::Act {
                action: Action::Tap { .. },
                expect: Expect::ScreenIn(screens),
                ..
            } if screens.contains(&"recruit")
        ));

        // 回到大厅后记 1 次成功招募并完成
        let mut lobby2 = settled_world(5_000, "recruit", 3);
        let _ = task.tick(&lobby2, &mut ledger);
        insert_boxes(&mut lobby2, 3, OCR_KEY_RECRUIT_LOBBY, vec![]);
        assert!(matches!(
            task.tick(&lobby2, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
        assert_eq!(task.recruited_count(), 1);
        assert!(ledger.attentions.is_empty());
    }
}

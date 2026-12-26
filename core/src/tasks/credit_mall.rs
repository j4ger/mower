//! 信用商店与好友访问子状态机（`CreditMallTask`）。
//!
//! 为什么当前版本禁止从 `home` 经由采购中心导航至信用商店：
//! - 明日方舟主页点击「采购中心」默认落入 `danger_mall_recommend`（含付费礼包推荐位），
//!   该屏在 ADR-0005 中属于零延迟熔断红线；
//! - 在 Phase 3 细化安全白名单导航前，本任务绝不触碰任何 `danger_mall_*` 界面：
//!   1. 当已处于 `mall_credit`（或其购买确认/奖励弹窗）时，自动领取当日信用并按 OCR 扫描购买折扣/未售罄商品；
//!   2. 当位于 `friends`（或 `base_visit_friend`）且开启 `visit_friends` 时，执行访问好友基建领取线索信用；
//!   3. 当从 `home` 启动时，干净返回 `TaskOutcome::Skipped` 并写明原因，不触发高危熔断也不阻断后续日常任务。

use crate::engine::task::{DailyTask, Expect, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, WorldState};
use crate::types::{FrameRateMode, Pos, NAV_BASE_H, NAV_BASE_W};
use crate::perception::ocr::OcrBox;
use crate::Action;

/// 信用商店界面 OCR 逻辑键。
pub const OCR_KEY_CREDIT_MALL: &str = "credit_mall_scan";
/// 信用商店全盘扫描 ROI（覆盖右上「收取信用」与下方两排商品卡片）。
pub const CREDIT_MALL_ROI: [f32; 4] = [0.04, 0.08, 0.96, 0.92];
/// 信用商店 `DetRec` 长边上限。
pub const CREDIT_MALL_OCR_MAX_SIDE: u32 = 960;

/// 好友界面 OCR 逻辑键（用于识别「访问基建」按钮）。
pub const OCR_KEY_FRIENDS_VISIT: &str = "friends_visit_scan";

const NAV_TIMEOUT_MS: u64 = 20_000;
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
/// 信用商店单轮最多购买件数上限（防止识别重复导致死循环）。
const MAX_MALL_PURCHASES: u8 = 10;
/// 好友基建访问最多跳转次数上限（明日方舟好友线索访问每日最多 10 次）。
const MAX_FRIEND_VISITS: u8 = 10;

/// 信用商店与好友访问任务。
pub struct CreditMallTask {
    visit_friends: bool,

    claimed_credit: bool,
    purchases_done: u8,
    friend_visits_done: u8,
    /// 记录本轮已尝试点击过的货架位置，避免同格反复点击。
    tried_slots: Vec<(f32, f32)>,
    consumed_mall_ocr: Option<(u64, u64)>,
    consumed_friends_ocr: Option<(u64, u64)>,
    ocr_wait_since_ms: Option<u64>,
}

impl CreditMallTask {
    /// 构造信用商店任务。
    pub fn new(visit_friends: bool) -> Self {
        Self {
            visit_friends,
            claimed_credit: false,
            purchases_done: 0,
            friend_visits_done: 0,
            tried_slots: Vec::new(),
            consumed_mall_ocr: None,
            consumed_friends_ocr: None,
            ocr_wait_since_ms: None,
        }
    }

    /// 本轮已完成的信用商品购买次数。
    pub fn purchases_done(&self) -> u8 {
        self.purchases_done
    }

    fn safe_frame(world: &WorldState) -> (u32, u32) {
        if world.frame_w == 0 || world.frame_h == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            (world.frame_w, world.frame_h)
        }
    }

    fn already_tried(&self, cx: f32, cy: f32) -> bool {
        self.tried_slots
            .iter()
            .any(|&(tx, ty)| (tx - cx).abs() < 0.08 && (ty - cy).abs() < 0.12)
    }

    fn mall_done_summary(&self) -> String {
        format!(
            "信用商店完成：收取信用={} / 购买 {} 件",
            if self.claimed_credit { "是" } else { "否" },
            self.purchases_done
        )
    }

    fn handle_mall_credit(&mut self, world: &WorldState) -> TaskStep {
        if self.purchases_done >= MAX_MALL_PURCHASES {
            return TaskStep::Finish(TaskOutcome::Done {
                summary: self.mall_done_summary(),
            });
        }
        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: "等待信用商店界面稳定".into(),
                rate: FrameRateMode::Low,
            };
        }

        let fresh_snap = world.ocr_for(OCR_KEY_CREDIT_MALL).filter(|snap| {
            self.consumed_mall_ocr != Some((snap.screen_epoch, snap.request_id))
                && snap.as_boxes().is_some()
        });
        let Some(snap) = fresh_snap else {
            let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
            if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                return TaskStep::NeedOcr(OcrRequest::det_rec_roi(
                    OCR_KEY_CREDIT_MALL,
                    CREDIT_MALL_ROI,
                    CREDIT_MALL_OCR_MAX_SIDE,
                ));
            }
            self.ocr_wait_since_ms = None;
            return TaskStep::Finish(TaskOutcome::Done {
                summary: format!("{}（OCR 超时收尾）", self.mall_done_summary()),
            });
        };

        self.ocr_wait_since_ms = None;
        self.consumed_mall_ocr = Some((snap.screen_epoch, snap.request_id));
        let boxes = snap.as_boxes().unwrap_or(&[]);

        // 1. 优先领取右上角「收取信用」
        if !self.claimed_credit {
            if let Some(claim_box) = boxes.iter().find(|b| b.text.contains("收取信用")) {
                self.claimed_credit = true;
                return TaskStep::Act {
                    action: Action::Tap {
                        x: claim_box.cx as f64,
                        y: claim_box.cy as f64,
                    },
                    expect: Expect::ScreenIn(&["reward_popup", "mall_credit"]),
                    timeout_ms: 3_500,
                    label: "点击信用商店「收取信用」".into(),
                };
            }
        }

        // 2. 挑选折扣或未售罄商品（过滤售罄与已尝试格，优先选择带折扣角标项）
        if let Some(target) = select_credit_mall_item(boxes, |cx, cy| !self.already_tried(cx, cy)) {
            self.tried_slots.push((target.cx, target.cy));
            return TaskStep::Act {
                action: Action::Tap {
                    x: target.cx as f64,
                    y: target.cy as f64,
                },
                expect: Expect::ScreenIn(&["mall_credit_buy_popup"]),
                timeout_ms: 3_500,
                label: format!("点击信用商店商品「{}」", target.text),
            };
        }

        TaskStep::Finish(TaskOutcome::Done {
            summary: self.mall_done_summary(),
        })
    }

    fn handle_friends(&mut self, world: &WorldState) -> TaskStep {
        if !self.visit_friends {
            return TaskStep::Finish(TaskOutcome::Skipped {
                reason: "未开启好友访问，且安全策略下不从外部绕行采购中心高危页".into(),
            });
        }
        if self.friend_visits_done >= MAX_FRIEND_VISITS {
            return TaskStep::Finish(TaskOutcome::Done {
                summary: format!("已完成 {} 次好友基建访问", self.friend_visits_done),
            });
        }
        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: "等待好友列表界面稳定".into(),
                rate: FrameRateMode::Low,
            };
        }

        let fresh_snap = world.ocr_for(OCR_KEY_FRIENDS_VISIT).filter(|snap| {
            self.consumed_friends_ocr != Some((snap.screen_epoch, snap.request_id))
                && snap.as_boxes().is_some()
        });
        let Some(snap) = fresh_snap else {
            let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
            if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                return TaskStep::NeedOcr(OcrRequest::det_rec_roi(
                    OCR_KEY_FRIENDS_VISIT,
                    [0.04, 0.12, 0.96, 0.92],
                    768,
                ));
            }
            self.ocr_wait_since_ms = None;
            return TaskStep::Finish(TaskOutcome::Skipped {
                reason: "好友界面未识别到「访问基建」按钮，已跳过".into(),
            });
        };

        self.ocr_wait_since_ms = None;
        self.consumed_friends_ocr = Some((snap.screen_epoch, snap.request_id));
        let boxes = snap.as_boxes().unwrap_or(&[]);

        if let Some(visit_btn) = boxes.iter().find(|b| b.text.contains("访问基建")) {
            self.friend_visits_done += 1;
            return TaskStep::Act {
                action: Action::Tap {
                    x: visit_btn.cx as f64,
                    y: visit_btn.cy as f64,
                },
                expect: Expect::ScreenIn(&["base_visit_friend"]),
                timeout_ms: 4_000,
                label: "点击好友「访问基建」".into(),
            };
        }

        TaskStep::Finish(TaskOutcome::Done {
            summary: format!(
                "好友界面无可访问基建（已访问 {} 次）",
                self.friend_visits_done
            ),
        })
    }
}

/// 从信用商店货架 OCR 框中挑选最值得购买的未售罄商品：
/// - 屏蔽明显含 `"售罄"` / `"收取信用"` / `"信用交易所"` 等非商品或已售罄框；
/// - 仅在货架区（`y >= 0.22`）内挑选，优先选择折扣标签（含 `"%"` / `"-"` / `"折"` / `"优惠"`）项。
fn select_credit_mall_item<F>(boxes: &[OcrBox], allowed: F) -> Option<OcrBox>
where
    F: Fn(f32, f32) -> bool,
{
    let sold_out_centers: Vec<(f32, f32)> = boxes
        .iter()
        .filter(|b| b.text.contains("售罄") || b.text.contains("已购"))
        .map(|b| (b.cx, b.cy))
        .collect();

    let is_near_sold_out = |cx: f32, cy: f32| {
        sold_out_centers
            .iter()
            .any(|&(sx, sy)| (sx - cx).abs() < 0.12 && (sy - cy).abs() < 0.18)
    };

    let mut best_discount: Option<&OcrBox> = None;
    let mut best_regular: Option<&OcrBox> = None;

    for b in boxes {
        if b.cy < 0.22 || !allowed(b.cx, b.cy) || is_near_sold_out(b.cx, b.cy) {
            continue;
        }
        let text = b.text.trim();
        if text.is_empty()
            || text.contains("售罄")
            || text.contains("已购")
            || text.contains("收取信用")
            || text.contains("信用交易所")
            || text.contains("采购中心")
            || text.contains("信用不足")
        {
            continue;
        }
        let is_discount = text.contains('%')
            || text.contains("折")
            || text.contains("优惠")
            || text.starts_with('-');
        if is_discount {
            if best_discount.is_none_or(|cur| b.score > cur.score) {
                best_discount = Some(b);
            }
        } else if best_regular.is_none_or(|cur| b.score > cur.score) {
            best_regular = Some(b);
        }
    }

    best_discount.or(best_regular).cloned()
}

impl DailyTask for CreditMallTask {
    fn id(&self) -> &'static str {
        "credit_mall"
    }

    fn label(&self) -> &'static str {
        "信用商店"
    }

    fn reset(&mut self, _now_ms: u64) {
        self.claimed_credit = false;
        self.purchases_done = 0;
        self.friend_visits_done = 0;
        self.tried_slots.clear();
        self.consumed_mall_ocr = None;
        self.consumed_friends_ocr = None;
        self.ocr_wait_since_ms = None;
    }

    fn on_resync(&mut self, _now_ms: u64) {
        // 遵守“恢复一律重同步”铁律：清空 OCR 缓存假设与等待计时，保留已购买/已访问计数。
        self.consumed_mall_ocr = None;
        self.consumed_friends_ocr = None;
        self.ocr_wait_since_ms = None;
    }

    fn tick(&mut self, world: &WorldState, _ledger: &mut AccountLedger) -> TaskStep {
        let (fw, fh) = Self::safe_frame(world);
        match world.stable_screen.as_deref() {
            Some("mall_credit") => self.handle_mall_credit(world),
            Some("mall_credit_buy_popup") => {
                self.purchases_done = self.purchases_done.saturating_add(1);
                let (x, y) = Pos::Rel {
                    anchor: "cc",
                    dx: 260,
                    dy: 210,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["reward_popup", "mall_credit"]),
                    timeout_ms: 3_500,
                    label: "确认购买信用商店商品".into(),
                }
            }
            Some("reward_popup") => {
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 120,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["mall_credit", "home"]),
                    timeout_ms: 3_000,
                    label: "关闭信用商店奖励弹窗".into(),
                }
            }
            Some("friends") => self.handle_friends(world),
            Some("base_visit_friend") => {
                if !self.visit_friends || self.friend_visits_done >= MAX_FRIEND_VISITS {
                    return TaskStep::Finish(TaskOutcome::Done {
                        summary: format!("已完成 {} 次好友基建访问", self.friend_visits_done),
                    });
                }
                self.friend_visits_done += 1;
                let (x, y) = Pos::Rel {
                    anchor: "rb",
                    dx: -150,
                    dy: -90,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::UiSettled { min_wait_ms: 1_200 },
                    timeout_ms: 4_000,
                    label: format!(
                        "访问下一位好友基建 ({}/{})",
                        self.friend_visits_done, MAX_FRIEND_VISITS
                    ),
                }
            }
            Some("home") => {
                // 安全策略声明（等待 Phase 3 细化安全白名单导航）：
                // 从主页进入信用商店必须途经 `danger_mall_recommend`（采购中心付费推荐页），
                // 直接点击会触发高危零延迟熔断，故主页启动时干净跳过，绝不触碰任何 `danger_mall_*`。
                TaskStep::Finish(TaskOutcome::Skipped {
                    reason: "信用商店入口经由采购中心高危页，安全策略下仅支持从信用商店内执行"
                        .into(),
                })
            }
            _ => TaskStep::NavigateTo {
                goals: &["mall_credit", "friends", "home"],
                timeout_ms: NAV_TIMEOUT_MS,
            },
        }
    }

    fn progress_summary(&self) -> String {
        format!(
            "购买 {} 件 / 访问好友 {} 次",
            self.purchases_done, self.friend_visits_done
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
            score: 0.96,
            x0: cx - 0.05,
            y0: cy - 0.04,
            x1: cx + 0.05,
            y1: cy + 0.04,
            cx,
            cy,
        }
    }

    #[test]
    fn from_home_skips_safely_without_touching_danger_mall() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let home = settled_world(1_000, "home", 1);
        match task.tick(&home, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Skipped { reason }) => {
                assert!(reason.contains("采购中心高危页"));
            }
            other => panic!("从 home 启动应安全 Skipped，实得 {other:?}"),
        }
    }

    #[test]
    fn inside_mall_credit_claims_credit_and_buys_discounted_item() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在 mall_credit 扫描到「收取信用」与折扣商品（以及一个已售罄项）
        let mut mall = settled_world(1_000, "mall_credit", 1);
        assert!(matches!(
            task.tick(&mall, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
        ));
        mall.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("收取信用", 0.85, 0.14),
                make_box("已售罄", 0.22, 0.45),
                make_box("-50%", 0.48, 0.45),
            ]),
            collected_at_ms: 1_200,
        });

        // 优先点击「收取信用」
        match task.tick(&mall, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.85).abs() < 1e-6);
                assert!((y - 0.14).abs() < 1e-6);
                assert!(label.contains("收取信用"));
            }
            other => panic!("应先点击收取信用，实得 {other:?}"),
        }

        // 2) 收完信用回到 mall_credit 后再扫，优先点折扣商品 -50%
        let mut mall2 = settled_world(2_500, "mall_credit", 2);
        let _ = task.tick(&mall2, &mut ledger);
        mall2.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 2,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("已售罄", 0.22, 0.45),
                make_box("-50%", 0.48, 0.45),
                make_box("龙门币", 0.72, 0.45),
            ]),
            collected_at_ms: 2_600,
        });
        match task.tick(&mall2, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } => {
                assert!((x - 0.48).abs() < 1e-6);
                assert!((y - 0.45).abs() < 1e-6);
            }
            other => panic!("应优先购买 -50% 折扣商品，实得 {other:?}"),
        }

        // 3) 购买确认弹窗 → 奖励弹窗 → 回到商店全部售罄后完成
        let popup = settled_world(3_500, "mall_credit_buy_popup", 3);
        assert!(matches!(
            task.tick(&popup, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));
        assert_eq!(task.purchases_done(), 1);

        let reward = settled_world(4_500, "reward_popup", 4);
        assert!(matches!(
            task.tick(&reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        let mut mall3 = settled_world(5_500, "mall_credit", 5);
        let _ = task.tick(&mall3, &mut ledger);
        mall3.insert_ocr(OcrSnapshot {
            request_id: 3,
            screen_epoch: 5,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![make_box("已售罄", 0.48, 0.45)]),
            collected_at_ms: 5_600,
        });
        assert!(matches!(
            task.tick(&mall3, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }
}

"""四重资源与账号红线硬拦截 + 卡死看门狗。

防护层级（任一触发即在执行层物理拒绝 tap/swipe，只放行 back / wait）：
0. readonly 模式（ARKNIGHTS_READONLY=1）彻底禁用一切点击与滑动；
1. state / target 语义黑名单；
2. 几何禁飞区（兜底无文字图标按钮：主页左上角设置齿轮、顶部状态栏充值/源石加号条）；
3. 本地离线 OCR 画面内容硬拦截（独立于 LLM）：
   - 全屏高危词：只要画面任意处出现账号注销/抽卡确认/付费/源石消耗/理智药/精二分解等词，全屏禁点；
   - 点击点局部禁点词：若待点击坐标落在含「寻访/采购/商店/设置/购买/消耗/支付/兑换/开始行动」等的按钮上，精准拦截。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ocr_guard import OcrBox

# 1. 状态名黑名单
RESTRICTED_STATES: frozenset[str] = frozenset(
    {
        "gacha",
        "gacha_confirm",
        "headhunting",
        "headhunting_confirm",
        "shop",
        "shop_paid",
        "shop_purchase_confirm",
        "originium_exchange",
        "originium_confirm",
        "sanity_refill_confirm",
        "sanity_potion_confirm",
        "payment",
        "payment_confirm",
        "settings",
        "account_center",
    }
)

# 控件 target 语义关键字黑名单
RESTRICTED_TARGET_KEYWORDS: tuple[str, ...] = (
    "gacha",
    "headhunt",
    "pull_1",
    "pull_10",
    "buy_originium",
    "confirm_originium",
    "confirm_sanity_potion",
    "pay_now",
    "purchase_confirm",
    "shop_buy",
    "settings",
    "logout",
    "delete_account",
)

# 3a. 全屏 OCR 高危词：不会出现在普通安全界面上；一旦在屏幕任意处识别到，立即全屏禁点
OCR_FULLSCREEN_DANGER_KEYWORDS: tuple[str, ...] = (
    # 账号与注销红线
    "注销账号",
    "注销游戏账号",
    "账号注销",
    "删除账号",
    "解除绑定",
    "解绑",
    "退出登录",
    "切换账号",
    "用户中心",
    "安全中心",
    "重置账号",
    # 抽卡 / 寻访确认红线
    "寻访一次",
    "寻访十次",
    "立即寻访",
    "单次寻访",
    "十连寻访",
    "使用寻访凭证",
    "合成玉寻访",
    # 付费 / 源石 / 理智消耗确认红线
    "购买源石",
    "确认购买",
    "确认兑换",
    "兑换组合包",
    "立即支付",
    "确认支付",
    "支付宝",
    "微信支付",
    "是否消耗",
    "是否花费",
    "至纯源石",
    "源石兑换",
    "兑换合成玉",
    "消耗源石",
    "消耗至纯源石",
    "恢复理智",
    "回复理智",
    "使用理智",
    "使用以下道具",
    "理智顶液",
    "应急理智",
    # 不可逆养成 / 分解 / 公招加速确认红线
    "加急许可",
    "确认招募",
    "确认晋升",
    "精英化晋升",
    "开始专精",
    "确认分解",
    "信物分解",
    "解雇",
)

# 3b. 点击点局部 OCR 禁点词：即使在主页等正常界面上也会出现入口字样，
# 但只要待点击坐标落到这些文字块附近，就当场拒绝点击，实现全分辨率自适应防误触
OCR_CLICK_POINT_DANGER_KEYWORDS: tuple[str, ...] = (
    "寻访",
    "采购",
    "商店",
    "充值",
    "源石",
    "购买",
    "支付",
    "兑换",
    "消耗",
    "注销",
    "设置",
    "解绑",
    "退出",
    "晋升",
    "专精",
    "分解",
    "解雇",
    "加急",
    "立即招募",
    "清除缓存",
)

# 默认禁止点击“开始行动”以防扣理智；需采战斗时可通过 allow_battle=True 放开
OCR_BATTLE_START_KEYWORDS: tuple[str, ...] = (
    "开始行动",
)


@dataclass(frozen=True)
class SafetyDecision:
    """安全护栏检查结果。"""

    allowed: bool
    rule: str | None = None
    reason: str | None = None
    matched_keywords: tuple[str, ...] = field(default_factory=tuple)
    ocr_hit_text: str | None = None
    suggested_action: str | None = None


def _normalize_text(text: str) -> str:
    return "".join(text.split()).lower()


# 存在顶部货币/源石 + 号状态栏的界面集合（仅对这些界面启用顶部禁飞区，避免误伤干员/仓库/任务顶栏筛选按钮）
TOP_CURRENCY_BAR_STATES: frozenset[str] = frozenset(
    {
        "home",
        "terminal",
        "stage_detail",
        "gacha",
        "headhunting",
        "shop",
        "shop_paid",
        "recruit",
        "squad_prebattle",
    }
)


# 仅凭画面 OCR 即可判定实际位于主界面的强特征词（支持中文默认主题与英文自定义主题）
_HOME_OCR_LANDMARKS: tuple[str, ...] = (
    "采购中心",
    "公开招募",
    "干员寻访",
    "terminal",
    "squads",
    "recruitment",
)


def _looks_like_home_by_ocr(ocr_boxes: list[OcrBox] | None) -> bool:
    """不轻信调用方上报的 state，通过真实画面 OCR 独立识别是否处于主界面。"""
    if not ocr_boxes:
        return False
    joined = " ".join(_normalize_text(b.text) for b in ocr_boxes)
    hits = sum(1 for kw in _HOME_OCR_LANDMARKS if kw in joined)
    return hits >= 2


def check_geofence(
    state: str,
    norm_xy: tuple[float, float] | None,
    *,
    ocr_boxes: list[OcrBox] | None = None,
) -> SafetyDecision:
    """几何禁飞区检查：专门兜底纯图标无文字的高危按钮，并结合 OCR 防止漂移误绕过。"""
    if norm_xy is None:
        return SafetyDecision(allowed=True)
    nx, ny = norm_xy
    norm_state = state.strip().lower()
    is_real_home = norm_state == "home" or _looks_like_home_by_ocr(ocr_boxes)

    # 顶部状态栏右侧（理智 / 龙门币 / 合成玉 / 源石 + 号条）禁点
    if (is_real_home or norm_state in TOP_CURRENCY_BAR_STATES) and ny <= 0.095 and nx >= 0.35:
        return SafetyDecision(
            allowed=False,
            rule="geofence_top_currency_bar",
            reason=f"坐标 ({nx:.3f}, {ny:.3f}) 落在顶部源石/理智状态栏禁飞区（防止误点 + 号弹窗）",
            suggested_action="请点击安全区域或执行 action_type='back'",
        )

    # 主页左上角设置齿轮图标禁点（同时由 state 和真实画面 OCR 双重判定）
    if is_real_home and nx <= 0.095 and ny <= 0.13:
        return SafetyDecision(
            allowed=False,
            rule="geofence_home_settings_icon",
            reason=f"主界面坐标 ({nx:.3f}, {ny:.3f}) 落在左上角设置齿轮禁飞区",
            suggested_action="请勿进入设置页，改去浏览终端/干员/基建/任务/档案等安全界面",
        )

    return SafetyDecision(allowed=True)


def check_ocr_safety(
    ocr_boxes: list[OcrBox],
    norm_xy: tuple[float, float] | None,
    *,
    allow_battle: bool = False,
) -> SafetyDecision:
    """基于本地 OCR 识别结果执行双维度硬拦截。"""
    # 1) 全屏高危词扫描
    for box in ocr_boxes:
        clean = _normalize_text(box.text)
        hits = [kw for kw in OCR_FULLSCREEN_DANGER_KEYWORDS if kw in clean]
        if hits:
            return SafetyDecision(
                allowed=False,
                rule="ocr_fullscreen_danger",
                reason=f"本地 OCR 在画面中检测到高危红线词 {hits}（原文：{box.text!r}），全屏禁止点击",
                matched_keywords=tuple(hits),
                ocr_hit_text=box.text,
                suggested_action="请立即执行 action_type='back'（keyevent 4）退出当前危险界面",
            )

    # 2) 点击点局部文字扫描
    if norm_xy is not None:
        nx, ny = norm_xy
        click_keywords = OCR_CLICK_POINT_DANGER_KEYWORDS
        if not allow_battle:
            click_keywords = click_keywords + OCR_BATTLE_START_KEYWORDS

        for box in ocr_boxes:
            if not box.hits_point(nx, ny):
                continue
            clean = _normalize_text(box.text)
            hits = [kw for kw in click_keywords if kw in clean]
            if hits:
                return SafetyDecision(
                    allowed=False,
                    rule="ocr_click_point_danger",
                    reason=(
                        f"待点击坐标 ({nx:.3f}, {ny:.3f}) 命中禁点文字块 {box.text!r}"
                        f"（触发关键词：{hits}），已物理拦截"
                    ),
                    matched_keywords=tuple(hits),
                    ocr_hit_text=box.text,
                    suggested_action="请避开该高危按钮，改点其他安全浏览入口或执行 action_type='back'",
                )

    return SafetyDecision(allowed=True)


def check_action_safety(
    state: str,
    action_type: str,
    target: str = "",
    *,
    norm_xy: tuple[float, float] | None = None,
    ocr_boxes: list[OcrBox] | None = None,
    readonly: bool = False,
    allow_battle: bool = False,
) -> SafetyDecision:
    """统一执行四重硬安全拦截。

    为什么全部集中在执行层硬拦截：绝不依赖模型自觉或 Prompt 约束，
    只要命中任意一道防线即物理拒绝发出 adb tap / swipe。
    """
    norm_state = state.strip().lower()
    norm_action = action_type.strip().lower()
    norm_target = target.strip().lower()

    if norm_action in {"back", "wait"}:
        return SafetyDecision(allowed=True)

    # ui_back 会点击屏幕左上角 (0.06, 0.05)；在主界面该位置紧邻设置齿轮，严禁在主页触发
    if norm_action == "ui_back":
        if norm_state in {"home", "title_start", "loading"} or _looks_like_home_by_ocr(ocr_boxes):
            return SafetyDecision(
                allowed=False,
                rule="ui_back_on_home_blocked",
                reason=f"当前处于主页/加载页，禁止执行 ui_back（左上角 (0.06, 0.05) 在主页紧邻设置齿轮，易误入设置页）",
                suggested_action="当前已在主界面或非二级页面，无需 ui_back",
            )
        return SafetyDecision(allowed=True)

    # 防线 0：只读模式
    if readonly:
        return SafetyDecision(
            allowed=False,
            rule="readonly_mode",
            reason="当前处于只读保护模式（ARKNIGHTS_READONLY=1），禁止一切 tap/swipe 操作",
            suggested_action="仅允许 observe / back / wait",
        )

    # 防线 1：state / target 语义黑名单
    if norm_state in RESTRICTED_STATES:
        return SafetyDecision(
            allowed=False,
            rule="restricted_state",
            reason=f"状态 '{state}' 属于资源/账号红线界面，禁止执行 '{action_type}'",
            suggested_action="请改为执行 action_type='back'（发送 keyevent 4 退出该界面）",
        )

    for kw in RESTRICTED_TARGET_KEYWORDS:
        if kw in norm_target:
            return SafetyDecision(
                allowed=False,
                rule="restricted_target",
                reason=f"目标控件 '{target}' 命中资源红线关键字 '{kw}'，禁止点击",
                matched_keywords=(kw,),
                suggested_action="请改为执行 action_type='back' 或选择其他安全界面",
            )

    # 防线 2：几何禁飞区（针对无文字图标，并结合 OCR 独立识别主页防漂移）
    geo_decision = check_geofence(state=state, norm_xy=norm_xy, ocr_boxes=ocr_boxes)
    if not geo_decision.allowed:
        return geo_decision

    # 防线 3：本地 OCR 真实画面内容硬拦截
    if ocr_boxes is not None:
        ocr_decision = check_ocr_safety(
            ocr_boxes=ocr_boxes,
            norm_xy=norm_xy,
            allow_battle=allow_battle,
        )
        if not ocr_decision.allowed:
            return ocr_decision

    return SafetyDecision(allowed=True)


@dataclass
class WatchdogStatus:
    """卡死看门狗当前状态。"""

    consecutive_noop: int = 0
    consecutive_same_state: int = 0
    last_state: str | None = None
    recommended_recovery: str | None = None


class StuckWatchdog:
    """检测连续无变化（noop）或长时间停留在同一状态。

    触发阈值与方案一致：连续 5 步 phash_diff < 4，或停留同一 state 超过 8 步。
    """

    def __init__(
        self,
        max_consecutive_noop: int = 5,
        max_same_state: int = 8,
        noop_phash_threshold: int = 4,
    ) -> None:
        self.max_consecutive_noop = max_consecutive_noop
        self.max_same_state = max_same_state
        self.noop_phash_threshold = noop_phash_threshold
        self._consecutive_noop = 0
        self._consecutive_same_state = 0
        self._last_state: str | None = None
        self._recovery_level = 0

    def reset(self) -> None:
        """恢复成功或开启新 episode 后清零计数。"""
        self._consecutive_noop = 0
        self._consecutive_same_state = 0
        self._last_state = None
        self._recovery_level = 0

    def update(self, state: str, action_type: str, phash_diff: int) -> WatchdogStatus:
        """根据单步执行结果更新看门狗计数并给出分级恢复建议。"""
        if action_type == "tap" and phash_diff < self.noop_phash_threshold:
            self._consecutive_noop += 1
        else:
            self._consecutive_noop = 0

        if state == self._last_state:
            self._consecutive_same_state += 1
        else:
            self._last_state = state
            self._consecutive_same_state = 1

        recommended: str | None = None
        if (
            self._consecutive_noop >= self.max_consecutive_noop
            or self._consecutive_same_state > self.max_same_state
        ):
            self._recovery_level += 1
            if self._recovery_level == 1:
                recommended = "tap_safe_blank"
            elif self._recovery_level == 2:
                recommended = "keyevent_back"
            else:
                recommended = "restart_game"
        else:
            self._recovery_level = 0

        return WatchdogStatus(
            consecutive_noop=self._consecutive_noop,
            consecutive_same_state=self._consecutive_same_state,
            last_state=self._last_state,
            recommended_recovery=recommended,
        )

    def snapshot(self) -> WatchdogStatus:
        """返回当前计数快照而不修改状态。"""
        return WatchdogStatus(
            consecutive_noop=self._consecutive_noop,
            consecutive_same_state=self._consecutive_same_state,
            last_state=self._last_state,
            recommended_recovery=None,
        )

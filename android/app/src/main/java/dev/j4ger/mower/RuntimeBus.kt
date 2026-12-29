package dev.j4ger.mower

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update

/** 状态边框四态（plan §4.1）。DETOUR/FAIL_SAFE 为 M5 降级链预留位。 */
enum class BorderMode { IDLE, MOWING, DETOUR, FAIL_SAFE }

/** 主工作模式：常规全日常流水线 / 实时作战 AI。 */
enum class WorkMode { DAILY, COMBAT_AI }

/** 作战策略模型资产就绪度。 */
enum class CombatModelStatus { NOT_IMPORTED, DEMO_MOCK, V7_INT8_READY }

/** 作战执行模式：只读幽灵预演（零触控硬锁） / 主动接管控制。 */
enum class CombatExecMode { DRY_RUN, TAKEOVER }

/** 归一化屏幕矩形 [0, 1]（供幽灵覆层与校准预览共用，UI 层不直接依赖 UniFFI 类型）。 */
data class NormRectUi(val x0: Float, val y0: Float, val x1: Float, val y1: Float)

/** 归一化有向箭头 (x1, y1) -> (x2, y2)。 */
data class NormArrowUi(val x1: Float, val y1: Float, val x2: Float, val y2: Float)

/** 实时作战幽灵覆层与遥测投影（高频 4fps 更新，独立于主 RuntimeState 避免触发整屏 Compose 重组）。 */
data class CombatHudState(
    val active: Boolean = false,
    val dryRun: Boolean = true,
    val backendTag: String = "演示模式",
    val fps: Float = 0f,
    val latencyMs: Float = 0f,
    val trialIdx: Int = 1,
    val badgeText: String = "待机",
    val confidence: Float = 0f,
    val tileBox: NormRectUi? = null,
    val dockBox: NormRectUi? = null,
    val dragArrow: NormArrowUi? = null,
    val dirVector: NormArrowUi? = null,
    val radialTarget: NormRectUi? = null,
    val failSafeReason: String? = null,
    val calibrationPreviewActive: Boolean = false,
    /** 日常超轻提示模式：隐藏左上角遥测徽章与网格，仅在落点/滑动处绘制 650ms 轻量涟漪或虚线箭头与短标签。 */
    val minimalOverlay: Boolean = false,
    val timestampMs: Long = 0L,
)

/** 事件流水行（调试页 / CLI events 用）。 */
data class LogLine(val at: Long, val text: String)

/** 单个日常任务的运行进度摘要（从 Rust EngineTick 投影，UI 层不直接依赖 uniffi 类型）。 */
data class TaskReportUi(
    val id: String,
    val label: String,
    val status: String,
    val summary: String,
)

/** 非阻塞待关注事项（如公招保留的「高级资深干员」槽位，收工后在通知与面板汇总展示）。 */
data class AttentionUi(
    val taskId: String,
    val level: String,
    val title: String,
    val detail: String,
)

/** 历史运行记录条目（持久化到 MowerPrefs，在「历史记录」抽屉中展示）。 */
data class RunRecordUi(
    val finishedAtMs: Long,
    val title: String,
    val detail: String,
    val ok: Boolean,
    val attentionCount: Int,
)

/** 帧回环运行状态：CaptureService / 无障碍服务写，面板读。 */
data class RuntimeState(
    val capturing: Boolean = false,
    val accessibilityReady: Boolean = false,
    val frameSize: String = "",
    val framesProcessed: Long = 0,
    val lastAction: String = "—",
    val tapsDispatched: Long = 0,
    val message: String = "待命",
    val border: BorderMode = BorderMode.IDLE,
    /** INTERACTIVE：面板展开，帧流关断 + 手势取消（plan §4.2）。 */
    val interactive: Boolean = false,
    /** TARGET_HIDDEN：游戏不可见/锁屏，帧流挂起不空转（plan §3.3）。 */
    val targetHidden: Boolean = false,
    /** 农场模式（M3 刷理智）：开启后帧流走 T1 识别 + FSM 决策。默认开（M3 主用途）。 */
    val farmMode: Boolean = true,
    /** 视觉模型影子调试模式：开启后仅跑 MowerUIEncoder 识别与高危检测并写日志，绝不注入点击。 */
    val uiShadowMode: Boolean = false,
    /** v2 日常计划开关：签到/邮件/任务。 */
    val enableCheckinMissions: Boolean = true,
    /** v2 日常计划开关：公开招募（高资/资深自动保留不消耗并记入待关注）。 */
    val enableRecruit: Boolean = true,
    /** 公开招募是否允许自动刷新 3★ 词条。 */
    val allowRecruitRefresh: Boolean = true,
    /** Phase 3 日常计划开关：基建收菜与换班（待办抽屉一键收取 + 疲劳巡检 + 线索）。 */
    val enableBase: Boolean = true,
    /** Phase 3 日常计划开关：好友访问与信用商店采购（零高危红线守护）。 */
    val enableCreditMall: Boolean = true,
    /** v2 日常计划开关：刷理智（理智不足干净收工并继续后续任务）。 */
    val enableFarmSanity: Boolean = true,
    /** v2 指定刷取关卡号（留空 = 续刷上次作战；如 "1-7" / "CE-6" 走寻字选关）。 */
    val targetStage: String = "",
    /** 入场理智初值（手动填；stage_detail 稳定帧自动由 PP-OCRv4 校准）。 */
    val sanityInput: Int = 30,
    /** 最大轮数（UI / CLI rounds 可调，用于日常计划的刷理智任务）。 */
    val maxRounds: Int = 10,
    /** 是否允许使用理智顶液（永不碎源石，源石页由双头高危红线永久熔断）。 */
    val allowRefill: Boolean = false,
    /** 外观模式：system / light / dark。 */
    val themeMode: String = "system",
    /** 瑞士编辑志强调色板：lime（酸柠）/ orange（国际橙）/ cyan（电光青）。 */
    val uiAccent: String = "lime",
    /** Android 12+ Material You 壁纸动态取色开关。 */
    val dynamicColor: Boolean = true,
    /** 本地持久化的历史运行记录（最新在前）。 */
    val runHistory: List<RunRecordUi> = emptyList(),
    val farmPhase: String = "",
    val farmRound: Long = 0,
    val farmSanity: Long = -1,
    /** v2 当前执行的日常任务标签与进度（Rust 单一真相源）。 */
    val activeTaskLabel: String = "",
    val taskIndex: Int = 0,
    val taskTotal: Int = 0,
    val statusGlyphCore: String = "",
    val assetSummary: String = "",
    val taskReports: List<TaskReportUi> = emptyList(),
    val attentions: List<AttentionUi> = emptyList(),
    /** 多客户端待选（非空时面板显示选择器）。 */
    val clientChoices: List<GameLauncher.Client> = emptyList(),
    /** 最近一次 T1 识别的屏幕 id（null = 未识别/未知屏）。 */
    val lastScreen: String? = null,
    /// 停机原因（StopReason 枚举名）；null = 还在跑或未启用农场
    val stopReason: String? = null,
    /// 停机原因对应的面向人提示（文案在 Rust 侧，Kotlin 不维护映射表）
    val stopHint: String? = null,
    /** 感知模型是否可用（APK 已内置 MowerUIEncoder v1.1，默认就绪；启动加载失败时置 false）。 */
    val farmAvailable: Boolean = true,
    /** 物理屏逻辑尺寸（横屏），手动动作 / 坐标换算用；0 = 未知。 */
    val screenW: Int = 0,
    val screenH: Int = 0,
    /** 最近一次帧转储文件路径（adb pull 用）。 */
    val lastDumpPath: String = "",
    /** 事件流水（环形，保留最近 RuntimeBus.MAX_EVENTS 条）。 */
    val events: List<LogLine> = emptyList(),
    /** 主工作模式（日常 / 实时作战 AI）。 */
    val workMode: WorkMode = WorkMode.DAILY,
    /** 作战策略 ONNX 模型探测状态。 */
    val combatModelStatus: CombatModelStatus = CombatModelStatus.NOT_IMPORTED,
    /** 作战策略后端摘要（如模型大小 / Demo 说明）。 */
    val combatModelInfo: String = "",
    /** 作战执行档位：默认仅预演（DRY_RUN），防冷启动误接管。 */
    val combatExecMode: CombatExecMode = CombatExecMode.DRY_RUN,
    /** 跨试次保留递归记忆 h_mem（重启关卡不清空战术记忆）。 */
    val combatRetryMemory: Boolean = false,
    /** 是否绘制全屏战术幽灵覆层。 */
    val combatGhostOverlay: Boolean = true,
    /** 是否叠加 16:9 参考校准网格。 */
    val combatShowGrid: Boolean = false,
    /** 预演模式下是否记录虚拟手势校验日志（绝不触发真实触控）。 */
    val combatLogDryRunGestures: Boolean = true,
    /** 检测到人工触屏时是否立即暂停并取消在途手势。 */
    val combatInterruptOnTouch: Boolean = true,
    /** 日常自动化模式下是否以超轻涟漪/虚线箭头实时提示下一步点击/滑动落点。 */
    val dailyActionOverlay: Boolean = true,
    /** 最近一次手势执行/预演状态摘要。 */
    val lastGestureStatus: String = "—",
)

object RuntimeBus {
    /** 事件流水容量：足够回看一轮刷理智的关键转移，又不至于撑爆重组。 */
    const val MAX_EVENTS = 200

    private val _state = MutableStateFlow(RuntimeState())
    val state: StateFlow<RuntimeState> = _state

    private val _combatHud = MutableStateFlow(CombatHudState())
    val combatHud: StateFlow<CombatHudState> = _combatHud

    /** 原子读改写：捕获线程 / 注入线程 / 主线程并发更新时不丢字段。 */
    fun update(transform: (RuntimeState) -> RuntimeState) {
        _state.update(transform)
    }

    /** 原子更新作战 HUD 覆层与遥测态（独立 StateFlow，隔离高频帧刷新）。 */
    fun updateCombatHud(transform: (CombatHudState) -> CombatHudState) {
        _combatHud.update(transform)
    }

    /** 瞬间清空作战 HUD（切后台、人工打断、熔断或停机时调用）。 */
    fun clearCombatHud() {
        _combatHud.value = CombatHudState()
    }

    /** 追加事件流水（调试页与 CLI events 命令共用）。 */
    fun log(text: String) {
        val line = LogLine(System.currentTimeMillis(), text)
        _state.update { s -> s.copy(events = (s.events + line).takeLast(MAX_EVENTS)) }
    }

    /** 清空事件流水（调试页"清空"按钮；CLI 侧没有对应命令，属界面便利）。 */
    fun clearEvents() {
        _state.update { s -> s.copy(events = emptyList()) }
    }
}

/** 农场阶段 → 中文标签（面板状态卡与常驻通知共用同一映射）。 */
fun phaseLabel(phase: String): String = when (phase) {
    "nav" -> "导航中"
    "wait" -> "战斗进行中"
    "dismiss" -> "结算中"
    "done" -> "已完成"
    "failsafe" -> "已停机（需人工介入）"
    else -> "准备中"
}

/**
 * 状态字形：一个汉字概括"现在在做什么"。
 *
 * 悬浮球只有 46dp，放不下整句，但那个字必须与面板的标题同源——否则状态一多两处
 * 就会各说各的（今天悬浮球显示"待"、面板显示"待命"这种，还能对得上；再多几种
 * 状态必然错位）。放在这里当单一真相源。
 */
fun statusGlyph(s: RuntimeState): String = when {
    s.border == BorderMode.FAIL_SAFE -> "停"
    s.interactive -> "缓"
    !s.capturing -> "待"
    s.workMode == WorkMode.COMBAT_AI -> if (s.combatExecMode == CombatExecMode.DRY_RUN) "演" else "战"
    s.statusGlyphCore.isNotEmpty() -> s.statusGlyphCore
    s.farmPhase == "wait" -> "战"
    s.farmPhase == "dismiss" -> "结"
    s.farmPhase == "done" -> "完"
    s.farmPhase == "failsafe" -> "停"
    s.farmPhase.isEmpty() -> "捕"
    else -> "导"
}

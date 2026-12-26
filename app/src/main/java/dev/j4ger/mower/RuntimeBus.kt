package dev.j4ger.mower

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update

/** 状态边框四态（plan §4.1）。DETOUR/FAIL_SAFE 为 M5 降级链预留位。 */
enum class BorderMode { IDLE, MOWING, DETOUR, FAIL_SAFE }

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

/** 帧回环运行状态：CaptureService / 无障碍服务写，面板读。 */
data class RuntimeState(
    val capturing: Boolean = false,
    val accessibilityReady: Boolean = false,
    val frameSize: String = "",
    val framesProcessed: Long = 0,
    val stillFrames: Long = 0,
    val lastChangedRatio: Float = -1f,
    val lastAction: String = "—",
    val tapsDispatched: Long = 0,
    val message: String = "待命",
    /** M1 回环验证开关：开启后连续静止约 2.5s 点击屏幕中心（默认关）。 */
    val testHeartbeat: Boolean = false,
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
    /** v2 日常计划开关：刷理智（理智不足干净收工并继续后续任务）。 */
    val enableFarmSanity: Boolean = true,
    /** v2 指定刷取关卡号（留空 = 续刷上次作战；如 "1-7" / "CE-6" 走寻字选关）。 */
    val targetStage: String = "",
    /** 入场理智初值（手动填；stage_detail 稳定帧自动由 PP-OCRv4 校准）。 */
    val sanityInput: Int = 30,
    /** 最大轮数（FarmConfig.maxRounds，UI / CLI rounds 可调）。 */
    val maxRounds: Int = 10,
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
    /// 游戏内置「连续作战」批次次数（1 = 逐轮；下次启动生效）
    val batchSize: Int = 1,
    /** 感知模型/素材是否可用（APK 已内置 MowerUIEncoder v1.1，默认就绪；启动加载失败时由 CaptureService 置 false）。 */
    val farmAvailable: Boolean = true,
    /** 物理屏逻辑尺寸（横屏），手动动作 / 坐标换算用；0 = 未知。 */
    val screenW: Int = 0,
    val screenH: Int = 0,
    /** 最近一次帧转储文件路径（adb pull 用）。 */
    val lastDumpPath: String = "",
    /** 事件流水（环形，保留最近 RuntimeBus.MAX_EVENTS 条）。 */
    val events: List<LogLine> = emptyList(),
)

object RuntimeBus {
    /** 事件流水容量：足够回看一轮刷理智的关键转移，又不至于撑爆重组。 */
    const val MAX_EVENTS = 200

    private val _state = MutableStateFlow(RuntimeState())
    val state: StateFlow<RuntimeState> = _state

    /** 原子读改写：捕获线程 / 注入线程 / 主线程并发更新时不丢字段。 */
    fun update(transform: (RuntimeState) -> RuntimeState) {
        _state.update(transform)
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
    s.statusGlyphCore.isNotEmpty() -> s.statusGlyphCore
    s.farmPhase == "wait" -> "战"
    s.farmPhase == "dismiss" -> "结"
    s.farmPhase == "done" -> "完"
    s.farmPhase == "failsafe" -> "停"
    s.farmPhase.isEmpty() -> "捕"
    else -> "导"
}

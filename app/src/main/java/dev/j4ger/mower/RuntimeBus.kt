package dev.j4ger.mower

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update

/** 状态边框四态（plan §4.1）。DETOUR/FAIL_SAFE 为 M5 降级链预留位。 */
enum class BorderMode { IDLE, MOWING, DETOUR, FAIL_SAFE }

/** 事件流水行（调试页 / CLI events 用）。 */
data class LogLine(val at: Long, val text: String)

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
    /** 入场理智初值（手动填；OCR 校准接线后自动）。 */
    val sanityInput: Int = 30,
    /** 最大轮数（FarmConfig.maxRounds，UI / CLI rounds 可调）。 */
    val maxRounds: Int = 10,
    val farmPhase: String = "",
    val farmRound: Long = 0,
    val farmSanity: Long = -1,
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
    /** 指纹库是否加载成功（false = 农场模式不可用，已降级回环）。 */
    val farmAvailable: Boolean = false,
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

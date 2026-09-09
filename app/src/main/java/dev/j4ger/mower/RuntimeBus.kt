package dev.j4ger.mower

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** 状态边框四态（plan §4.1）。DETOUR/FAIL_SAFE 为 M5 降级链预留位。 */
enum class BorderMode { IDLE, MOWING, DETOUR, FAIL_SAFE }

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
    val farmPhase: String = "",
    val farmRound: Long = 0,
    val farmSanity: Long = -1,
    /** 多客户端待选（非空时面板显示选择器）。 */
    val clientChoices: List<GameLauncher.Client> = emptyList(),
)

object RuntimeBus {
    private val _state = MutableStateFlow(RuntimeState())
    val state: StateFlow<RuntimeState> = _state

    fun update(transform: (RuntimeState) -> RuntimeState) {
        _state.value = transform(_state.value)
    }
}

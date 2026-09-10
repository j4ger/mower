package dev.j4ger.mower.core

import android.util.Log
import dev.j4ger.mower.RuntimeBus
import uniffi.mower_core.Action
import uniffi.mower_core.FarmConfig
import uniffi.mower_core.FarmEngine
import uniffi.mower_core.FarmTick
import uniffi.mower_core.ScreenClassifier

/**
 * 刷理智驱动（plan §7.2）：每帧 T1 识别屏幕 → 喂 FarmEngine → 分发 Action。
 *
 * 时序模型：CaptureService 在 LOW 节流（250ms）下每帧调用 [onFrame]；
 * 驱动内部按 FSM 的 settle/should_issue 决定何时（重）发导航动作，
 * 避免每帧重复点击。
 */
class FarmDriver(
    dbText: String,
    config: FarmConfig,
    /** 动作执行回调：Tap/Swipe 已换算为屏幕坐标；返回是否成功。 */
    private val dispatch: (Action) -> Unit,
    private val onProgress: (FarmTick) -> Unit,
) {
    private val classifier: ScreenClassifier?
    private val engine: FarmEngine = FarmEngine(config, nowMs())
    private var lastTick: FarmTick? = null
    private var paused = false

    init {
        classifier = runCatching { ScreenClassifier.fromDbText(dbText) }
            .onFailure { Log.e(TAG, "指纹库加载失败，农场模式不可用: ${it.message}") }
            .getOrNull()
        Log.i(TAG, "FarmDriver init: ${classifier?.screenCount() ?: 0} 个屏幕")
    }

    val available: Boolean get() = classifier != null

    /** 入场 OCR 校准理智（当前版本由调用方提供初值；OCR 接线后自动填入）。 */
    fun calibrateSanity(value: UInt) = engine.calibrateSanity(value)

    /** 恢复一律重同步：INTERACTIVE / 熄屏恢复后平移 FSM 时间基线（plan 铁律 5）。 */
    fun resync() {
        engine.resync(System.currentTimeMillis().toULong())
        RuntimeBus.log("农场 FSM 已重同步（时间基线平移）")
    }

    fun pause() {
        paused = true
    }

    fun resume() {
        paused = false
    }

    fun phase(): String = engine.phase()

    fun roundsDone(): UInt = engine.roundsDone()

    fun sanity(): Long = engine.sanityEstimate()

    /**
     * 每帧入口。[frame] 为半分辨率 RGBA 字节。
     * 返回当前屏幕身份（供 UI/日志），未识别为 null。
     */
    fun onFrame(frame: ByteArray, width: Int, height: Int): String? {
        if (paused) return null
        val clf = classifier ?: return null
        val now = nowMs()

        val screen = runCatching {
            clf.identify(frame, width.toUInt(), height.toUInt())?.screen
        }.getOrElse {
            Log.w(TAG, "T1 识别异常: ${it.message}")
            null
        }

        // 边表驱动：喂观测即出动作（认屏即推，无需单独"发步"）
        val tick = engine.onObs(screen, changed = true, nowMs = now)
        handle(tick)
        return screen
    }

    private fun handle(tick: FarmTick) {
        val prev = lastTick
        lastTick = tick
        if (prev?.note != tick.note || prev?.roundsDone != tick.roundsDone) {
            Log.i(
                TAG,
                "[farm] phase=${tick.phase} round=${tick.roundsDone} sanity=${tick.sanity} " +
                    "${tick.note} → ${describe(tick.action)}",
            )
            RuntimeBus.log("[${tick.phase}] ${tick.note} → ${describe(tick.action)}")
        }
        onProgress(tick)
        when (tick.action) {
            is Action.Tap, is Action.Swipe, Action.Back -> dispatch(tick.action)
            is Action.Wait -> { /* 等待由帧节流天然实现，无需阻塞 */ }
            Action.DoNothing -> { /* 继续观察 */ }
            Action.PauseCapture -> {
                Log.w(TAG, "[farm] FAIL_SAFE: ${tick.note}")
                RuntimeBus.log("FAIL_SAFE：${tick.note}")
                pause()
            }
            else -> Unit
        }
    }

    private fun describe(a: Action): String = when (a) {
        is Action.Tap -> "Tap(%.3f,%.3f)".format(a.x, a.y)
        is Action.Swipe -> "Swipe(%.3f,%.3f→%.3f,%.3f)".format(a.x0, a.y0, a.x1, a.y1)
        is Action.Wait -> "Wait(${a.ms}ms)"
        Action.Back -> "Back"
        Action.DoNothing -> "DoNothing"
        Action.PauseCapture -> "PauseCapture"
        else -> a.toString()
    }

    private fun nowMs(): ULong = System.currentTimeMillis().toULong()

    companion object {
        private const val TAG = "Mower"
    }
}

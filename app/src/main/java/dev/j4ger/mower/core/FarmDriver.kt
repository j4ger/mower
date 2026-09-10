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
 * 驱动内部按 FSM 的 settle/守卫核验决定何时（重）发导航动作，
 * 避免每帧重复点击。
 *
 * 实验分支：[routeScript] 非空时决策路由走 Lua 脚本（可热换），null = 静态边表。
 */
class FarmDriver(
    /** 任务 id（任务注册表选取；未注册任务构造抛 FarmException → 农场不可用） */
    task: String,
    dbText: String,
    config: FarmConfig,
    /** 决策路由脚本；null = 静态边表（默认） */
    routeScript: String?,
    /** 模板包（.tpl 原始字节，TapTpl 定位用；空 = 定位不可用） */
    templates: List<ByteArray>,
    /** 动作执行回调：Tap/Swipe 已换算为屏幕坐标；返回是否成功。 */
    private val dispatch: (Action) -> Unit,
    private val onProgress: (FarmTick) -> Unit,
) {
    private val taskCopy: String = task
    private val configCopy: FarmConfig = config
    private val templatesCopy: List<ByteArray> = templates
    private val classifier: ScreenClassifier?
    @Volatile
    private var engine: FarmEngine? = try {
        FarmEngine(task, config, nowMs(), routeScript, templates)
    } catch (e: uniffi.mower_core.FarmException) {
        Log.e(TAG, "任务未注册，农场模式不可用: ${e.message}")
        null
    }
    private var lastTick: FarmTick? = null
    private var paused = false

    init {
        classifier = runCatching { ScreenClassifier.fromDbText(dbText) }
            .onFailure { Log.e(TAG, "指纹库加载失败，农场模式不可用: ${it.message}") }
            .getOrNull()
        Log.i(TAG, "FarmDriver init: ${classifier?.screenCount() ?: 0} 个屏幕, ${templates.size} 模板, route=${engine?.routeBackend()}")
    }

    val available: Boolean get() = classifier != null && engine != null

    /** 路由后端标识（static / lua），调试面板与日志用。 */
    fun routeBackend(): String = engine?.routeBackend() ?: "none"

    /**
     * 热换路由脚本（实验语义）：重建引擎，阶段/轮数/计数归零，从导航重新开始。
     * 不重启捕获、不重新授权——这是 Lua 路由的免重编译迭代收益。
     */
    fun reload(routeScript: String?) {
        engine = try {
            FarmEngine(taskCopy, configCopy, nowMs(), routeScript, templatesCopy)
        } catch (e: uniffi.mower_core.FarmException) {
            Log.e(TAG, "热换失败（任务未注册）: ${e.message}")
            null
        }
        lastTick = null
        RuntimeBus.log("农场路由热换 → ${engine?.routeBackend()}")
    }

    /** 入场 OCR 校准计数（当前版本由调用方提供初值；OCR 接线后自动填入）。 */
    fun calibrateSanity(value: UInt) = engine?.calibrateCount(value)

    /** 恢复一律重同步：INTERACTIVE / 熄屏恢复后平移 FSM 时间基线（plan 铁律 5）。 */
    fun resync() {
        engine?.resync(System.currentTimeMillis().toULong())
        RuntimeBus.log("农场 FSM 已重同步（时间基线平移）")
    }

    fun pause() {
        paused = true
    }

    fun resume() {
        paused = false
    }

    fun phase(): String = engine?.phase() ?: "none"

    fun roundsDone(): UInt = engine?.roundsDone() ?: 0u

    fun sanity(): Long = engine?.countEstimate() ?: -1L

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

        // 边表驱动：喂完整帧（TapTpl 定位在 Rust 侧现场解算，找到才点）
        val tick = engine?.onFrame(frame, width.toUInt(), height.toUInt(), screen, changed = true, nowMs = now)
            ?: return screen
        handle(tick)
        return screen
    }

    private fun handle(tick: FarmTick) {
        val prev = lastTick
        lastTick = tick
        if (prev?.note != tick.note || prev?.roundsDone != tick.roundsDone) {
            Log.i(
                TAG,
                "[farm] phase=${tick.phase} round=${tick.roundsDone} count=${tick.count} " +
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

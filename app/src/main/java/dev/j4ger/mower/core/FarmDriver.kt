package dev.j4ger.mower.core

import android.util.Log
import dev.j4ger.mower.RuntimeBus
import uniffi.mower_core.Action
import uniffi.mower_core.FarmConfig
import uniffi.mower_core.FarmEngine
import uniffi.mower_core.FarmTick
import uniffi.mower_core.TargetBlob

/**
 * 刷理智驱动（plan §7.2）：每帧把帧交给 FarmEngine，识别与定位都在 Rust 内完成（ADR-0004）。
 *
 * 时序模型：CaptureService 在 LOW 节流（250ms）下每帧调用 [onFrame]；
 * 驱动内部按 FSM 的 settle/守卫核验决定何时（重）发导航动作，
 * 避免每帧重复点击。
 *
 * 实验分支：[routeScript] 非空时决策路由走 Lua 脚本（可热换），null = 静态边表。
 */
class FarmDriver private constructor(
    private val engineFactory: () -> FarmEngine?,
    /** 动作执行回调：Tap/Swipe 已换算为屏幕坐标；返回是否成功。 */
    private val dispatch: (Action) -> Unit,
    private val onProgress: (FarmTick) -> Unit,
) {
    /** 兼容旧版模板/规则路径的构造（保留供离线/回退路径使用）。 */
    constructor(
        task: String,
        targets: List<TargetBlob>,
        rules: String,
        config: FarmConfig,
        dispatch: (Action) -> Unit,
        onProgress: (FarmTick) -> Unit,
    ) : this(
        engineFactory = {
            try {
                FarmEngine(task, config, System.currentTimeMillis().toULong(), targets, rules)
            } catch (e: uniffi.mower_core.FarmException) {
                Log.e(TAG, "农场不可用（任务未注册或感知素材缺失）: ${e.message}")
                null
            }
        },
        dispatch = dispatch,
        onProgress = onProgress,
    )

    @Volatile
    private var engine: FarmEngine? = engineFactory()
    private var lastTick: FarmTick? = null
    @Volatile
    private var paused = false

    init {
        Log.i(
            TAG,
            "FarmDriver init: ${engine?.assetCounts() ?: "无素材"}, route=${engine?.routeBackend()}",
        )
    }

    val available: Boolean get() = engine != null

    /** 路由后端标识（ui_encoder / ui_encoder_shadow / static / lua），调试面板与日志用。 */
    fun routeBackend(): String = engine?.routeBackend() ?: "none"

    /** 重建引擎（阶段/轮数/计数归零）。 */
    fun reload() {
        engine = engineFactory()
        lastTick = null
        RuntimeBus.log("农场引擎重建 → ${engine?.routeBackend()}")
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

    /** 是否已进入终态（failsafe/done）：看门狗重连时绝不可把已停机的引擎拉回运行。 */
    fun isTerminal(): Boolean = phase() in setOf("failsafe", "done")

    fun close() {
        paused = true
        runCatching { engine?.close() }
        engine = null
    }

    fun roundsDone(): UInt = engine?.roundsDone() ?: 0u

    fun sanity(): Long = engine?.countEstimate() ?: -1L

    /**
     * 每帧入口。[frame] 为半分辨率 RGBA 字节。
     *
     * 识别与定位都在 Rust 内完成（ADR-0004）：Kotlin 只递字节、不参与感知判断，
     * 因此这里不再有"先分类再喂屏 id"的两段式。
     * 返回识别到的屏名（供 UI/日志），未识别为 null。
     */
    fun onFrame(frame: ByteArray, width: Int, height: Int): String? {
        if (paused) return null
        val engine = engine ?: return null
        val tick = engine.onFrame(frame, width.toUInt(), height.toUInt(), changed = true, nowMs = nowMs())
        handle(tick)
        return tick.screen?.takeIf { it.isNotEmpty() }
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
        // P0 安全防线：任何高危/熔断信号必须立即取消无障碍队列中的在途延迟手势，
        // 防止上一帧排队点击在 80-300ms 后落入刚弹出的高危/付费确认框。
        if (tick.cancelPending || tick.action == Action.PauseCapture || tick.phase == "failsafe") {
            dev.j4ger.mower.accessibility.MowerAccessibilityService.instance?.cancelPendingGestures()
        }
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

        /**
         * 新主线构造（ADR-0005）：直接使用 MowerUIEncoder v1.1 ONNX 作为感知层，
         * 无需手工 `.tgt` 模板或 Lua 脚本；[shadowMode] 为 true 时仅识别不点屏。
         */
        fun fromUiEncoder(
            task: String,
            config: FarmConfig,
            ortLibPath: String,
            modelDir: String,
            ocrDir: String?,
            shadowMode: Boolean,
            dispatch: (Action) -> Unit,
            onProgress: (FarmTick) -> Unit,
        ): FarmDriver = FarmDriver(
            engineFactory = {
                try {
                    FarmEngine.newWithUiEncoder(
                        task = task,
                        config = config,
                        nowMs = System.currentTimeMillis().toULong(),
                        ortLibPath = ortLibPath,
                        modelDir = modelDir,
                        ocrDir = ocrDir,
                        shadowMode = shadowMode,
                    )
                } catch (e: uniffi.mower_core.FarmException) {
                    Log.e(TAG, "UiEncoder 农场初始化失败: ${e.message}")
                    null
                }
            },
            dispatch = dispatch,
            onProgress = onProgress,
        )
    }
}

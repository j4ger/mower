package dev.j4ger.mower.accessibility

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.os.Build
import android.os.Handler
import android.os.SystemClock
import android.util.Log
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.capture.DisplayViewportMeta
import uniffi.mower_core.GestureStep
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.hypot

/**
 * 实时作战多步手势执行器（运行在无障碍独立 `injectHandler` 线程）。
 *
 * 为什么不能复用简单 `postDelayed(tap)`：
 * 1. 干员部署包含「拖到格子 → 停顿/衔接 → 划出朝向」多步序列，任意一步被熔断或人工打断时，
 *    必须通过 `activeToken` 立即作废后续步骤，绝不让半截手势继续落到错误界面；
 * 2. API 26+ 连续笔画（`willContinue = true`）若中途被取消而未发抬起笔画，系统会残留“卡死手指”，
 *    因此 `openStroke` 严格限定在 `injectHandler` 单线程内读写，且普通动作消息统一打 `ACTION_MSG_TOKEN`，
 *    确保 `cancelAll()` 只清除待执行动作而不误删 1ms 防卡死抬指 Runnable；
 * 3. `dryRun = true` 构成 Kotlin 侧第二道硬件锁：只执行坐标校验、安全区夹紧与遥测记录，绝不调用 `dispatchGesture`。
 */
class GestureExecutor(
    private val service: AccessibilityService,
    private val injectHandler: Handler,
    private val onHumanInterrupt: (reason: String) -> Unit,
    private val onGestureCancelledOrRejected: (reason: String) -> Unit = {},
) {
    /** 不可变在途连续笔画快照：严格仅在 `injectHandler` 单线程内读写，杜绝跨线程撕裂。 */
    private data class OpenStroke(
        val stroke: GestureDescription.StrokeDescription,
        val x: Float,
        val y: Float,
    )

    /** 串行化 `execute()` 提交与 `cancelAll()` 的令牌/入队原子切换，绝不在 `dispatchGesture()` 期间持有。 */
    private val stateLock = Any()
    private val activeToken = AtomicLong(0L)
    private val busy = AtomicBoolean(false)

    @Volatile
    private var lastSequenceEndMonoMs = 0L

    @Volatile
    private var syntheticTouchUntilMonoMs = 0L

    /** 仅在 injectHandler 线程访问，禁止跨线程直接修改。 */
    private var openStroke: OpenStroke? = null

    /** 当前是否处于本执行器合成触控时间窗口内，用于抑制 `FLAG_WATCH_OUTSIDE_TOUCH` 自触发误报。 */
    fun isWithinSyntheticTouchWindow(nowMonoMs: Long = SystemClock.elapsedRealtime()): Boolean =
        busy.get() || nowMonoMs <= syntheticTouchUntilMonoMs

    /** 是否正在执行多步手势。 */
    fun isBusy(): Boolean = busy.get()

    /**
     * 立即取消全部排队与在途多步手势。
     * 仅清除带 `ACTION_MSG_TOKEN` 的普通动作消息，随后投递不带该标签的抬指 Runnable，
     * 保证 API 26+ 未抬起的连续笔画必定补发 1ms 终结抬起。
     */
    fun cancelAll(reason: String = "cancelled") {
        val wasBusy: Boolean
        synchronized(stateLock) {
            activeToken.incrementAndGet()
            injectHandler.removeCallbacksAndMessages(ACTION_MSG_TOKEN)
            wasBusy = busy.getAndSet(false)
            syntheticTouchUntilMonoMs = 0L
        }
        if (wasBusy) {
            RuntimeBus.update { it.copy(lastGestureStatus = "已取消($reason)") }
            onGestureCancelledOrRejected(reason)
        }
        // 严格回到 injectHandler 单线程检查并释放 openStroke，避免跨线程读写竞态且绝不被 removeCallbacks 抹掉
        injectHandler.post {
            releaseDanglingStrokeOnInjectThread(reason)
        }
    }

    /**
     * 执行一组原子手势步骤。
     *
     * @param dryRun 安全硬锁：为 `true` 时只跑坐标校验、挖孔夹紧与日志统计，结构性禁止调用 `dispatchGesture`。
     * @return 是否被受理执行（处于冷却期、已有手势在途或坐标非法时返回 `false`）。
     */
    fun execute(
        steps: List<GestureStep>,
        meta: DisplayViewportMeta,
        dryRun: Boolean,
        logDryRun: Boolean = true,
    ): Boolean {
        if (steps.isEmpty()) return false
        if (!meta.isValid) {
            RuntimeBus.update { it.copy(lastGestureStatus = "跳过：视口尺寸未就绪") }
            return false
        }

        val now = SystemClock.elapsedRealtime()
        if (now - lastSequenceEndMonoMs < MIN_COOLDOWN_MS) {
            return false
        }

        // 先对整组步骤做严格有限值与安全区校验：任何一步非法即整组拒绝，杜绝“做到一半失败”
        val validated = validateSteps(steps, meta)
        if (validated == null) {
            val msg = "已拒绝：坐标越界或含 NaN/Inf"
            Log.w(TAG, "GestureExecutor $msg")
            RuntimeBus.update { it.copy(lastGestureStatus = msg) }
            RuntimeBus.log("手势安全护栏：$msg")
            return false
        }

        // 双重预演硬锁：绝不触碰 dispatchGesture / performGlobalAction
        if (dryRun) {
            lastSequenceEndMonoMs = now
            val summary = "预演校验(${validated.size}步): ${formatSummary(validated)}"
            RuntimeBus.update { it.copy(lastGestureStatus = summary) }
            if (logDryRun) {
                Log.i(TAG, "[DRY_RUN] $summary")
                RuntimeBus.log("[预演] $summary")
            }
            return true
        }

        val token: Long
        synchronized(stateLock) {
            if (!busy.compareAndSet(false, true)) {
                return false
            }
            token = activeToken.incrementAndGet()
            postAction(0L) {
                runStep(token, validated, 0)
            }
        }
        val startStatus = "执行中(${validated.size}步): ${formatSummary(validated)}"
        RuntimeBus.update { it.copy(lastGestureStatus = startStatus) }
        return true
    }

    private fun runStep(token: Long, steps: List<ValidatedStep>, index: Int) {
        if (activeToken.get() != token) {
            releaseDanglingStrokeOnInjectThread("token_invalidated")
            return
        }
        if (index >= steps.size) {
            openStroke = null
            if (activeToken.get() == token) {
                val finishedAt = SystemClock.elapsedRealtime()
                lastSequenceEndMonoMs = finishedAt
                syntheticTouchUntilMonoMs = finishedAt + SYNTHETIC_TOUCH_TAIL_MS
                busy.set(false)
                RuntimeBus.update {
                    it.copy(
                        tapsDispatched = it.tapsDispatched + 1,
                        lastGestureStatus = "已执行(${steps.size}步): ${formatSummary(steps)}",
                    )
                }
            }
            return
        }

        when (val step = steps[index]) {
            is ValidatedStep.Pause -> {
                // 停顿前确保没有悬空未抬起笔画
                releaseDanglingStrokeOnInjectThread("pause_boundary")
                postAction(step.ms) {
                    runStep(token, steps, index + 1)
                }
            }

            is ValidatedStep.Tap -> {
                releaseDanglingStrokeOnInjectThread("before_tap")
                val path = Path().apply { moveTo(step.x, step.y) }
                val stroke = GestureDescription.StrokeDescription(path, 0L, step.holdMs)
                dispatchStroke(token, steps, index, stroke, step.x, step.y, step.holdMs, willContinue = false)
            }

            is ValidatedStep.Drag -> {
                val nextStep = steps.getOrNull(index + 1) as? ValidatedStep.Drag
                val canChainNext = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
                    nextStep != null &&
                    hypot(nextStep.x1 - step.x2, nextStep.y1 - step.y2) <= CHAIN_CONTINUITY_PX

                val path = Path().apply {
                    moveTo(step.x1, step.y1)
                    lineTo(step.x2, step.y2)
                }

                val prevOpen = openStroke
                val stroke = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    if (prevOpen != null) {
                        prevOpen.stroke.continueStroke(path, 0L, step.durationMs, canChainNext)
                    } else {
                        GestureDescription.StrokeDescription(path, 0L, step.durationMs, canChainNext)
                    }
                } else {
                    GestureDescription.StrokeDescription(path, 0L, step.durationMs)
                }
                dispatchStroke(
                    token = token,
                    steps = steps,
                    index = index,
                    stroke = stroke,
                    endX = step.x2,
                    endY = step.y2,
                    durationMs = step.durationMs,
                    willContinue = canChainNext,
                )
            }
        }
    }

    private fun dispatchStroke(
        token: Long,
        steps: List<ValidatedStep>,
        index: Int,
        stroke: GestureDescription.StrokeDescription,
        endX: Float,
        endY: Float,
        durationMs: Long,
        willContinue: Boolean,
    ) {
        if (activeToken.get() != token) {
            releaseDanglingStrokeOnInjectThread("pre_dispatch_cancel")
            return
        }
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        syntheticTouchUntilMonoMs = SystemClock.elapsedRealtime() + durationMs + SYNTHETIC_TOUCH_GUARD_MS

        val callback = object : AccessibilityService.GestureResultCallback() {
            override fun onCompleted(gestureDescription: GestureDescription?) {
                // 本回调运行在 injectHandler 上：若期间已被取消且本笔为连续笔画，立即单独补发 1ms 抬指
                if (activeToken.get() != token) {
                    if (willContinue) {
                        liftStrokeOnInjectThread(OpenStroke(stroke, endX, endY), "completed_after_cancel")
                    }
                    return
                }
                openStroke = if (willContinue) OpenStroke(stroke, endX, endY) else null
                runStep(token, steps, index + 1)
            }

            override fun onCancelled(gestureDescription: GestureDescription?) {
                if (openStroke?.stroke === stroke) {
                    openStroke = null
                }
                // 严格按 token 门控清理：过期回调绝不可清空新一批次手势的 busy 与合成窗口
                if (!activeToken.compareAndSet(token, token + 1L)) {
                    Log.d(TAG, "ignoring stale GestureResultCallback.onCancelled for token=$token")
                    return
                }
                injectHandler.removeCallbacksAndMessages(ACTION_MSG_TOKEN)
                lastSequenceEndMonoMs = SystemClock.elapsedRealtime()
                syntheticTouchUntilMonoMs = 0L
                busy.set(false)
                Log.w(TAG, "GestureExecutor stroke cancelled by system/human at step $index")
                RuntimeBus.update { it.copy(lastGestureStatus = "手势被系统/人工触控打断") }
                onGestureCancelledOrRejected("gesture_cancelled_by_touch")
                onHumanInterrupt("gesture_cancelled_by_touch")
            }
        }

        val accepted = runCatching {
            service.dispatchGesture(gesture, callback, injectHandler)
        }.getOrElse { e ->
            Log.e(TAG, "dispatchGesture threw: ${e.message}")
            false
        }

        if (!accepted) {
            releaseDanglingStrokeOnInjectThread("dispatch_rejected")
            if (activeToken.compareAndSet(token, token + 1L)) {
                lastSequenceEndMonoMs = SystemClock.elapsedRealtime()
                syntheticTouchUntilMonoMs = 0L
                busy.set(false)
                RuntimeBus.update {
                    it.copy(
                        lastGestureStatus = "手势注入被系统拒绝",
                        message = "手势注入被拒绝（无障碍通道异常）",
                    )
                }
                onGestureCancelledOrRejected("dispatch_rejected")
            }
            Log.w(TAG, "GestureExecutor dispatchGesture rejected at step $index")
        }
    }

    private fun releaseDanglingStrokeOnInjectThread(reason: String) {
        val dangling = openStroke ?: return
        openStroke = null
        liftStrokeOnInjectThread(dangling, reason)
    }

    private fun liftStrokeOnInjectThread(dangling: OpenStroke, reason: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            runCatching {
                val liftPath = Path().apply { moveTo(dangling.x, dangling.y) }
                val lift = dangling.stroke.continueStroke(liftPath, 0L, 1L, false)
                val gesture = GestureDescription.Builder().addStroke(lift).build()
                val ok = service.dispatchGesture(gesture, null, null)
                Log.w(TAG, "stuck-finger guard: 1ms lift ($reason) at (${dangling.x},${dangling.y}) ok=$ok")
            }.onFailure {
                Log.w(TAG, "stuck-finger guard failed ($reason): ${it.message}")
            }
        }
    }

    private fun postAction(delayMs: Long, action: () -> Unit) {
        val uptimeMs = SystemClock.uptimeMillis() + delayMs.coerceAtLeast(0L)
        injectHandler.postAtTime(Runnable { action() }, ACTION_MSG_TOKEN, uptimeMs)
    }

    private fun validateSteps(steps: List<GestureStep>, meta: DisplayViewportMeta): List<ValidatedStep>? {
        val out = ArrayList<ValidatedStep>(steps.size)
        for (step in steps) {
            when (step) {
                is GestureStep.Tap -> {
                    val x = meta.normToSafeX(step.x) ?: return null
                    val y = meta.normToSafeY(step.y) ?: return null
                    val hold = step.holdMs.toLong().coerceIn(MIN_TAP_MS, MAX_TAP_MS)
                    out.add(ValidatedStep.Tap(x, y, hold))
                }

                is GestureStep.Drag -> {
                    val x1 = meta.normToSafeX(step.x1) ?: return null
                    val y1 = meta.normToSafeY(step.y1) ?: return null
                    val x2 = meta.normToSafeX(step.x2) ?: return null
                    val y2 = meta.normToSafeY(step.y2) ?: return null
                    val dur = step.durationMs.toLong().coerceIn(MIN_DRAG_MS, MAX_DRAG_MS)
                    out.add(ValidatedStep.Drag(x1, y1, x2, y2, dur))
                }

                is GestureStep.Pause -> {
                    val ms = step.ms.toLong().coerceIn(MIN_PAUSE_MS, MAX_PAUSE_MS)
                    out.add(ValidatedStep.Pause(ms))
                }
            }
        }
        return out
    }

    private fun formatSummary(steps: List<ValidatedStep>): String =
        steps.joinToString(" → ") { s ->
            when (s) {
                is ValidatedStep.Tap -> "点(${s.x.toInt()},${s.y.toInt()})"
                is ValidatedStep.Drag -> "拖(${s.x1.toInt()},${s.y1.toInt()}→${s.x2.toInt()},${s.y2.toInt()})"
                is ValidatedStep.Pause -> "停${s.ms}ms"
            }
        }

    private sealed class ValidatedStep {
        data class Tap(val x: Float, val y: Float, val holdMs: Long) : ValidatedStep()
        data class Drag(val x1: Float, val y1: Float, val x2: Float, val y2: Float, val durationMs: Long) : ValidatedStep()
        data class Pause(val ms: Long) : ValidatedStep()
    }

    companion object {
        private const val TAG = "Mower"
        /**
         * 端侧最小序列间隔保护底线（150ms）：
         * 战术级冷却（>= 手势时长 + 200ms）统一由 Rust `IntentToGesturePlanner` 掌控，
         * 避免端侧额外 500ms 静默丢弃手势造成 Rust↔Kotlin 站位与费用状态失步。
         */
        const val MIN_COOLDOWN_MS = 150L

        /** 普通动作消息共享令牌：取消时仅移除普通手势，绝不误删 1ms 防卡死抬指 Runnable。 */
        val ACTION_MSG_TOKEN = Any()

        private const val MIN_TAP_MS = 40L
        private const val MAX_TAP_MS = 800L
        private const val MIN_DRAG_MS = 60L
        private const val MAX_DRAG_MS = 2_000L
        private const val MIN_PAUSE_MS = 10L
        private const val MAX_PAUSE_MS = 2_000L

        /** 合成手势窗口余量：覆盖系统分发到 WindowManager 触发 OUTSIDE_TOUCH 的延迟。 */
        private const val SYNTHETIC_TOUCH_GUARD_MS = 180L
        private const val SYNTHETIC_TOUCH_TAIL_MS = 120L

        /** 连续拖拽笔画判定阈值（像素）：下一笔起点与上一笔终点重合时采用 API 26+ continueStroke。 */
        private const val CHAIN_CONTINUITY_PX = 18f
    }
}

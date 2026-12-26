package dev.j4ger.mower.accessibility

import android.accessibilityservice.AccessibilityService
import android.animation.ValueAnimator
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.FrameLayout
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.capture.CaptureService
import kotlin.random.Random

/**
 * 无障碍服务双职责（plan §3.6 / §4.1）：
 * 1. 输入注入：单通道 dispatchGesture，动作前随机延迟模拟人类节奏；
 * 2. 状态边框：TYPE_ACCESSIBILITY_OVERLAY 屏幕最外缘细带（触摸穿透）+ 底边中央把手。
 * 把手是边框唯一交互元素：点它 = 展开面板并进入 INTERACTIVE（帧流关断）。
 */
class MowerAccessibilityService : AccessibilityService() {

    private val injectThread = HandlerThread("mower-inject").apply { start() }
    private val injectHandler = Handler(injectThread.looper)

    private var borderView: View? = null
    private var handleView: FrameLayout? = null
    private var handlePillView: View? = null
    private var breathAnimator: ValueAnimator? = null

    private val dp get() = resources.displayMetrics.density

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        addOverlay()
        setBorder(RuntimeBus.state.value.border)
        RuntimeBus.update { it.copy(accessibilityReady = true, message = "无障碍通道就绪") }
        Log.i(TAG, "accessibility service connected")
    }

    /** 跟踪前台包名（游戏拉起后等待前台可见；plan §3.1）。 */
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            currentPackage = pkg
        }
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        removeOverlay()
        instance = null
        RuntimeBus.update { it.copy(accessibilityReady = false) }
        injectThread.quitSafely()
        super.onDestroy()
    }

    // ---------- 输入注入 ----------

    /** 点击（屏幕坐标）。动作前 80–300ms 随机延迟。 */
    fun tap(x: Int, y: Int) {
        val delay = Random.nextLong(80L, 300L)
        injectHandler.postDelayed({ dispatchTap(x, y) }, delay)
    }

    /** 调试通道用：立即注入，无随机延迟。 */
    fun tapNow(x: Int, y: Int) {
        injectHandler.post { dispatchTap(x, y) }
    }

    /** INTERACTIVE 态（plan §4.2）：取消所有已排队未执行的手势。 */
    fun cancelPendingGestures() {
        injectHandler.removeCallbacksAndMessages(null)
    }

    /** 系统返回键（脱轨恢复/弹窗关闭，plan §7.4 通用守则）。 */
    /** 诊断用：在注入线程上探一次返回键，报告真实可用性。 */
    fun probeBack(): Boolean {
        var result = false
        val latch = java.util.concurrent.CountDownLatch(1)
        injectHandler.post {
            result = runCatching { performGlobalAction(GLOBAL_ACTION_BACK) }.getOrDefault(false)
            latch.countDown()
        }
        latch.await(2, java.util.concurrent.TimeUnit.SECONDS)
        return result
    }

    fun globalBack() {
        injectHandler.post {
            val ok = performGlobalAction(GLOBAL_ACTION_BACK)
            Log.i(TAG, "global back dispatched=$ok")
        }
    }

    /** 滑动（屏幕坐标）。动作前 80–300ms 随机延迟。 */
    fun swipe(x0: Int, y0: Int, x1: Int, y1: Int, durationMs: UInt) {
        val delay = Random.nextLong(80L, 300L)
        injectHandler.postDelayed({
            val path = android.graphics.Path().apply { moveTo(x0.toFloat(), y0.toFloat()); lineTo(x1.toFloat(), y1.toFloat()) }
            val gesture = android.accessibilityservice.GestureDescription.Builder()
                .addStroke(
                    android.accessibilityservice.GestureDescription.StrokeDescription(
                        path, 0, durationMs.toLong().coerceAtLeast(60L),
                    )
                )
                .build()
            val ok = dispatchGesture(gesture, null, null)
            Log.i(TAG, "swipe($x0,$y0→$x1,$y1) dispatched=$ok")
        }, delay)
    }

    private fun dispatchTap(x: Int, y: Int) {
        val path = android.graphics.Path().apply { moveTo(x.toFloat(), y.toFloat()) }
        val gesture = android.accessibilityservice.GestureDescription.Builder()
            .addStroke(
                android.accessibilityservice.GestureDescription.StrokeDescription(
                    path, 0, TAP_DURATION_MS,
                )
            )
            .build()
        val dispatched = dispatchGesture(gesture, null, null)
        Log.i(TAG, "tap($x,$y) dispatched=$dispatched")
        if (!dispatched) {
            RuntimeBus.update { it.copy(message = "手势注入被拒绝（无障碍通道异常）") }
        }
    }

    // ---------- 状态边框 ----------

    private fun addOverlay() {
        val wm = getSystemService(WindowManager::class.java) ?: return

        // 边框本体：触摸穿透，不与系统边缘手势冲突
        borderView = View(this).apply { visibility = View.GONE }
        val borderParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        )
        runCatching { wm.addView(borderView, borderParams) }
            .onFailure { Log.e(TAG, "border overlay failed: ${it.message}") }

        // 把手：底边中央精致磨砂胶囊把手，边框唯一可交互元素
        val pill = View(this).apply {
            background = GradientDrawable().apply {
                setColor(BORDER_GREEN)
                cornerRadius = 99f * dp
            }
        }
        handlePillView = pill
        handleView = FrameLayout(this).apply {
            background = GradientDrawable().apply {
                setColor(Color.argb(212, 20, 26, 22))
                cornerRadii = floatArrayOf(
                    13f * dp, 13f * dp, 13f * dp, 13f * dp,
                    0f, 0f, 0f, 0f,
                )
                setStroke((1f * dp).toInt().coerceAtLeast(1), Color.argb(72, 255, 255, 255))
            }
            addView(
                pill,
                FrameLayout.LayoutParams(
                    (24 * dp).toInt(),
                    (3.5f * dp).toInt().coerceAtLeast(2),
                    Gravity.CENTER,
                ),
            )
            visibility = View.GONE
            setOnClickListener { onHandleTapped() }
            contentDescription = "除草机把手：展开面板或继续工作"
        }
        val handleParams = WindowManager.LayoutParams(
            (56 * dp).toInt(),
            (22 * dp).toInt(),
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                or WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        }
        runCatching { wm.addView(handleView, handleParams) }
            .onFailure { Log.e(TAG, "handle overlay failed: ${it.message}") }
    }

    private fun removeOverlay() {
        breathAnimator?.cancel()
        breathAnimator = null
        val wm = getSystemService(WindowManager::class.java) ?: return
        borderView?.let { runCatching { wm.removeView(it) } }
        handleView?.let { runCatching { wm.removeView(it) } }
        borderView = null
        handleView = null
        handlePillView = null
    }

    fun setBorder(mode: BorderMode) {
        // overlay View 可能因服务重连而失效（token 无效）——失效则重建，
        // 否则 setBackground 会抛 IllegalStateException 并杀死进程（真机踩坑）。
        val border = borderView
        if (border == null || !border.isAttachedToWindow) {
            if (borderView != null) {
                Log.w(TAG, "border view detached → rebuild overlay")
                removeOverlay()
            }
            addOverlay()
        }
        val view = borderView ?: return
        breathAnimator?.cancel()
        breathAnimator = null
        when (mode) {
            BorderMode.IDLE -> {
                view.visibility = View.GONE
                handleView?.visibility = View.GONE
            }
            BorderMode.MOWING -> {
                showBorder(view, BORDER_GREEN)
                startBreathing()
            }
            BorderMode.DETOUR -> showBorder(view, BORDER_AMBER)
            BorderMode.FAIL_SAFE -> {
                showBorder(view, BORDER_RED)
                view.alpha = 1f // 红色常亮
            }
        }
    }

    private fun showBorder(border: View, color: Int) {
        runCatching {
            border.background = GradientDrawable().apply {
                setStroke((3.5f * dp).toInt().coerceAtLeast(2), color)
                cornerRadius = 18f * dp
                setColor(Color.TRANSPARENT)
            }
            border.visibility = View.VISIBLE
            handlePillView?.background = GradientDrawable().apply {
                setColor(color)
                cornerRadius = 99f * dp
            }
        }.onFailure { Log.e(TAG, "showBorder failed: ${it.message}") }
        handleView?.visibility = View.VISIBLE
    }

    private fun startBreathing() {
        breathAnimator = ValueAnimator.ofFloat(0.28f, 0.88f).apply {
            duration = 1800L
            interpolator = AccelerateDecelerateInterpolator()
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            addUpdateListener { borderView?.alpha = it.animatedValue as Float }
            start()
        }
    }

    private fun onHandleTapped() {
        val state = RuntimeBus.state.value
        if (state.capturing && !state.interactive) {
            Log.i(TAG, "handle tapped → INTERACTIVE (pause)")
            CaptureService.enterInteractive()
            runCatching {
                startActivity(
                    Intent(this, MainActivity::class.java)
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                )
            }.onFailure { Log.w(TAG, "open panel failed: ${it.message}") }
        } else if (state.interactive) {
            Log.i(TAG, "handle tapped → resume")
            CaptureService.resumeFromInteractive()
        }
    }

    companion object {
        private const val TAG = "Mower"
        private const val TAP_DURATION_MS = 60L
        private val BORDER_GREEN = Color.argb(255, 52, 211, 139)
        private val BORDER_AMBER = Color.argb(255, 245, 176, 65)
        private val BORDER_RED = Color.argb(255, 248, 113, 113)

        @Volatile
        var instance: MowerAccessibilityService? = null
            private set

        /** 最近一次窗口状态变化的前台包名（供 GameLauncher 等待游戏就绪）。 */
        @Volatile
        var currentPackage: String? = null
            private set
    }
}

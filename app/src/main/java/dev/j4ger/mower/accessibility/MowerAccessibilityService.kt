package dev.j4ger.mower.accessibility

import android.accessibilityservice.AccessibilityService
import android.animation.ValueAnimator
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.widget.LinearLayout
import android.widget.TextView
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.capture.CaptureService
import kotlin.random.Random
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * 无障碍服务双职责（plan §3.6 / §4.1）：
 * 1. 输入注入：单通道 dispatchGesture，动作前随机延迟模拟人类节奏；
 * 2. 悬浮层：**状态边框（触摸穿透）+ 悬浮球**，两个窗口各司其职（窗口级
 *    NOT_TOUCHABLE 会让整窗不收触摸，所以描边与可点的球必须分开）。
 *    边框是"面板外唯一的告警通道"（红=停机）；球是"面板外的唯一入口"：
 *    单击出操作条、长按暂停/继续、拖动移位。
 *
 * 注入与悬浮层都不依赖面板存活——面板只是可选的观察窗与参数入口。
 */
class MowerAccessibilityService : AccessibilityService() {

    private val injectThread = HandlerThread("mower-inject").apply { start() }

    /// 悬浮球的 UI 订阅（主线程）。服务销毁时取消。
    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val injectHandler = Handler(injectThread.looper)

    /** 主线程 Handler：overlay View 操作统一回到主线程执行。 */
    private val mainHandler = Handler(Looper.getMainLooper())

    private var borderView: View? = null
    /// 控件窗口（球 + 迷你条）与其布局参数：拖动直接改 x/y，故要留着引用。
    private var controlsView: View? = null
    private var controlsParams: WindowManager.LayoutParams? = null
    private var ballView: TextView? = null
    private var miniBar: LinearLayout? = null
    private var pauseButton: TextView? = null
    private var miniBarHide: Runnable? = null
    private val touchSlop by lazy { android.view.ViewConfiguration.get(this).scaledTouchSlop }
    private var breathAnimator: ValueAnimator? = null

    private val dp get() = resources.displayMetrics.density

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        addOverlay()
        setBorder(RuntimeBus.state.value.border)
        // 球的颜色/文字随运行状态走（阶段、暂停、停机），订阅一次即可
        uiScope.launch {
            RuntimeBus.state.collect { refreshBall(it) }
        }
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

    /**
     * 旋转后**重挂一次**覆盖层。
     *
     * 真机反馈"边框盖不满全屏"：挖孔/内缩是按**当前方向**算的，旋转后不重挂就会沿用旧方向的
     * 内缩量（横屏时上下被切、竖屏时左右被切）。重挂成本很低，换来的是永远贴满。
     */
    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        mainHandler.post {
            removeOverlay()
            addOverlay()
            setBorder(RuntimeBus.state.value.border)
        }
    }

    /**
     * 主动探测当前活动窗口包名。
     *
     * [currentPackage] 依赖 TYPE_WINDOW_STATE_CHANGED 事件，服务重连或事件丢失时
     * 会一直停在旧值（真机实测：游戏已在前台，轮询却全程 a11y=false，白等到超时）。
     * 轮询场景改用 windows 主动查询，不依赖事件到达。
     */
    fun probeForegroundPackage(): String? = try {
        windows.firstOrNull { it.isActive }?.root?.packageName?.toString()
    } catch (e: Exception) {
        Log.w(TAG, "probeForegroundPackage failed: ${e.message}")
        null
    }

    override fun onDestroy() {
        uiScope.cancel()
        removeOverlay()
        // MIUI 重绑服务时会先连新实例再销毁旧实例，此时旧实例的 onDestroy
        // 若无条件清状态，会把新实例刚置上的 readiness 抹掉（真机表现：
        // ping 探测 instance=true，面板却报「无障碍服务未开启」）。
        if (instance === this) {
            instance = null
            RuntimeBus.update { it.copy(accessibilityReady = false) }
        }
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

    // ---------- 悬浮层：状态边框 + 悬浮球 ----------
    //
    // **两个窗口，职责分离**（不是可选拆分）：窗口级 FLAG_NOT_TOUCHABLE 会让整窗都不收
    // 触摸，所以"全屏描边"和"可点的球"必须分开：
    //   * 边框窗口：MATCH_PARENT + NOT_TOUCHABLE —— 只画描边，触摸穿透；
    //   * 控件窗口：WRAP_CONTENT + 可触摸 —— 悬浮球与迷你操作条，位置用 x/y 拖拽。
    //
    // 边框"盖不满全屏"的根因（真机反馈）：**无障碍覆盖层默认会被系统栏与挖孔内缩**。
    // FLAG_LAYOUT_IN_SCREEN 只覆盖状态栏/导航栏，**挖孔与圆角要另外声明**
    // （layoutInDisplayCutoutMode），部分机型还要 FLAG_LAYOUT_NO_LIMITS 才贴到物理边缘。
    // 三样齐全、再叠加旋转时按新方向重挂一次，才真正贴满。

    private fun overlayFlags(base: Int): Int {
        // 注意：表达式体（`= ...`）换行在这里会被解析成"没有函数体"，编译期报一堆
        // "Expecting member declaration"——用块体，别图省事把 or 链拆到下一行。
        return base or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
    }

    private fun applyCutout(params: WindowManager.LayoutParams) {
        if (android.os.Build.VERSION.SDK_INT >= 28) {
            params.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        }
    }

    /**
     * 屏幕逻辑尺寸（**当前方向**，随旋转变化），球的拖动与吸附要用。
     *
     * 注意别用 max/min 去"归一"成横屏尺寸：面板是竖屏、游戏是横屏，取错方向的尺寸
     * 会把球算到屏幕外（第一版就是这么写的，竖屏下默认位置直接跑到 2598px 外）。
     */
    private fun screenSize(): Pair<Int, Int> {
        val wm = getSystemService(WindowManager::class.java)
        return if (android.os.Build.VERSION.SDK_INT >= 30) {
            val b = wm?.currentWindowMetrics?.bounds
            (b?.width() ?: 1080) to (b?.height() ?: 1920)
        } else {
            val m = android.util.DisplayMetrics()
            @Suppress("DEPRECATION")
            wm?.defaultDisplay?.getRealMetrics(m)
            m.widthPixels to m.heightPixels
        }
    }

    private fun addOverlay() {
        val wm = getSystemService(WindowManager::class.java) ?: return

        // 1) 边框：全屏、触摸穿透
        borderView = View(this).apply { visibility = View.GONE }
        val borderParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            overlayFlags(WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE),
            PixelFormat.TRANSLUCENT,
        ).also { applyCutout(it) }
        runCatching { wm.addView(borderView, borderParams) }
            .onFailure { Log.e(TAG, "border overlay failed: ${it.message}") }

        // 2) 控件窗口：球 + 迷你条（初始收起）
        val root = buildControls()
        controlsView = root
        val (sw, sh) = screenSize()
        val (bx, by) = savedBallPosition(sw, sh)
        controlsParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            overlayFlags(WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL),
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = bx
            y = by
        }.also { applyCutout(it) }
        runCatching { wm.addView(root, controlsParams) }
            .onFailure { Log.e(TAG, "controls overlay failed: ${it.message}") }
        refreshBall(RuntimeBus.state.value)
    }

    private fun removeOverlay() {
        breathAnimator?.cancel()
        breathAnimator = null
        miniBarHide?.let { mainHandler.removeCallbacks(it) }
        miniBarHide = null
        val wm = getSystemService(WindowManager::class.java) ?: return
        borderView?.let { runCatching { wm.removeView(it) } }
        controlsView?.let { runCatching { wm.removeView(it) } }
        borderView = null
        controlsView = null
        ballView = null
        miniBar = null
    }

    /** 悬浮球 + 迷你操作条。球常驻（待机也在，否则游戏里无处可点），条默认收起。 */
    private fun buildControls(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        pauseButton = miniButton("暂停") { togglePause() }
        bar.addView(pauseButton)
        bar.addView(miniButton("面板") { openPanel() })
        bar.addView(miniButton("停止", destructive = true) { stopBot() })
        miniBar = bar
        root.addView(
            bar,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { rightMargin = (8 * dp).toInt() },
        )

        val ball = TextView(this).apply {
            val size = (BALL_DP * dp).toInt()
            layoutParams = LinearLayout.LayoutParams(size, size)
            gravity = Gravity.CENTER
            textSize = 13f
            setTextColor(Color.WHITE)
            background = circleDrawable(BORDER_IDLE)
            text = "待"
            isClickable = true
            contentDescription = "除草机悬浮球：点开操作条，拖动可移动，长按暂停或继续"
            setOnClickListener { toggleMiniBar() }
            setOnLongClickListener { togglePause(); true }
            setOnTouchListener(dragListener())
        }
        ballView = ball
        root.addView(ball)
        return root
    }

    private fun miniButton(label: String, destructive: Boolean = false, onClick: () -> Unit): TextView =
        TextView(this).apply {
            val h = (BALL_DP * dp).toInt()
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                h,
            ).apply { bottomMargin = (4 * dp).toInt() }
            minWidth = (56 * dp).toInt()
            gravity = Gravity.CENTER
            textSize = 12f
            text = label
            setTextColor(if (destructive) Color.argb(255, 255, 190, 190) else Color.WHITE)
            background = pillDrawable(destructive)
            setPadding((12 * dp).toInt(), 0, (12 * dp).toInt(), 0)
            isClickable = true
            setOnClickListener { onClick() }
        }

    private fun circleDrawable(color: Int) = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        setColor(Color.argb(210, 20, 23, 26))
        setStroke((2.5f * dp).toInt(), color)
    }

    private fun pillDrawable(destructive: Boolean) = GradientDrawable().apply {
        cornerRadius = 18f * dp
        setColor(Color.argb(220, 20, 23, 26))
        setStroke(
            (1.2f * dp).toInt(),
            if (destructive) BORDER_RED else Color.argb(160, 200, 210, 200),
        )
    }

    /** 拖动：超过 touchSlop 才算移动（否则交给点击）。松手吸附到最近的左右边缘并记忆。 */
    private fun dragListener() = object : View.OnTouchListener {
        private var downRawX = 0f
        private var downRawY = 0f
        private var startX = 0
        private var startY = 0
        private var moved = false

        override fun onTouch(v: View, e: MotionEvent): Boolean {
            val p = controlsParams ?: return false
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downRawX = e.rawX
                    downRawY = e.rawY
                    startX = p.x
                    startY = p.y
                    moved = false
                    return true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = e.rawX - downRawX
                    val dy = e.rawY - downRawY
                    if (!moved && (kotlin.math.abs(dx) > touchSlop || kotlin.math.abs(dy) > touchSlop)) {
                        moved = true
                        hideMiniBar()
                    }
                    if (moved) {
                        val (sw, sh) = screenSize()
                        p.x = (startX + dx).toInt().coerceIn(0, (sw - v.width).coerceAtLeast(0))
                        p.y = (startY + dy).toInt().coerceIn(0, (sh - v.height).coerceAtLeast(0))
                        runCatching { getSystemService(WindowManager::class.java)?.updateViewLayout(controlsView, p) }
                    }
                    return true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (moved) {
                        snapBallToEdge()
                        return true
                    }
                }
            }
            return false
        }
    }

    private fun snapBallToEdge() {
        val p = controlsParams ?: return
        val wm = getSystemService(WindowManager::class.java) ?: return
        val (sw, sh) = screenSize()
        val w = controlsView?.width ?: 0
        p.x = if (p.x + w / 2 < sw / 2) 0 else (sw - w).coerceAtLeast(0)
        p.y = p.y.coerceIn(0, (sh - (controlsView?.height ?: 0)).coerceAtLeast(0))
        runCatching { wm.updateViewLayout(controlsView, p) }
        prefs().edit().putInt(KEY_BALL_X, p.x).putInt(KEY_BALL_Y, p.y).apply()
    }

    /** 球位置记忆：默认贴右侧中部（竖屏/横屏都取当前屏幕尺寸算）。 */
    private fun savedBallPosition(sw: Int, sh: Int): Pair<Int, Int> {
        val p = prefs()
        val size = (BALL_DP * dp).toInt()
        val savedX = p.getInt(KEY_BALL_X, -1)
        val savedY = p.getInt(KEY_BALL_Y, -1)
        // 记忆位置也要夹到当前屏幕内：旋转后旧坐标可能已经在屏幕外
        if (savedX >= 0 && savedY >= 0) {
            return savedX.coerceIn(0, (sw - size).coerceAtLeast(0)) to
                savedY.coerceIn(0, (sh - size).coerceAtLeast(0))
        }
        // 默认贴右侧、纵向三分之一处：不挡游戏主要操作区，也离系统边缘手势远
        return (sw - size - (12 * dp).toInt()).coerceAtLeast(0) to (sh / 3)
    }

    private fun prefs() = getSharedPreferences(PREFS, MODE_PRIVATE)

    private fun toggleMiniBar() {
        val bar = miniBar ?: return
        if (bar.visibility == View.VISIBLE) {
            hideMiniBar()
        } else {
            bar.alpha = 0f
            bar.visibility = View.VISIBLE
            bar.animate().alpha(1f).setDuration(120L).start()
            // 自动收起：悬浮条不该长期占屏
            val hide = Runnable { hideMiniBar() }
            miniBarHide = hide
            mainHandler.postDelayed(hide, 6000L)
        }
    }

    private fun hideMiniBar() {
        miniBarHide?.let { mainHandler.removeCallbacks(it) }
        miniBarHide = null
        miniBar?.visibility = View.GONE
    }

    /** 暂停/继续：不经面板就能停手（今天必须先开面板，展开本身又会暂停）。 */
    private fun togglePause() {
        val s = RuntimeBus.state.value
        if (s.interactive) {
            Log.i(TAG, "ball long-press → resume")
            CaptureService.resumeFromInteractive()
        } else if (s.capturing) {
            Log.i(TAG, "ball long-press → pause")
            CaptureService.enterInteractive()
        } else {
            RuntimeBus.log("尚未开始捕获，悬浮球暂停无效")
        }
        hideMiniBar()
    }

    private fun openPanel() {
        hideMiniBar()
        val state = RuntimeBus.state.value
        if (state.capturing && !state.interactive) CaptureService.enterInteractive()
        runCatching {
            startActivity(
                Intent(this, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            )
        }.onFailure { Log.w(TAG, "open panel failed: ${it.message}") }
    }

    private fun stopBot() {
        hideMiniBar()
        RuntimeBus.log("悬浮球：停止捕获")
        CaptureService.stop(this)
    }

    /** 球的颜色与文字随状态走：颜色沿用四态语义，文字给出"现在在做什么"的一个字。 */
    private fun refreshBall(state: RuntimeState) {
        val ball = ballView ?: return
        val (color, glyph) = when {
            state.border == BorderMode.FAIL_SAFE -> BORDER_RED to "停"
            state.interactive -> BORDER_AMBER to "缓"
            !state.capturing -> BORDER_IDLE to "待"
            state.farmPhase == "wait" -> BORDER_GREEN to "战"
            state.farmPhase == "dismiss" -> BORDER_GREEN to "结"
            state.farmPhase == "done" -> BORDER_GREEN to "完"
            else -> BORDER_GREEN to "导"
        }
        ball.background = circleDrawable(color)
        ball.text = glyph
        pauseButton?.text = if (state.interactive) "继续" else "暂停"
    }

    private fun showBorder(border: View, color: Int) {
        runCatching {
            border.background = GradientDrawable().apply {
                // 描边**只画一次**：无障碍覆盖层默认会被系统栏/挖孔内缩，
                // 描边贴着窗口边缘，于是"窗口没贴满"就表现为"框比屏幕小一圈"。
                // 参数侧已修（LAYOUT_IN_SCREEN + NO_LIMITS + 挖孔模式），
                // 这里只需保证描边宽度不把内容挤变形（内描边，不占额外空间）。
                setStroke((BORDER_DP * dp).toInt(), color)
                setColor(Color.TRANSPARENT)
            }
            border.visibility = View.VISIBLE
        }.onFailure { Log.e(TAG, "showBorder failed: ${it.message}") }
    }

    private fun startBreathing() {
        breathAnimator = ValueAnimator.ofFloat(0.3f, 1f).apply {
            duration = 1600L
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            addUpdateListener { borderView?.alpha = it.animatedValue as Float }
            start()
        }
    }

    fun setBorder(mode: BorderMode) {
        // View 只能主线程改：调用方含捕获线程与显示监听线程，跨线程会抛
        // CalledFromWrongThreadException。该异常若冒泡到 startCapture 的兜底
        // catch，会把整个建流流程一起带走（真机实测：边框着色失败 → 捕获直接
        // stopSelf）。此处统一归位，调用方不必各自关心线程。
        if (Looper.myLooper() != Looper.getMainLooper()) {
            mainHandler.post { setBorder(mode) }
            return
        }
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
        view.alpha = 1f
        when (mode) {
            BorderMode.IDLE -> view.visibility = View.GONE
            BorderMode.MOWING -> {
                showBorder(view, BORDER_GREEN)
                startBreathing()
            }
            BorderMode.DETOUR -> showBorder(view, BORDER_AMBER)
            BorderMode.FAIL_SAFE -> showBorder(view, BORDER_RED)
        }
        refreshBall(RuntimeBus.state.value)
    }

    companion object {
        private const val TAG = "Mower"
        private const val TAP_DURATION_MS = 60L
        /// 悬浮球直径（dp）：够大能拖到，够小不挡游戏操作
        private const val BALL_DP = 46f
        /// 边框描边宽度（dp）。贴边内描边，不额外占空间。
        private const val BORDER_DP = 3f
        private const val PREFS = "mower_overlay"
        private const val KEY_BALL_X = "ball_x"
        private const val KEY_BALL_Y = "ball_y"
        private val BORDER_GREEN = Color.argb(255, 34, 197, 94)
        private val BORDER_AMBER = Color.argb(255, 245, 158, 11)
        private val BORDER_RED = Color.argb(255, 239, 68, 68)
        private val BORDER_IDLE = Color.argb(200, 130, 140, 130)

        @Volatile
        var instance: MowerAccessibilityService? = null
            private set

        /** 最近一次窗口状态变化的前台包名（供 GameLauncher 等待游戏就绪）。 */
        @Volatile
        var currentPackage: String? = null
            private set
    }
}

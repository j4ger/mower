package dev.j4ger.mower.accessibility

import android.accessibilityservice.AccessibilityService
import android.animation.ValueAnimator
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.text.TextUtils
import android.util.Log
import android.view.Display
import android.view.Gravity
import android.view.MotionEvent
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatHudState
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.MowerPrefs
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.WorkMode
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.capture.DisplayViewportMeta
import dev.j4ger.mower.overlay.TacticalGhostView
import uniffi.mower_core.GestureStep
import kotlin.random.Random
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * 无障碍服务双职责（plan §3.6 / §4.1）：
 * 1. 输入注入：单通道 dispatchGesture，动作前随机延迟模拟人类节奏；
 * 2. 悬浮层：**一颗状态胶囊**（单窗口）。游戏画面保持 100% 干净——不再有
 *    全屏边框（真机反馈：丑、且被手机圆角切角），状态全部收进胶囊：
 *    环色 = 状态（绿/琥珀/红/灰），除草中环带呼吸，停机时红环闪烁。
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

    @Volatile
    private var destroyed = false

    /** 多步作战手势执行器（带 token 取消、API 26+ 防卡死抬指与预演硬件锁）。 */
    private lateinit var gestureExecutor: GestureExecutor

    private var ghostView: TacticalGhostView? = null
    private var controlsView: View? = null
    private var controlsParams: WindowManager.LayoutParams? = null
    private var snappedRight = true
    private var pillContainer: LinearLayout? = null
    private var statusDotView: View? = null
    private var pillLabelView: TextView? = null
    private var miniBar: LinearLayout? = null
    private var pauseButton: TextView? = null
    private var combatModeButton: TextView? = null
    private var pillBgDrawable: GradientDrawable? = null
    private var dotBgDrawable: GradientDrawable? = null
    private var pauseBtnBgDrawable: GradientDrawable? = null
    private var combatBtnBgDrawable: GradientDrawable? = null
    private var lastPillStyleKey: Int = Int.MIN_VALUE
    private var lastPauseBtnKey: Int = Int.MIN_VALUE
    private var lastCombatBtnKey: Int = Int.MIN_VALUE
    private var miniBarHide: Runnable? = null
    private val monoBoldTypeface: Typeface by lazy { Typeface.create(Typeface.MONOSPACE, Typeface.BOLD) }
    private val touchSlop by lazy { android.view.ViewConfiguration.get(this).scaledTouchSlop }
    private var breathAnimator: ValueAnimator? = null
    private var activeAnimMode: BorderMode? = null
    private var stateCollectJob: Job? = null
    private var hudCollectJob: Job? = null

    private val dp get() = resources.displayMetrics.density

    override fun onServiceConnected() {
        super.onServiceConnected()
        destroyed = false
        instance = this
        // MIUI/系统重入 onServiceConnected 时先清理旧订阅与旧窗口，防止双悬浮层叠加或双收集器泄漏
        stateCollectJob?.cancel()
        hudCollectJob?.cancel()
        removeOverlay()

        gestureExecutor = GestureExecutor(
            service = this,
            injectHandler = injectHandler,
            onHumanInterrupt = { reason ->
                Log.w(TAG, "human interrupt from GestureExecutor: $reason")
                CaptureService.onHumanTouchInterrupt()
            },
            onGestureCancelledOrRejected = { reason ->
                CaptureService.onCombatGestureCancelled(reason)
            },
        )
        addOverlay()
        setBorder(RuntimeBus.state.value.border)
        // 球的颜色/文字与覆层开关随主运行态走，订阅一次即可
        stateCollectJob = uiScope.launch {
            RuntimeBus.state.collect { state ->
                val hud = RuntimeBus.combatHud.value
                ghostView?.setDisplayOptions(state.combatGhostOverlay, state.combatShowGrid)
                ghostView?.setAccent(state.uiAccent)
                refreshGhostVisibility(state, hud)
                refreshBall(state, hud)
            }
        }
        // 高频作战 HUD 独立订阅，实时驱动全屏幽灵覆层与胶囊意图短标
        hudCollectJob = uiScope.launch {
            RuntimeBus.combatHud.collect { hud ->
                val state = RuntimeBus.state.value
                refreshGhostVisibility(state, hud)
                ghostView?.render(hud)
                if (state.workMode == WorkMode.COMBAT_AI) {
                    refreshBall(state, hud)
                }
            }
        }
        RuntimeBus.update { it.copy(accessibilityReady = true, message = "无障碍通道就绪") }
        Log.i(TAG, "accessibility service connected")
    }

    /** 跟踪前台包名（事件驱动实时推送给 CaptureService，消除轮询延迟）。 */
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            currentPackage = pkg
            onForegroundPackageChanged?.invoke(pkg)
        }
    }

    override fun onInterrupt() {}

    /**
     * 旋转后**重挂一次**悬浮胶囊。
     *
     * 重挂成本很低，换来的是：球的记忆位置按新方向重新夹回屏内、动画重新挂载。
     * （旧版边框时代这条还解决"边框内缩随方向变化"的问题；边框已删，保焊点。）
     */
    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        mainHandler.post {
            if (destroyed) return@post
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
        destroyed = true
        mainHandler.removeCallbacksAndMessages(null)
        uiScope.cancel()
        if (::gestureExecutor.isInitialized) {
            gestureExecutor.cancelAll("service_destroy")
        }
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

    /** 统一为普通注入动作打上 [GestureExecutor.ACTION_MSG_TOKEN]，确保取消时不误删 1ms 抬指保护消息。 */
    private fun postInjectAction(delayMs: Long, action: () -> Unit) {
        val uptimeMs = SystemClock.uptimeMillis() + delayMs.coerceAtLeast(0L)
        injectHandler.postAtTime(Runnable { action() }, GestureExecutor.ACTION_MSG_TOKEN, uptimeMs)
    }

    /** 点击（屏幕坐标）。动作前 80–300ms 随机延迟。 */
    fun tap(x: Int, y: Int) {
        val delay = Random.nextLong(80L, 300L)
        postInjectAction(delay) { dispatchTap(x, y) }
    }

    /** 调试通道用：立即注入，无随机延迟。 */
    fun tapNow(x: Int, y: Int) {
        postInjectAction(0L) { dispatchTap(x, y) }
    }

    /** 是否正在执行作战多步手势（供 Rust 侧识别子弹时间、跳过 bg_diff 与顺延策略步进）。 */
    fun isCombatGestureBusy(): Boolean =
        !destroyed && ::gestureExecutor.isInitialized && gestureExecutor.isBusy()

    /** 执行作战 AI 下发的多步手势序列（内含双重预演硬锁、冷却底线与防卡死抬指）。 */
    fun dispatchCombatSteps(
        steps: List<GestureStep>,
        meta: DisplayViewportMeta,
        dryRun: Boolean,
        logDryRun: Boolean = true,
    ): Boolean {
        if (destroyed || !::gestureExecutor.isInitialized) return false
        return gestureExecutor.execute(steps, meta, dryRun, logDryRun)
    }

    /**
     * 安全铁律取消路径：仅清除带 [GestureExecutor.ACTION_MSG_TOKEN] 的普通手势消息，
     * 随后通知 [GestureExecutor] 作废令牌并在注入线程补发 1ms 悬空抬指，同时抹除幽灵覆层。
     */
    fun cancelPendingGestures(reason: String = "cancel_pending_gestures") {
        injectHandler.removeCallbacksAndMessages(GestureExecutor.ACTION_MSG_TOKEN)
        if (::gestureExecutor.isInitialized) {
            gestureExecutor.cancelAll(reason)
        }
        if (!destroyed) {
            mainHandler.post {
                if (!destroyed) {
                    ghostView?.clearIntent()
                    if (RuntimeBus.state.value.workMode == WorkMode.DAILY &&
                        !RuntimeBus.combatHud.value.calibrationPreviewActive
                    ) {
                        ghostView?.visibility = View.GONE
                    }
                }
            }
        }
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
        postInjectAction(0L) {
            val ok = performGlobalAction(GLOBAL_ACTION_BACK)
            Log.i(TAG, "global back dispatched=$ok")
        }
    }

    /** 滑动（屏幕坐标）。动作前 80–300ms 随机延迟。 */
    fun swipe(x0: Int, y0: Int, x1: Int, y1: Int, durationMs: UInt) {
        val delay = Random.nextLong(80L, 300L)
        postInjectAction(delay) {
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
        }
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

    // ---------- 悬浮层：状态胶囊（单窗口） ----------
    //
    // 游戏画面不再被画任何东西（旧版的全屏描边被用户否掉：丑、且被手机圆角切角）。
    // 状态语义全部收进胶囊本身：
    //   * 环色：绿=除草中、琥珀=暂停/绕行、红=停机、灰=待命（与面板同一套 stateColor）；
    //   * 动画：除草中环带轻微呼吸（活着但不抢戏），停机时红环闪烁（唯一要抢
    //     注意力的状态——它在喊"来看我"）。

    private fun overlayFlags(base: Int): Int {
        // 注意：表达式体（`= ...`）换行在这里会被解析成"没有函数体"，编译期报一堆
        // "Expecting member declaration"——用块体，别图省事把 or 链拆到下一行。
        return base or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
    }

    private fun applyCutout(params: WindowManager.LayoutParams) {
        // LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS 仅在 API 30+ 存在，API 28–29 必须用 SHORT_EDGES
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            params.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        } else if (android.os.Build.VERSION.SDK_INT >= 28) {
            params.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
    }

    /**
     * 屏幕逻辑尺寸（**当前方向**，随旋转变化），球的拖动与吸附要用。
     *
     * 注意别用 max/min 去"归一"成横屏尺寸：面板是竖屏、游戏是横屏，取错方向的尺寸
     * 会把球算到屏幕外（第一版就是这么写的，竖屏下默认位置直接跑到 2598px 外）。
     */
    private fun screenSize(): Pair<Int, Int> {
        val wm = getSystemService(WindowManager::class.java) ?: return 1080 to 1920
        return if (android.os.Build.VERSION.SDK_INT >= 30) {
            val b = wm.currentWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val m = android.util.DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay?.getRealMetrics(m)
            m.widthPixels to m.heightPixels
        }
    }

    /** 读取挖孔安全内边距（左/上/右/下），用于悬浮胶囊贴边防挖孔裁切。 */
    private fun cutoutSafeInsets(): Rect {
        val out = Rect(0, 0, 0, 0)
        runCatching {
            val cutout = when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.R -> {
                    getSystemService(WindowManager::class.java)?.currentWindowMetrics?.windowInsets?.displayCutout
                }
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q -> {
                    getSystemService(DisplayManager::class.java)?.getDisplay(Display.DEFAULT_DISPLAY)?.cutout
                }
                else -> null
            }
            if (cutout != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                out.set(cutout.safeInsetLeft, cutout.safeInsetTop, cutout.safeInsetRight, cutout.safeInsetBottom)
            }
        }
        return out
    }

    /**
     * 按需启停全屏幽灵覆层可见性：
     * - 作战 AI 模式开启覆层、校准闪现预览、或日常模式存在活跃超轻提示时显式置 `VISIBLE`；
     * - 其余状态（含暂停/切后台/熔断或日常提示 650ms 淡出后）一律 `GONE`，零常驻 GPU 合成层。
     */
    private fun refreshGhostVisibility(state: RuntimeState, hud: CombatHudState) {
        val ghost = ghostView ?: return
        val canShowLive = state.capturing && !state.interactive && !state.targetHidden &&
            state.border != BorderMode.FAIL_SAFE
        val showCombat = canShowLive && state.workMode == WorkMode.COMBAT_AI && state.combatGhostOverlay
        val showDailyMinimal = canShowLive && state.workMode == WorkMode.DAILY &&
            state.dailyActionOverlay && hud.active && hud.minimalOverlay
        val shouldShow = showCombat || showDailyMinimal || hud.calibrationPreviewActive
        val targetVis = if (shouldShow) View.VISIBLE else View.GONE
        if (ghost.visibility != targetVis) {
            ghost.visibility = targetVis
            if (targetVis == View.GONE) {
                ghost.clearIntent()
            }
        }
    }

    private fun addOverlay() {
        if (destroyed) return
        val wm = getSystemService(WindowManager::class.java) ?: return

        // 1. 底层全屏只读幽灵覆层（必须先于悬浮胶囊添加，默认 GONE 按需显隐避免 24/7 占 GPU 合成层）
        val ghost = TacticalGhostView(this)
        val curState = RuntimeBus.state.value
        val curHud = RuntimeBus.combatHud.value
        ghost.onFadedOut = { expiredTs ->
            if (!destroyed && RuntimeBus.state.value.workMode == WorkMode.DAILY) {
                val cur = RuntimeBus.combatHud.value
                // 必须同步清理过期 HUD 再置 GONE，避免下一次 RuntimeBus.state 推送重新拉起常驻 GPU 图层
                if (cur.minimalOverlay && !cur.calibrationPreviewActive && cur.timestampMs == expiredTs) {
                    RuntimeBus.clearCombatHud()
                    ghostView?.visibility = View.GONE
                }
            }
        }
        ghost.setDisplayOptions(curState.combatGhostOverlay, curState.combatShowGrid)
        ghost.setAccent(curState.uiAccent)
        ghost.render(curHud)
        ghost.visibility = View.GONE
        val ghostParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            overlayFlags(WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE),
            PixelFormat.TRANSLUCENT,
        ).also { applyCutout(it) }
        runCatching {
            wm.addView(ghost, ghostParams)
            ghostView = ghost
            refreshGhostVisibility(curState, curHud)
        }.onFailure { Log.e(TAG, "ghost overlay failed: ${it.message}") }

        // 2. 顶层状态胶囊（球 + 操作条，初始收起；附带 FLAG_WATCH_OUTSIDE_TOUCH 监听人工触屏介入）
        val root = buildControls()
        controlsView = root
        val (sw, sh) = screenSize()
        val insets = cutoutSafeInsets()
        val (rightSide, by) = savedBallPosition(sw, sh, insets)
        snappedRight = rightSide
        controlsParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            overlayFlags(
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                    WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH,
            ),
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or if (snappedRight) Gravity.END else Gravity.START
            x = (EDGE_MARGIN_DP * dp).toInt() + if (snappedRight) insets.right else insets.left
            y = by
        }.also { applyCutout(it) }
        runCatching { wm.addView(root, controlsParams) }
            .onFailure { Log.e(TAG, "controls overlay failed: ${it.message}") }
        refreshBall(curState, curHud)
    }

    private fun removeOverlay() {
        stopBreathAnimation()
        miniBar?.animate()?.cancel()
        miniBarHide?.let { mainHandler.removeCallbacks(it) }
        miniBarHide = null
        val wm = getSystemService(WindowManager::class.java) ?: return
        controlsView?.let { runCatching { wm.removeView(it) } }
        ghostView?.let { runCatching { wm.removeView(it) } }
        ghostView = null
        controlsView = null
        pillContainer = null
        statusDotView = null
        pillLabelView = null
        miniBar = null
        pauseButton = null
        combatModeButton = null
        pillBgDrawable = null
        dotBgDrawable = null
        pauseBtnBgDrawable = null
        combatBtnBgDrawable = null
        lastPillStyleKey = Int.MIN_VALUE
        lastPauseBtnKey = Int.MIN_VALUE
        lastCombatBtnKey = Int.MIN_VALUE
    }

    /**
     * Swiss Editorial 高对比悬浮标签 + 锐利单行快捷条：
     * - 为什么使用纸白底（#FAF9F5）+ 2dp 墨黑硬边（#101010）+ 酸橙/电青方点：
     *   明日方舟原生界面为深色暗调工业风，亮纸白配墨黑硬边在深色战场上能形成强图底分离，
     *   确保用户一眼扫到当前状态与快捷按钮，不错过暂停或降级预演入口；
     * - 所有动态背景 Drawable 均缓存后原地修改，零逐帧对象分配。
     */
    private fun buildControls(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            clipChildren = false
            clipToPadding = false
            // 为 2dp 墨黑硬边与投影留出 6dp 透明边距，避免 WindowManager WRAP_CONTENT 裁切描边
            val pad = (6 * dp).toInt()
            setPadding(pad, pad, pad, pad)
            // 监听窗口外触屏（ACTION_OUTSIDE）：仅在作战接管态且非本服务合成手势窗口内触发人工接管打断
            setOnTouchListener { _, event ->
                if (event.actionMasked == MotionEvent.ACTION_OUTSIDE) {
                    handleOutsideHumanTouch()
                }
                false
            }
        }

        val isNarrow = (resources.displayMetrics.widthPixels / dp) < 400f
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = swissTagDrawable(PAPER_WHITE, INK_BLACK, 2f)
            elevation = 8f * dp
            minimumHeight = (50 * dp).toInt()
            val padH = ((if (isNarrow) 2f else 3f) * dp).toInt()
            val padV = (3 * dp).toInt()
            setPadding(padH, padV, padH, padV)
            visibility = View.GONE
        }
        // 作战 AI 专属快捷切换键（动作动词「接管 / 仅预演」消除当前态/目标态歧义），日常模式隐藏
        val combatBg = swissTagDrawable(ACID_LIME, INK_BLACK, 1.5f)
        combatBtnBgDrawable = combatBg
        combatModeButton = swissActionButton("接管", ACID_LIME, INK_BLACK, INK_BLACK, "切换预演或接管", combatBg) {
            toggleCombatExecMode()
        }.apply {
            visibility = if (RuntimeBus.state.value.workMode == WorkMode.COMBAT_AI) View.VISIBLE else View.GONE
        }
        bar.addView(combatModeButton)

        val pauseBg = swissTagDrawable(BTN_BG_NEUTRAL, INK_BLACK, 1.5f)
        pauseBtnBgDrawable = pauseBg
        pauseButton = swissActionButton("暂停", BTN_BG_NEUTRAL, INK_BLACK, INK_BLACK, "暂停或继续", pauseBg) {
            togglePause()
        }
        bar.addView(pauseButton)
        bar.addView(swissActionButton("面板", BTN_BG_NEUTRAL, INK_BLACK, INK_BLACK, "打开除草机") { openPanel() })
        bar.addView(swissActionButton("停止", BTN_BG_DANGER, BTN_FG_DANGER, CRIMSON_RED, "停止除草") { stopBot() })
        miniBar = bar
        root.addView(
            bar,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { rightMargin = (6 * dp).toInt() },
        )

        val dotSize = (8 * dp).toInt()
        val cachedDotBg = squareDotDrawable(ACID_LIME, INK_BLACK)
        dotBgDrawable = cachedDotBg
        val dot = View(this).apply {
            layoutParams = LinearLayout.LayoutParams(dotSize, dotSize).apply {
                marginEnd = (7 * dp).toInt()
            }
            background = cachedDotBg
            visibility = View.GONE
        }
        statusDotView = dot

        val label = TextView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            )
            gravity = Gravity.CENTER
            textSize = 12.5f
            typeface = monoBoldTypeface
            setTextColor(INK_BLACK)
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.END
            maxWidth = (164 * dp).toInt()
            text = "待命"
        }
        pillLabelView = label

        val cachedPillBg = swissTagDrawable(PAPER_WHITE, INK_BLACK, 1.5f)
        pillBgDrawable = cachedPillBg
        val pill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            val h = (PILL_HEIGHT_DP * dp).toInt()
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                h,
            )
            minimumWidth = h
            setPadding((10 * dp).toInt(), 0, (10 * dp).toInt(), 0)
            background = cachedPillBg
            elevation = 6f * dp
            isClickable = true
            contentDescription = "除草机悬浮标签：点开快捷条，拖动移动，长按暂停"
            setOnClickListener { toggleMiniBar() }
            setOnTouchListener(ballTouchListener())
            addView(dot)
            addView(label)
        }
        pillContainer = pill
        root.addView(pill)
        return root
    }

    private fun swissActionButton(
        labelText: String,
        bgColor: Int,
        fgColor: Int,
        borderColor: Int,
        desc: String,
        reuseDrawable: GradientDrawable? = null,
        onClick: () -> Unit,
    ): TextView = TextView(this).apply {
        // 最小 44dp 触控热区 + 锐利 2dp 圆角墨线边框；窄屏（<400dp 竖屏/折叠外屏/小窗）收紧横边距防 4 键裁切
        val isNarrow = (resources.displayMetrics.widthPixels / dp) < 400f
        val minTouch = (44 * dp).toInt()
        val marginH = ((if (isNarrow) 1.5f else 2f) * dp).toInt()
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            minTouch,
        ).apply {
            marginStart = marginH
            marginEnd = marginH
        }
        minWidth = minTouch
        val padH = ((if (isNarrow) 8f else 10f) * dp).toInt()
        setPadding(padH, 0, padH, 0)
        gravity = Gravity.CENTER
        textSize = 12f
        typeface = monoBoldTypeface
        isSingleLine = true
        text = labelText
        setTextColor(fgColor)
        contentDescription = desc
        background = reuseDrawable ?: swissTagDrawable(bgColor, borderColor, 1.5f)
        isClickable = true
        setOnClickListener { onClick() }
    }

    private fun swissTagDrawable(bgColor: Int, strokeColor: Int, strokeWidthDp: Float) = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = TAG_RADIUS_DP * dp
        setColor(bgColor)
        setStroke((strokeWidthDp * dp).toInt().coerceAtLeast(1), strokeColor)
    }

    private fun squareDotDrawable(fillColor: Int, strokeColor: Int) = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = 1f * dp
        setColor(fillColor)
        setStroke((1f * dp).toInt().coerceAtLeast(1), strokeColor)
    }

    /**
     * 胶囊触摸：拖动 / 单击（展开操作条）/ 长按（暂停或继续）三合一。
     *
     * **每个分支都必须 return true**——旧版在 MOVE 未超过 touchSlop 时返回 false，
     * 触摸流在那里断掉：UP 收不到 → 单击不触发；moved 永远是 false → 拖动也不工作。
     * 悬浮球"完全没法交互"的根因就是它。单击改为在 UP 里手动 [View.performClick]
     * （触摸器吃掉了事件流，系统的点击判定不会再跑）；长按用 Handler 自实现。
     */
    private fun ballTouchListener() = object : View.OnTouchListener {
        private var downRawX = 0f
        private var downRawY = 0f
        private var startX = 0
        private var startY = 0
        private var moved = false
        private var longPressFired = false
        private val longPress = Runnable {
            longPressFired = true
            togglePause()
        }

        override fun onTouch(v: View, e: MotionEvent): Boolean {
            val p = controlsParams ?: return false
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downRawX = e.rawX
                    downRawY = e.rawY
                    val (sw, _) = screenSize()
                    val cw = controlsView?.width ?: (PILL_HEIGHT_DP * dp).toInt()
                    // 拖动开始时换算为绝对 START 坐标，保证左右任一侧贴边起拖都不跳变
                    startX = if (snappedRight) (sw - cw - p.x).coerceAtLeast(0) else p.x
                    startY = p.y
                    moved = false
                    longPressFired = false
                    mainHandler.postDelayed(longPress, LONG_PRESS_MS)
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = e.rawX - downRawX
                    val dy = e.rawY - downRawY
                    if (!moved && (kotlin.math.abs(dx) > touchSlop || kotlin.math.abs(dy) > touchSlop)) {
                        moved = true
                        mainHandler.removeCallbacks(longPress)
                        hideMiniBar()
                    }
                    if (moved) {
                        val (sw, sh) = screenSize()
                        val insets = cutoutSafeInsets()
                        val cw = controlsView?.width ?: v.width
                        val ch = controlsView?.height ?: v.height
                        val minX = insets.left
                        val maxX = (sw - cw - insets.right).coerceAtLeast(minX)
                        val minY = insets.top
                        val maxY = (sh - ch - insets.bottom).coerceAtLeast(minY)
                        p.gravity = Gravity.TOP or Gravity.START
                        p.x = (startX + dx).toInt().coerceIn(minX, maxX)
                        p.y = (startY + dy).toInt().coerceIn(minY, maxY)
                        runCatching { getSystemService(WindowManager::class.java)?.updateViewLayout(controlsView, p) }
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(longPress)
                    if (moved) {
                        snapBallToEdge()
                    } else if (!longPressFired && e.actionMasked == MotionEvent.ACTION_UP) {
                        v.performClick()
                    }
                }
            }
            return true
        }
    }

    private fun snapBallToEdge() {
        val p = controlsParams ?: return
        val wm = getSystemService(WindowManager::class.java) ?: return
        val (sw, sh) = screenSize()
        val insets = cutoutSafeInsets()
        val w = controlsView?.width ?: 0
        val h = controlsView?.height ?: (PILL_HEIGHT_DP * dp).toInt()
        snappedRight = (p.x + w / 2) >= sw / 2
        val minY = insets.top
        val maxY = (sh - h - insets.bottom).coerceAtLeast(minY)
        // 使用 Gravity.END/START 贴边锚定 + 挖孔安全边距：胶囊变宽或展开快捷条时自动向屏内伸展
        p.gravity = Gravity.TOP or if (snappedRight) Gravity.END else Gravity.START
        p.x = (EDGE_MARGIN_DP * dp).toInt() + if (snappedRight) insets.right else insets.left
        p.y = p.y.coerceIn(minY, maxY)
        runCatching { wm.updateViewLayout(controlsView, p) }
        val ratio = if (sh > 0) (p.y.toFloat() / sh.toFloat()).coerceIn(0f, 1f) else 0.33f
        val yKey = if (sw > sh) KEY_BALL_Y_LAND else KEY_BALL_Y_PORT
        prefs().edit().putBoolean(KEY_BALL_RIGHT, snappedRight).putFloat(yKey, ratio).apply()
    }

    /** 胶囊位置记忆：按横/竖屏分别保存 Y 比例并夹紧于挖孔安全区内，默认贴右侧上三分之一处。 */
    private fun savedBallPosition(sw: Int, sh: Int, insets: Rect): Pair<Boolean, Int> {
        val p = prefs()
        val size = (PILL_HEIGHT_DP * dp).toInt()
        val right = p.getBoolean(KEY_BALL_RIGHT, true)
        val yKey = if (sw > sh) KEY_BALL_Y_LAND else KEY_BALL_Y_PORT
        val savedRatio = p.getFloat(yKey, -1f)
        val rawY = if (savedRatio in 0f..1f) (savedRatio * sh).toInt() else (sh / 3)
        val minY = insets.top
        val maxY = (sh - size - insets.bottom).coerceAtLeast(minY)
        return right to rawY.coerceIn(minY, maxY)
    }

    private fun prefs() = getSharedPreferences(PREFS, MODE_PRIVATE)

    private fun toggleMiniBar() {
        val bar = miniBar ?: return
        if (bar.visibility == View.VISIBLE) {
            hideMiniBar()
            return
        }
        layoutBarDirection()
        updatePillLabelMaxWidth(barExpanded = true)
        bar.animate().cancel()
        bar.alpha = 0f
        bar.visibility = View.VISIBLE
        bar.animate().alpha(1f).setDuration(120L).start()
        // 自动收起：悬浮条不该长期占屏
        val hide = Runnable { hideMiniBar() }
        miniBarHide = hide
        mainHandler.postDelayed(hide, 6000L)
    }

    /** 窄屏（<400dp）或竖屏展开快捷条时收紧胶囊文本上限，确保 4 键 COMBAT_AI 快捷条 + 胶囊零裁切。 */
    private fun updatePillLabelMaxWidth(barExpanded: Boolean) {
        val label = pillLabelView ?: return
        val dm = resources.displayMetrics
        val widthDp = dm.widthPixels / dp
        val isCompact = widthDp < 400f || dm.widthPixels < dm.heightPixels
        val targetDp = when {
            !barExpanded || !isCompact -> 164
            RuntimeBus.state.value.workMode == WorkMode.COMBAT_AI -> if (widthDp < 400f) 88 else 96
            else -> if (widthDp < 400f) 112 else 116
        }
        val targetPx = (targetDp * dp).toInt()
        if (label.maxWidth != targetPx) {
            label.maxWidth = targetPx
        }
    }

    /**
     * 操作条展开方向：球贴哪边就往**反方向**展开（贴右边缘往左开、贴左边缘往右开），
     * 否则条会伸到屏幕外去。实现就是换子 View 顺序（条在球的左还是右）。
     */
    private fun layoutBarDirection() {
        val root = controlsView as? LinearLayout ?: return
        val pill = pillContainer ?: return
        val bar = miniBar ?: return
        root.removeAllViews()
        val lp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply {
            marginStart = (6 * dp).toInt()
            marginEnd = (6 * dp).toInt()
        }
        if (!snappedRight) {
            root.addView(pill)
            root.addView(bar, lp)
        } else {
            root.addView(bar, lp)
            root.addView(pill)
        }
    }

    private fun hideMiniBar() {
        miniBarHide?.let { mainHandler.removeCallbacks(it) }
        miniBarHide = null
        miniBar?.animate()?.cancel()
        miniBar?.visibility = View.GONE
        updatePillLabelMaxWidth(barExpanded = false)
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
        // 停机/熔断终态打开面板查看原因时不再重复触发 enterInteractive 覆盖停机文案
        if (state.capturing && !state.interactive && state.border != BorderMode.FAIL_SAFE && state.stopHint == null) {
            CaptureService.enterInteractive()
        }
        runCatching {
            startActivity(
                Intent(this, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            )
        }.onFailure { Log.w(TAG, "open panel failed: ${it.message}") }
    }

    /** 人工触屏接管检测：仅在实际战斗接管期间用户点中屏幕才触发让权暂停，在编队/选关等待页点「开始行动」不误停。 */
    private fun handleOutsideHumanTouch() {
        val s = RuntimeBus.state.value
        if (!s.capturing || s.interactive) return
        if (s.workMode != WorkMode.COMBAT_AI || s.combatExecMode != CombatExecMode.TAKEOVER) return
        if (!s.combatInterruptOnTouch) return
        val hudBadge = RuntimeBus.combatHud.value.badgeText
        val activelyInBattle = s.lastScreen == "battle_running" ||
            (hudBadge.isNotEmpty() && !hudBadge.startsWith("等待入战") && hudBadge != "待机" && hudBadge != "观察就绪")
        if (!activelyInBattle) return
        if (::gestureExecutor.isInitialized && gestureExecutor.isWithinSyntheticTouchWindow()) return
        Log.i(TAG, "ACTION_OUTSIDE detected during TAKEOVER battle → human interrupt")
        CaptureService.onHumanTouchInterrupt()
    }

    /** 悬浮快捷条切换作战「预演 / 接管」档位（无模型时禁止切入接管并弹短提示）。 */
    private fun toggleCombatExecMode() {
        val cur = RuntimeBus.state.value
        val next = if (cur.combatExecMode == CombatExecMode.DRY_RUN) {
            if (cur.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                RuntimeBus.log("尚未导入作战模型或开启演示后端，保持预演模式")
                Toast.makeText(this, "请先导入作战模型或开启演示模式", Toast.LENGTH_SHORT).show()
                hideMiniBar()
                return
            }
            CombatExecMode.TAKEOVER
        } else {
            CombatExecMode.DRY_RUN
        }
        if (next == CombatExecMode.DRY_RUN) {
            cancelPendingGestures("pill_switch_to_dry_run")
        }
        RuntimeBus.update {
            it.copy(
                combatExecMode = next,
                message = if (next == CombatExecMode.DRY_RUN) "作战已切回只读预演" else "作战已切换至主动接管",
            )
        }
        MowerPrefs.saveConfig(this, RuntimeBus.state.value)
        CaptureService.syncCombatMode()
        RuntimeBus.log("悬浮条切换作战执行档位 → ${if (next == CombatExecMode.DRY_RUN) "预演" else "接管"}")
        hideMiniBar()
    }

    private fun stopBot() {
        hideMiniBar()
        RuntimeBus.log("悬浮球：停止捕获")
        CaptureService.stop(this)
    }

    private fun setTextIfChanged(view: TextView?, next: String) {
        if (view != null && view.text?.toString() != next) {
            view.text = next
        }
    }

    /** 胶囊色彩与文案随运行态实时同步：按状态键去重，仅在视觉状态实际变化时修改 Drawable/文案，零 4fps 冗余重绘。 */
    private fun refreshBall(state: RuntimeState, hud: CombatHudState = RuntimeBus.combatHud.value) {
        if (destroyed) return
        val root = controlsView ?: return
        val dot = statusDotView ?: return
        val label = pillLabelView ?: return

        val shouldShow = state.capturing || state.border == BorderMode.FAIL_SAFE
        if (!shouldShow) {
            hideMiniBar()
            stopBreathAnimation()
            if (root.visibility != View.GONE) {
                root.visibility = View.GONE
            }
            return
        }
        if (root.visibility != View.VISIBLE) {
            root.visibility = View.VISIBLE
        }

        val border2Px = (2f * dp).toInt().coerceAtLeast(1)
        val border15Px = (1.5f * dp).toInt().coerceAtLeast(1)
        val dotStrokePx = (1f * dp).toInt().coerceAtLeast(1)

        // 按 state.uiAccent 解析活动强调色与反色正文；cyan 主题下预演自动切信号黄与接管区分
        val accentIdx = when (state.uiAccent) {
            "orange" -> ACCENT_ORANGE
            "cyan" -> ACCENT_CYAN
            else -> ACCENT_LIME
        }
        val accentFill = when (accentIdx) {
            ACCENT_ORANGE -> ORANGE_ACCENT
            ACCENT_CYAN -> CYAN_ACCENT
            else -> ACID_LIME
        }
        val onAccentText = if (accentIdx == ACCENT_ORANGE) Color.WHITE else INK_BLACK
        val dryRunDotColor = if (accentIdx == ACCENT_CYAN) YELLOW_DRY_RUN else CYAN_DRY_RUN
        val dryRunBtnBg = if (accentIdx == ACCENT_CYAN) BTN_BG_DRY_YELLOW else BTN_BG_DRY_RUN
        val dryRunBtnFg = if (accentIdx == ACCENT_CYAN) BTN_FG_DRY_YELLOW else BTN_FG_DRY_RUN

        val isCombat = state.workMode == WorkMode.COMBAT_AI
        val isDry = state.combatExecMode == CombatExecMode.DRY_RUN
        val lockedByNoModel = isDry && state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
        val combatBtnKey = if (!isCombat) {
            0
        } else {
            1 or (if (isDry) 2 else 0) or (if (lockedByNoModel) 4 else 0) or (accentIdx shl 3)
        }
        if (combatBtnKey != lastCombatBtnKey) {
            lastCombatBtnKey = combatBtnKey
            combatModeButton?.apply {
                visibility = if (isCombat) View.VISIBLE else View.GONE
                if (isCombat) {
                    // 动作动词「接管 / 仅预演」明确表达点击结果，零歧义
                    setTextIfChanged(this, if (isDry) "接管" else "仅预演")
                    alpha = if (lockedByNoModel) 0.45f else 1f
                    setTextColor(if (isDry) onAccentText else dryRunBtnFg)
                    combatBtnBgDrawable?.apply {
                        setColor(if (isDry) accentFill else dryRunBtnBg)
                        setStroke(border15Px, INK_BLACK)
                    }
                }
            }
        }

        // 暂停/继续按钮仅在 interactive 或主题强调色切换时原地切色：暂停态高亮主题色「继续」，运行态纸白「暂停」
        val pauseBtnKey = (if (state.interactive) 1 else 0) or (accentIdx shl 1)
        if (pauseBtnKey != lastPauseBtnKey) {
            lastPauseBtnKey = pauseBtnKey
            pauseButton?.apply {
                setTextIfChanged(this, if (state.interactive) "继续" else "暂停")
                setTextColor(if (state.interactive) onAccentText else INK_BLACK)
                pauseBtnBgDrawable?.apply {
                    setColor(if (state.interactive) accentFill else BTN_BG_NEUTRAL)
                    setStroke(border15Px, INK_BLACK)
                }
            }
        }

        val pillBaseStyle = when {
            // 安全硬锁：FAIL_SAFE 始终最高优先级，不可被暂停/作战态或主题强调色覆盖
            state.border == BorderMode.FAIL_SAFE -> STYLE_FAIL_SAFE
            state.interactive -> STYLE_INTERACTIVE
            state.border == BorderMode.IDLE -> STYLE_IDLE
            isCombat && isDry -> STYLE_COMBAT_DRY
            isCombat -> STYLE_COMBAT_TAKEOVER
            else -> STYLE_DAILY_MOWING
        }
        val pillStyleKey = pillBaseStyle or (accentIdx shl 4)

        if (pillStyleKey != lastPillStyleKey) {
            lastPillStyleKey = pillStyleKey
            if (dot.visibility != View.VISIBLE) {
                dot.visibility = View.VISIBLE
            }
            when (pillBaseStyle) {
                STYLE_FAIL_SAFE -> {
                    dotBgDrawable?.apply {
                        setColor(CRIMSON_RED)
                        setStroke(dotStrokePx, CRIMSON_DARK)
                    }
                    pillBgDrawable?.apply {
                        setColor(FAILSAFE_BG)
                        setStroke(border2Px, CRIMSON_RED)
                    }
                    label.setTextColor(BTN_FG_DANGER)
                }
                STYLE_INTERACTIVE -> {
                    dotBgDrawable?.apply {
                        setColor(onAccentText)
                        setStroke(0, Color.TRANSPARENT)
                    }
                    pillBgDrawable?.apply {
                        setColor(accentFill)
                        setStroke(border2Px, INK_BLACK)
                    }
                    label.setTextColor(onAccentText)
                }
                STYLE_IDLE -> {
                    dotBgDrawable?.apply {
                        setColor(DOT_IDLE)
                        setStroke(dotStrokePx, INK_BLACK)
                    }
                    pillBgDrawable?.apply {
                        setColor(PAPER_WHITE)
                        setStroke(border15Px, INK_BLACK)
                    }
                    label.setTextColor(INK_BLACK)
                }
                STYLE_COMBAT_DRY -> {
                    dotBgDrawable?.apply {
                        setColor(dryRunDotColor)
                        setStroke(dotStrokePx, INK_BLACK)
                    }
                    pillBgDrawable?.apply {
                        setColor(PAPER_WHITE)
                        setStroke(border2Px, INK_BLACK)
                    }
                    label.setTextColor(INK_BLACK)
                }
                else -> {
                    // STYLE_COMBAT_TAKEOVER / STYLE_DAILY_MOWING 均采用纸白底 + 墨黑硬边 + 主题强调色方点
                    dotBgDrawable?.apply {
                        setColor(accentFill)
                        setStroke(dotStrokePx, INK_BLACK)
                    }
                    pillBgDrawable?.apply {
                        setColor(PAPER_WHITE)
                        setStroke(border2Px, INK_BLACK)
                    }
                    label.setTextColor(INK_BLACK)
                }
            }
        }

        val nextLabel = when (pillBaseStyle) {
            STYLE_FAIL_SAFE -> "已停机"
            STYLE_INTERACTIVE -> "已暂停"
            STYLE_IDLE -> "待命"
            STYLE_COMBAT_DRY, STYLE_COMBAT_TAKEOVER -> {
                val intentShort = hud.badgeText.trim()
                if (intentShort.isNotEmpty() && intentShort != "待机") {
                    "${if (isDry) "预演" else "接管"} · $intentShort"
                } else {
                    if (isDry) "AI 预演" else "AI 接管"
                }
            }
            else -> when {
                state.activeTaskLabel.contains("刷理智") && state.maxRounds > 0 -> {
                    val roundStr = "${state.farmRound.coerceAtLeast(1)}/${state.maxRounds}"
                    val stage = state.targetStage.trim()
                    if (stage.isNotEmpty()) "$stage · $roundStr" else roundStr
                }
                state.taskTotal > 0 ->
                    "${(state.taskIndex + 1).coerceAtMost(state.taskTotal)}/${state.taskTotal}"
                state.statusGlyphCore.isNotBlank() -> state.statusGlyphCore
                else -> "除草"
            }
        }
        setTextIfChanged(label, nextLabel)

        // 仅在可见且非暂停、非后台挂起时运行状态点呼吸/闪烁动画，节省后台动画功耗
        val wantAnimMode = when {
            state.border == BorderMode.FAIL_SAFE -> BorderMode.FAIL_SAFE
            state.interactive || state.targetHidden -> null
            state.border == BorderMode.MOWING -> BorderMode.MOWING
            else -> null
        }
        if (wantAnimMode == null) {
            stopBreathAnimation()
        } else if (activeAnimMode != wantAnimMode || breathAnimator?.isRunning != true) {
            startStateAnimation(wantAnimMode)
        }
    }

    private fun stopBreathAnimation() {
        breathAnimator?.removeAllUpdateListeners()
        breathAnimator?.cancel()
        breathAnimator = null
        activeAnimMode = null
        statusDotView?.alpha = 1f
    }

    /** 仅对状态彩点做轻呼吸/停机闪烁，保持亮白胶囊本体稳重不刺眼。 */
    private fun startStateAnimation(mode: BorderMode) {
        stopBreathAnimation()
        val dot = statusDotView ?: return
        dot.alpha = 1f
        val anim = when (mode) {
            BorderMode.MOWING -> ValueAnimator.ofFloat(0.35f, 1f).apply {
                duration = 1300L
                repeatMode = ValueAnimator.REVERSE
                repeatCount = ValueAnimator.INFINITE
            }
            BorderMode.FAIL_SAFE -> ValueAnimator.ofFloat(1f, 0.25f).apply {
                duration = 650L
                repeatMode = ValueAnimator.REVERSE
                repeatCount = ValueAnimator.INFINITE
            }
            else -> null
        } ?: return
        activeAnimMode = mode
        breathAnimator = anim
        anim.addUpdateListener { statusDotView?.alpha = it.animatedValue as Float }
        anim.start()
    }

    fun setBorder(mode: BorderMode) {
        if (destroyed) return
        if (Looper.myLooper() != Looper.getMainLooper()) {
            mainHandler.post { if (!destroyed) setBorder(mode) }
            return
        }
        val pill = pillContainer
        if (pill == null || !pill.isAttachedToWindow) {
            if (controlsView != null) {
                Log.w(TAG, "controls view detached → rebuild overlay")
                removeOverlay()
            }
            addOverlay()
        }
        // 统一交由 refreshBall 的 wantAnimMode 守卫决定是否启停动画，避免待机/暂停空跑 ValueAnimator
        refreshBall(RuntimeBus.state.value, RuntimeBus.combatHud.value)
    }

    companion object {
        private const val TAG = "Mower"
        private const val TAP_DURATION_MS = 60L
        /// 悬浮标签触控高度（dp）：44dp 符合无障碍最小触控热区标准
        private const val PILL_HEIGHT_DP = 44f
        /// Swiss Editorial 锐利标签圆角（dp）
        private const val TAG_RADIUS_DP = 2f
        private const val EDGE_MARGIN_DP = 10f
        private const val PREFS = "mower_overlay"
        private const val KEY_BALL_RIGHT = "ball_right"
        private const val KEY_BALL_Y_PORT = "ball_y_port"
        private const val KEY_BALL_Y_LAND = "ball_y_land"
        private const val LONG_PRESS_MS = 480L
        private const val STYLE_FAIL_SAFE = 0
        private const val STYLE_INTERACTIVE = 1
        private const val STYLE_IDLE = 2
        private const val STYLE_COMBAT_DRY = 3
        private const val STYLE_COMBAT_TAKEOVER = 4
        private const val STYLE_DAILY_MOWING = 5
        private const val ACCENT_LIME = 0
        private const val ACCENT_ORANGE = 1
        private const val ACCENT_CYAN = 2

        // Style D — Swiss Editorial Zine 高对比调色板（纸白 + 墨黑硬边 + 可切换酸橙/国际橙/电青强调）
        private val PAPER_WHITE = Color.rgb(250, 249, 245)       // #FAF9F5
        private val INK_BLACK = Color.rgb(16, 16, 16)            // #101010
        private val ACID_LIME = Color.rgb(204, 255, 0)           // #CCFF00
        private val ORANGE_ACCENT = Color.rgb(255, 77, 0)        // #FF4D00
        private val CYAN_ACCENT = Color.rgb(0, 229, 255)         // #00E5FF
        private val CYAN_DRY_RUN = Color.rgb(0, 200, 230)        // #00C8E6
        private val YELLOW_DRY_RUN = Color.rgb(255, 230, 0)      // #FFE600 cyan 主题下的预演区分点
        private val DOT_IDLE = Color.rgb(88, 87, 82)             // #585752
        private val CRIMSON_RED = Color.rgb(220, 38, 38)         // #DC2626
        private val CRIMSON_DARK = Color.rgb(127, 29, 29)        // #7F1D1D
        private val FAILSAFE_BG = Color.rgb(254, 242, 242)       // #FEF2F2

        private val BTN_BG_NEUTRAL = Color.rgb(255, 255, 255)    // #FFFFFF
        private val BTN_BG_DRY_RUN = Color.rgb(224, 249, 255)    // #E0F9FF
        private val BTN_FG_DRY_RUN = Color.rgb(10, 77, 92)       // #0A4D5C
        private val BTN_BG_DRY_YELLOW = Color.rgb(255, 251, 235) // #FFFBEB
        private val BTN_FG_DRY_YELLOW = Color.rgb(113, 63, 18)   // #713F12
        private val BTN_BG_DANGER = Color.rgb(254, 226, 226)     // #FEE2E2
        private val BTN_FG_DANGER = Color.rgb(185, 28, 28)       // #B91C1C

        @Volatile
        var instance: MowerAccessibilityService? = null
            private set

        /** 最近一次窗口状态变化的前台包名（供 GameLauncher 等待游戏就绪）。 */
        @Volatile
        var currentPackage: String? = null
            private set

        /** 事件驱动前台包名变更回调（供 CaptureService 实现 <10ms 切后台挂起与重同步）。 */
        @Volatile
        var onForegroundPackageChanged: ((String) -> Unit)? = null
    }
}

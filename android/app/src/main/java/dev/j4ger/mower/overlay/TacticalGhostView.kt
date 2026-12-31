package dev.j4ger.mower.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.os.Looper
import android.os.SystemClock
import android.text.TextPaint
import android.text.TextUtils
import android.util.TypedValue
import android.view.View
import android.view.WindowInsets
import dev.j4ger.mower.CombatHudState
import dev.j4ger.mower.NormArrowUi
import dev.j4ger.mower.NormRectUi
import java.util.Locale
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

/**
 * 实时作战与日常意图幽灵覆层（Style D — Swiss Editorial Zine 硬件加速 Canvas View）。
 *
 * 为什么采用锐利直角（SQUARE/MITER）+ 重墨黑套壳（#E6101010）+ 纸白硬边徽章：
 * - 明日方舟同时存在高亮度雪原/沙漠与极暗深海/深色菜单界面，所有瞄准准星、括号、拖拽轨迹、
 *   朝向箭与轮盘环均先绘 `+2.2dp` 重墨黑套壳再叠酸橙/电青主色，在亮暗战场均稳定维持 >10:1 对比度；
 * - 所有 `Paint`/`Path`/`RectF`/`FontMetrics` 均预分配，徽章文案在 `render()` 中预格式化缓存，
 *   并在 `STALE_HOLD_MS` 调度单次延迟触发器驱动过期淡出，空闲期 View.GONE 零 CPU/零堆分配。
 */
class TacticalGhostView(context: Context) : View(context) {

    private val dp = resources.displayMetrics.density

    @Volatile
    private var hudState: CombatHudState = CombatHudState()
    @Volatile
    private var showOverlay: Boolean = true
    @Volatile
    private var showGrid: Boolean = false
    @Volatile
    private var accentKeyCached: String = "lime"
    @Volatile
    private var activeAccentColor: Int = COLOR_LIME
    @Volatile
    private var dryRunAccentColor: Int = COLOR_CYAN
    @Volatile
    private var lastUpdateMonoMs: Long = 0L

    /** 超轻日常提示淡出完毕后的回调（透传过期项 timestampMs，通知无障碍服务清理 HUD 并置 View.GONE，零常驻 GPU 图层）。 */
    var onFadedOut: ((expiredTimestampMs: Long) -> Unit)? = null

    private var fadeCallbackFired: Boolean = false

    // 预格式化与预截断徽章文本缓存（仅在 render()/onSizeChanged() 变更时更新，onDraw 零分配）
    @Volatile
    private var cachedTitleRaw: String = "预演 · 待机"
    @Volatile
    private var cachedMetaRaw: String = "0fps · 0ms · 0%"
    @Volatile
    private var cachedMinimalRaw: String = ""
    @Volatile
    private var cachedTitleText: CharSequence = "预演 · 待机"
    @Volatile
    private var cachedTitleW: Float = 0f
    @Volatile
    private var cachedMetaText: CharSequence = "0fps · 0ms · 0%"
    @Volatile
    private var cachedMetaW: Float = 0f
    @Volatile
    private var cachedMinimalText: CharSequence = ""
    @Volatile
    private var cachedMinimalW: Float = 0f
    @Volatile
    private var textLayoutDirty: Boolean = true

    // 缓存左上角挖孔/状态栏安全起点，避免 onDraw 每帧构造 Pair 与访问 rootWindowInsets
    private var cachedBadgeX: Float = 12f * dp
    private var cachedBadgeY: Float = 32f * dp

    // 状态栏高度兜底（API < 30 或尚未下发 WindowInsets 时防遮挡状态栏时钟）
    private val fallbackStatusBarHeightPx: Int by lazy {
        val resId = resources.getIdentifier("status_bar_height", "dimen", "android")
        if (resId > 0) resources.getDimensionPixelSize(resId) else (24 * dp).toInt()
    }

    private val staleFadeTrigger = Runnable {
        if (isAttachedToWindow && visibility == VISIBLE) {
            postInvalidateOnAnimation()
        }
    }

    // 预分配 Swiss Editorial 锐利几何绘制对象，杜绝 onDraw 路径上产生临时 GC 压力
    private val casingStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val tileFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val tileBracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val dockFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dockStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val dragSolidPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val dragDashEffect = DashPathEffect(floatArrayOf(9f * dp, 6f * dp), 0f)
    private val arrowFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dirChevronPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val rippleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }
    private val gridLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * dp
        color = Color.argb(64, 255, 255, 255)
    }
    private val gridBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * dp
        color = Color.argb(165, 0, 229, 255)
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = COLOR_BADGE_BG
    }
    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
        color = COLOR_INK
    }
    private val badgeDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dotStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
        color = COLOR_INK
    }
    private val badgeTitlePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_INK
        textSize = 12f * dp
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val badgeMetaPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_INK_MUTED
        textSize = 10f * dp
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
    }
    private val minimalPillPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_INK
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 11.5f, resources.displayMetrics)
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val minimalStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
        strokeCap = Paint.Cap.SQUARE
        strokeJoin = Paint.Join.MITER
    }

    // 预分配 FontMetrics 与几何缓冲，onDraw 零分配
    private val titleFm = Paint.FontMetrics()
    private val metaFm = Paint.FontMetrics()
    private val minimalFm = Paint.FontMetrics()
    private val workRect = RectF()
    private val badgeRect = RectF()
    private val dotRect = RectF()
    private val workPath = Path()

    init {
        setWillNotDraw(false)
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        badgeTitlePaint.getFontMetrics(titleFm)
        badgeMetaPaint.getFontMetrics(metaFm)
        minimalPillPaint.getFontMetrics(minimalFm)
        updateSafeBadgeOrigin(null)
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        updateSafeBadgeOrigin(rootWindowInsets)
    }

    override fun onApplyWindowInsets(insets: WindowInsets): WindowInsets {
        updateSafeBadgeOrigin(insets)
        return super.onApplyWindowInsets(insets)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        updateSafeBadgeOrigin(rootWindowInsets)
        if (w > 1) {
            recomputeEllipsizedTexts(w.toFloat())
        }
    }

    /** 仅在主线程调用：按当前视图宽度一次性完成文本省略与宽度测量，确保 onDraw 动画帧零分配。 */
    private fun recomputeEllipsizedTexts(viewW: Float) {
        if (viewW <= 1f) return
        val cornerPadH = 10f * dp
        val cornerDotSz = 7f * dp
        val cornerDotGap = 7f * dp
        val maxBoxW = min(viewW * 0.42f, 240f * dp).coerceAtLeast(110f * dp)
        val maxTitleW = (maxBoxW - cornerPadH * 2 - cornerDotSz - cornerDotGap).coerceAtLeast(40f * dp)
        val maxMetaW = (maxBoxW - cornerPadH * 2).coerceAtLeast(40f * dp)

        val titleSeq = TextUtils.ellipsize(cachedTitleRaw, badgeTitlePaint, maxTitleW, TextUtils.TruncateAt.END)
        val metaSeq = TextUtils.ellipsize(cachedMetaRaw, badgeMetaPaint, maxMetaW, TextUtils.TruncateAt.END)
        cachedTitleText = titleSeq
        cachedTitleW = badgeTitlePaint.measureText(titleSeq, 0, titleSeq.length)
        cachedMetaText = metaSeq
        cachedMetaW = badgeMetaPaint.measureText(metaSeq, 0, metaSeq.length)

        val minRaw = cachedMinimalRaw
        if (minRaw.isEmpty()) {
            cachedMinimalText = ""
            cachedMinimalW = 0f
        } else {
            val minPadH = 8f * dp
            val minDotSz = 5.5f * dp
            val minDotGap = 6f * dp
            val maxPillW = min(viewW * 0.45f, 180f * dp)
            val maxLabelW = (maxPillW - minPadH * 2 - minDotSz - minDotGap).coerceAtLeast(36f * dp)
            val minSeq = TextUtils.ellipsize(minRaw, minimalPillPaint, maxLabelW, TextUtils.TruncateAt.END)
            cachedMinimalText = minSeq
            cachedMinimalW = minimalPillPaint.measureText(minSeq, 0, minSeq.length)
        }
        textLayoutDirty = false
    }

    /** 更新覆层显示开关与 16:9 网格线开关。 */
    fun setDisplayOptions(overlayEnabled: Boolean, gridEnabled: Boolean) {
        if (showOverlay == overlayEnabled && showGrid == gridEnabled) return
        showOverlay = overlayEnabled
        showGrid = gridEnabled
        if (visibility == VISIBLE) {
            postInvalidateOnAnimation()
        }
    }

    /** 同步主题强调色（lime / orange / cyan）；熔断红线（#EF4444）永不被覆盖，cyan 主题下预演改用信号黄防混淆。 */
    fun setAccent(accentKey: String) {
        val normalized = when (accentKey) {
            "orange", "cyan" -> accentKey
            else -> "lime"
        }
        if (accentKeyCached == normalized) return
        accentKeyCached = normalized
        when (normalized) {
            "orange" -> {
                activeAccentColor = COLOR_ORANGE
                dryRunAccentColor = COLOR_CYAN
            }
            "cyan" -> {
                activeAccentColor = COLOR_CYAN
                dryRunAccentColor = COLOR_DRY_YELLOW
            }
            else -> {
                activeAccentColor = COLOR_LIME
                dryRunAccentColor = COLOR_CYAN
            }
        }
        gridBorderPaint.color = withAlpha(dryRunAccentColor, 165)
        if (visibility == VISIBLE) {
            postInvalidateOnAnimation()
        }
    }

    /** 推送最新的作战幽灵与遥测投影（可在任意线程调用，内部预格式化文本并重置过期淡出定时器）。 */
    fun render(state: CombatHudState) {
        hudState = state
        fadeCallbackFired = false
        if (state.minimalOverlay) {
            cachedMinimalRaw = state.badgeText.trim()
        } else {
            val modeTag = when {
                state.failSafeReason != null -> "熔断"
                state.calibrationPreviewActive -> "校准"
                state.dryRun -> "预演"
                else -> "接管"
            }
            cachedTitleRaw = if (state.failSafeReason != null) {
                "$modeTag · ${state.failSafeReason}"
            } else {
                "$modeTag · ${state.badgeText.ifBlank { "观察中" }}"
            }
            val confPct = (state.confidence.coerceIn(0f, 1f) * 100f).toInt()
            val backend = state.backendTag.trim()
            cachedMetaRaw = if (backend.isNotEmpty()) {
                String.format(
                    Locale.US,
                    "%s · %.0ffps · %.0fms · %d%%",
                    backend,
                    state.fps.coerceAtLeast(0f),
                    state.latencyMs.coerceAtLeast(0f),
                    confPct,
                )
            } else {
                String.format(
                    Locale.US,
                    "%.0ffps · %.0fms · %d%%",
                    state.fps.coerceAtLeast(0f),
                    state.latencyMs.coerceAtLeast(0f),
                    confPct,
                )
            }
        }
        if (Looper.myLooper() == Looper.getMainLooper() && width > 1) {
            recomputeEllipsizedTexts(width.toFloat())
        } else {
            textLayoutDirty = true
        }

        val activeNow = state.active || state.calibrationPreviewActive
        lastUpdateMonoMs = if (activeNow) SystemClock.elapsedRealtime() else 0L

        removeCallbacks(staleFadeTrigger)
        if (activeNow && !state.calibrationPreviewActive) {
            val holdMs = if (state.minimalOverlay) MINIMAL_HOLD_MS else STALE_HOLD_MS
            postDelayed(staleFadeTrigger, holdMs)
        }
        if (visibility == VISIBLE) {
            postInvalidateOnAnimation()
        }
    }

    /** 瞬间抹除全部战术意图几何图形（人工打断、切后台或熔断瞬间调用）。 */
    fun clearIntent() {
        removeCallbacks(staleFadeTrigger)
        hudState = CombatHudState()
        lastUpdateMonoMs = 0L
        fadeCallbackFired = false
        cachedTitleRaw = "预演 · 待机"
        cachedMetaRaw = ""
        cachedMinimalRaw = ""
        cachedTitleText = "预演 · 待机"
        cachedTitleW = 0f
        cachedMetaText = ""
        cachedMetaW = 0f
        cachedMinimalText = ""
        cachedMinimalW = 0f
        textLayoutDirty = true
        if (Looper.myLooper() == Looper.getMainLooper()) {
            invalidate()
        } else if (handler != null) {
            postInvalidate()
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(staleFadeTrigger)
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 1f || h <= 1f) return

        val s = hudState
        // 日常超轻提示路径：无网格、无左上角徽章，仅画 650ms 细涟漪/虚线箭头与紧贴落点的微型标签
        if (s.minimalOverlay) {
            if (!s.active) return
            drawMinimalDailyHint(canvas, w, h, s)
            return
        }

        val isPreview = s.calibrationPreviewActive
        val shouldDraw = (s.active && showOverlay) || isPreview
        if (!shouldDraw) return

        val now = SystemClock.elapsedRealtime()
        val ageMs = if (lastUpdateMonoMs > 0L) (now - lastUpdateMonoMs).coerceAtLeast(0L) else 0L

        // 1400ms 保持、1400–1800ms 线性淡出，防止短暂卡顿残留误导性旧意图（校准预览除外）
        val intentAlphaFactor = when {
            isPreview -> 1f
            ageMs <= STALE_HOLD_MS -> 1f
            ageMs >= STALE_FADE_END_MS -> 0f
            else -> 1f - (ageMs - STALE_HOLD_MS).toFloat() / (STALE_FADE_END_MS - STALE_HOLD_MS).toFloat()
        }

        // 计算 16:9 参考区域：竖屏校准预览时把几何图形映射进居中 16:9 盒内，与参考网格严格对齐
        val targetAspect = 16f / 9f
        val curAspect = w / h
        val gridW: Float
        val gridH: Float
        if (curAspect > targetAspect) {
            gridH = h
            gridW = h * targetAspect
        } else {
            gridW = w
            gridH = w / targetAspect
        }
        val gridLeft = (w - gridW) * 0.5f
        val gridTop = (h - gridH) * 0.5f

        if (showGrid || isPreview) {
            drawReferenceGrid(canvas, gridLeft, gridTop, gridW, gridH)
        }

        val mapLeft = if (isPreview && w < h) gridLeft else 0f
        val mapTop = if (isPreview && w < h) gridTop else 0f
        val mapW = if (isPreview && w < h) gridW else w
        val mapH = if (isPreview && w < h) gridH else h

        val accentColor = when {
            s.failSafeReason != null -> COLOR_DANGER
            s.dryRun -> dryRunAccentColor
            else -> activeAccentColor
        }

        var needsNextFrame = false

        if (intentAlphaFactor > 0.01f) {
            s.dockBox?.let { drawDockBox(canvas, mapLeft, mapTop, mapW, mapH, it, accentColor, intentAlphaFactor) }
            s.tileBox?.let { drawTileBrackets(canvas, mapLeft, mapTop, mapW, mapH, it, accentColor, intentAlphaFactor) }
            s.dragArrow?.let { drawDragArc(canvas, mapLeft, mapTop, mapW, mapH, it, accentColor, s.dryRun, intentAlphaFactor) }
            s.dirVector?.let { drawDirectionChevron(canvas, mapLeft, mapTop, mapW, mapH, it, accentColor, intentAlphaFactor) }
            s.radialTarget?.let {
                drawRadialRipple(canvas, mapLeft, mapTop, mapW, mapH, it, accentColor, intentAlphaFactor, now)
                needsNextFrame = true
            }
            if (!isPreview && ageMs in STALE_HOLD_MS until STALE_FADE_END_MS) {
                needsNextFrame = true
            }
        }

        // 非战斗等待态（编队/选关页）隐藏左上角徽标：避免被 MediaProjection 录屏遮挡 0 号干员卡且与悬浮胶囊重复
        val hideNonBattleBadge = !isPreview &&
            s.failSafeReason == null &&
            s.badgeText.startsWith("等待入战")
        if (!hideNonBattleBadge) {
            drawCornerBadge(canvas, w, accentColor, s.failSafeReason != null)
        }

        if (needsNextFrame) {
            postInvalidateOnAnimation()
        }
    }

    /**
     * 日常自动化超轻落点提示（Swiss Editorial 精密十字准星）：
     * - 外扩张直角括号 + 十字刻线 + 酸橙中心方点（全套 #E6101010 墨黑套壳），
     *   配紧贴落点的纸白墨边短标签，650ms 淡出后回调置 View.GONE，零常驻 GPU 图层。
     */
    private fun drawMinimalDailyHint(canvas: Canvas, w: Float, h: Float, s: CombatHudState) {
        val now = SystemClock.elapsedRealtime()
        val ageMs = if (lastUpdateMonoMs > 0L) (now - lastUpdateMonoMs).coerceAtLeast(0L) else MINIMAL_TOTAL_MS
        if (ageMs >= MINIMAL_TOTAL_MS) {
            if (!fadeCallbackFired) {
                fadeCallbackFired = true
                val expiredTs = s.timestampMs
                // 延迟到 onDraw 返回后通知服务清理过期 HUD 并置 View.GONE，释放全屏 GPU 图层
                post { onFadedOut?.invoke(expiredTs) }
            }
            return
        }

        val alphaFactor = if (ageMs <= MINIMAL_HOLD_MS) {
            1f
        } else {
            1f - (ageMs - MINIMAL_HOLD_MS).toFloat() / MINIMAL_FADE_MS.toFloat()
        }.coerceIn(0f, 1f)
        val progress = (ageMs.toFloat() / MINIMAL_TOTAL_MS.toFloat()).coerceIn(0f, 1f)

        var anchorX = w * 0.5f
        var anchorY = h * 0.85f
        var clearanceAbove = 14f * dp

        val dailyAccent = activeAccentColor
        val target = s.radialTarget
        val drag = s.dragArrow
        when {
            target != null && toRectF(target, 0f, 0f, w, h, workRect) -> {
                val cx = workRect.centerX()
                val cy = workRect.centerY()
                val baseHalf = (min(workRect.width(), workRect.height()) * 0.5f).coerceIn(13f * dp, 22f * dp)
                val expandHalf = baseHalf * (1f + 0.72f * progress)
                val bracketArm = (expandHalf * 0.42f).coerceIn(6f * dp, 12f * dp)
                val bracketAlpha = ((1f - progress * 0.65f) * alphaFactor).coerceIn(0f, 1f)

                // 1. 外扩张四角直角括号（墨黑套壳 + 主题强调色主线）
                val bl = cx - expandHalf
                val bt = cy - expandHalf
                val br = cx + expandHalf
                val bb = cy + expandHalf
                workPath.reset()
                workPath.moveTo(bl, bt + bracketArm); workPath.lineTo(bl, bt); workPath.lineTo(bl + bracketArm, bt)
                workPath.moveTo(br - bracketArm, bt); workPath.lineTo(br, bt); workPath.lineTo(br, bt + bracketArm)
                workPath.moveTo(br, bb - bracketArm); workPath.lineTo(br, bb); workPath.lineTo(br - bracketArm, bb)
                workPath.moveTo(bl + bracketArm, bb); workPath.lineTo(bl, bb); workPath.lineTo(bl, bb - bracketArm)

                casingStrokePaint.strokeWidth = 4.6f * dp
                casingStrokePaint.pathEffect = null
                casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * bracketAlpha).toInt())
                canvas.drawPath(workPath, casingStrokePaint)

                minimalStrokePaint.strokeWidth = 2.2f * dp
                minimalStrokePaint.pathEffect = null
                minimalStrokePaint.color = withAlpha(dailyAccent, (250 * bracketAlpha).toInt())
                canvas.drawPath(workPath, minimalStrokePaint)

                // 2. 内侧 Swiss 十字准星刻线（上/下/左/右四向短刻度）
                val tickInner = 5.5f * dp
                val tickOuter = (baseHalf * 0.68f).coerceAtLeast(10.5f * dp)
                workPath.reset()
                workPath.moveTo(cx, cy - tickOuter); workPath.lineTo(cx, cy - tickInner)
                workPath.moveTo(cx, cy + tickInner); workPath.lineTo(cx, cy + tickOuter)
                workPath.moveTo(cx - tickOuter, cy); workPath.lineTo(cx - tickInner, cy)
                workPath.moveTo(cx + tickInner, cy); workPath.lineTo(cx + tickOuter, cy)

                casingStrokePaint.strokeWidth = 4.2f * dp
                casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
                canvas.drawPath(workPath, casingStrokePaint)

                minimalStrokePaint.strokeWidth = 2f * dp
                minimalStrokePaint.color = withAlpha(dailyAccent, (255 * alphaFactor).toInt())
                canvas.drawPath(workPath, minimalStrokePaint)

                // 3. 中心实心方点（先铺墨黑底框保证亮图对比度）
                val outerHalf = 3.8f * dp
                dotRect.set(cx - outerHalf, cy - outerHalf, cx + outerHalf, cy + outerHalf)
                arrowFillPaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
                canvas.drawRect(dotRect, arrowFillPaint)

                val coreHalf = 2.5f * dp
                dotRect.set(cx - coreHalf, cy - coreHalf, cx + coreHalf, cy + coreHalf)
                arrowFillPaint.color = withAlpha(dailyAccent, (255 * alphaFactor).toInt())
                canvas.drawRect(dotRect, arrowFillPaint)

                anchorX = cx
                anchorY = cy
                clearanceAbove = baseHalf + 14f * dp
            }

            drag != null && isFiniteArrow(drag) -> {
                val x1 = drag.x1.coerceIn(0f, 1f) * w
                val y1 = drag.y1.coerceIn(0f, 1f) * h
                val x2 = drag.x2.coerceIn(0f, 1f) * w
                val y2 = drag.y2.coerceIn(0f, 1f) * h
                if (hypot(x2 - x1, y2 - y1) >= 4f) {
                    workPath.reset()
                    workPath.moveTo(x1, y1)
                    workPath.lineTo(x2, y2)

                    casingStrokePaint.strokeWidth = 4.6f * dp
                    casingStrokePaint.pathEffect = dragDashEffect
                    casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
                    canvas.drawPath(workPath, casingStrokePaint)

                    minimalStrokePaint.strokeWidth = 2.2f * dp
                    minimalStrokePaint.pathEffect = dragDashEffect
                    minimalStrokePaint.color = withAlpha(dailyAccent, (250 * alphaFactor).toInt())
                    canvas.drawPath(workPath, minimalStrokePaint)

                    // 锐利方点起点锚标（墨黑套壳 + 主题强调色核心）
                    val outerHalf = 4.2f * dp
                    dotRect.set(x1 - outerHalf, y1 - outerHalf, x1 + outerHalf, y1 + outerHalf)
                    arrowFillPaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
                    canvas.drawRect(dotRect, arrowFillPaint)

                    val coreHalf = 2.8f * dp
                    dotRect.set(x1 - coreHalf, y1 - coreHalf, x1 + coreHalf, y1 + coreHalf)
                    arrowFillPaint.color = withAlpha(dailyAccent, (255 * alphaFactor).toInt())
                    canvas.drawRect(dotRect, arrowFillPaint)

                    val angle = atan2((y2 - y1).toDouble(), (x2 - x1).toDouble()).toFloat()
                    drawArrowHead(canvas, x2, y2, angle, 10.5f * dp, dailyAccent, alphaFactor)

                    anchorX = (x1 + x2) * 0.5f
                    anchorY = min(y1, y2)
                    clearanceAbove = 14f * dp
                }
            }
        }

        if (textLayoutDirty) {
            recomputeEllipsizedTexts(w)
        }
        val label = cachedMinimalText
        if (label.isNotEmpty()) {
            drawMinimalFloatingPill(canvas, w, h, anchorX, anchorY, clearanceAbove, label, cachedMinimalW, alphaFactor)
        }

        postInvalidateOnAnimation()
    }

    /** 绘制紧贴落点/滑动中点的 Swiss 纸白墨边短标签，自动避开屏幕四边与挖孔区（onDraw 零分配）。 */
    private fun drawMinimalFloatingPill(
        canvas: Canvas,
        viewW: Float,
        viewH: Float,
        anchorX: Float,
        anchorY: Float,
        clearanceAbove: Float,
        ellipsized: CharSequence,
        textW: Float,
        alphaFactor: Float,
    ) {
        val safeL = cachedBadgeX
        val safeT = cachedBadgeY
        val padH = 8f * dp
        val padV = 4.5f * dp
        val dotSz = 5.5f * dp
        val dotGap = 6f * dp

        val textH = minimalFm.bottom - minimalFm.top
        val boxW = textW + dotSz + dotGap + padH * 2
        val boxH = textH + padV * 2

        val minX = maxOf(safeL, 10f * dp)
        val maxX = (viewW - boxW - 10f * dp).coerceAtLeast(minX)
        val left = (anchorX - boxW * 0.5f).coerceIn(minX, maxX)

        val minY = maxOf(safeT, 10f * dp)
        val maxY = (viewH - boxH - 10f * dp).coerceAtLeast(minY)
        val aboveTop = anchorY - clearanceAbove - boxH
        // 若落点贴近屏幕顶部放不下，则自动翻到落点下方
        val top = if (aboveTop >= minY) {
            aboveTop.coerceIn(minY, maxY)
        } else {
            (anchorY + clearanceAbove).coerceIn(minY, maxY)
        }

        badgeRect.set(left, top, left + boxW, top + boxH)
        val corner = 2f * dp

        badgeBgPaint.color = withAlpha(COLOR_BADGE_BG, (245 * alphaFactor).toInt())
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBgPaint)
        badgeBorderPaint.strokeWidth = 1.8f * dp
        badgeBorderPaint.color = withAlpha(COLOR_INK, (250 * alphaFactor).toInt())
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBorderPaint)

        // 左侧主题强调色小方点 + 1dp 墨线描边
        val dotLeft = left + padH
        val dotTop = top + (boxH - dotSz) * 0.5f
        dotRect.set(dotLeft, dotTop, dotLeft + dotSz, dotTop + dotSz)
        badgeDotPaint.color = withAlpha(activeAccentColor, (255 * alphaFactor).toInt())
        canvas.drawRect(dotRect, badgeDotPaint)
        dotStrokePaint.color = withAlpha(COLOR_INK, (245 * alphaFactor).toInt())
        canvas.drawRect(dotRect, dotStrokePaint)

        minimalPillPaint.color = withAlpha(COLOR_INK, (252 * alphaFactor).toInt())
        val baseline = top + padV - minimalFm.top
        canvas.drawText(ellipsized, 0, ellipsized.length, dotLeft + dotSz + dotGap, baseline, minimalPillPaint)
    }

    /** 16:9 战术参考网格（用于校验不同挖孔/全面屏比例下棋盘坐标是否对齐）。 */
    private fun drawReferenceGrid(canvas: Canvas, left: Float, top: Float, gridW: Float, gridH: Float) {
        val right = left + gridW
        val bottom = top + gridH
        canvas.drawRect(left, top, right, bottom, gridBorderPaint)

        val cols = 10
        val rows = 6
        for (c in 1 until cols) {
            val x = left + gridW * c / cols
            canvas.drawLine(x, top, x, bottom, gridLinePaint)
        }
        for (r in 1 until rows) {
            val y = top + gridH * r / rows
            canvas.drawLine(left, y, right, y, gridLinePaint)
        }
    }

    /** 绘制干员部署槽卡片高亮框（2dp 锐利圆角 + 重墨黑套壳）。 */
    private fun drawDockBox(
        canvas: Canvas,
        ox: Float,
        oy: Float,
        w: Float,
        h: Float,
        box: NormRectUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!toRectF(box, ox, oy, w, h, workRect)) return
        val radius = 2f * dp
        dockFillPaint.color = withAlpha(accent, (36 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, dockFillPaint)

        casingStrokePaint.strokeWidth = dockStrokePaint.strokeWidth + 2.4f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, casingStrokePaint)

        dockStrokePaint.color = withAlpha(accent, (245 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, dockStrokePaint)
    }

    /** 绘制目标棋盘格四角直角括号（MITER 锐角 + 重墨黑套壳，亮暗地图均清晰通透）。 */
    private fun drawTileBrackets(
        canvas: Canvas,
        ox: Float,
        oy: Float,
        w: Float,
        h: Float,
        box: NormRectUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!toRectF(box, ox, oy, w, h, workRect)) return
        val l = workRect.left
        val t = workRect.top
        val r = workRect.right
        val b = workRect.bottom
        val arm = min(workRect.width(), workRect.height()) * 0.30f

        tileFillPaint.color = withAlpha(accent, (30 * alphaFactor).toInt())
        canvas.drawRect(workRect, tileFillPaint)

        workPath.reset()
        workPath.moveTo(l, t + arm); workPath.lineTo(l, t); workPath.lineTo(l + arm, t)
        workPath.moveTo(r - arm, t); workPath.lineTo(r, t); workPath.lineTo(r, t + arm)
        workPath.moveTo(r, b - arm); workPath.lineTo(r, b); workPath.lineTo(r - arm, b)
        workPath.moveTo(l + arm, b); workPath.lineTo(l, b); workPath.lineTo(l, b - arm)

        casingStrokePaint.strokeWidth = tileBracketPaint.strokeWidth + 2.4f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        tileBracketPaint.color = withAlpha(accent, (252 * alphaFactor).toInt())
        canvas.drawPath(workPath, tileBracketPaint)
    }

    /** 绘制从干员槽位到目标格的弧形拖拽轨迹（重墨黑套壳 + 预演虚线 / 接管实线 + 方点起标）。 */
    private fun drawDragArc(
        canvas: Canvas,
        ox: Float,
        oy: Float,
        w: Float,
        h: Float,
        arrow: NormArrowUi,
        accent: Int,
        dryRun: Boolean,
        alphaFactor: Float,
    ) {
        if (!isFiniteArrow(arrow)) return
        val x1 = ox + arrow.x1.coerceIn(0f, 1f) * w
        val y1 = oy + arrow.y1.coerceIn(0f, 1f) * h
        val x2 = ox + arrow.x2.coerceIn(0f, 1f) * w
        val y2 = oy + arrow.y2.coerceIn(0f, 1f) * h
        val dist = hypot(x2 - x1, y2 - y1)
        if (dist < 4f) return

        val mx = (x1 + x2) * 0.5f
        val my = (y1 + y2) * 0.5f
        val lift = (dist * 0.14f).coerceIn(12f * dp, 64f * dp)
        val cx = mx
        val cy = (my - lift).coerceAtLeast(oy + 8f * dp)

        workPath.reset()
        workPath.moveTo(x1, y1)
        workPath.quadTo(cx, cy, x2, y2)

        casingStrokePaint.strokeWidth = dragSolidPaint.strokeWidth + 2.4f * dp
        casingStrokePaint.pathEffect = if (dryRun) dragDashEffect else null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        dragSolidPaint.color = withAlpha(accent, (250 * alphaFactor).toInt())
        dragSolidPaint.pathEffect = if (dryRun) dragDashEffect else null
        canvas.drawPath(workPath, dragSolidPaint)

        // 起点方标（墨黑套壳 + 强调色核心）
        val outerHalf = 5f * dp
        dotRect.set(x1 - outerHalf, y1 - outerHalf, x1 + outerHalf, y1 + outerHalf)
        arrowFillPaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawRect(dotRect, arrowFillPaint)

        val coreHalf = 3.5f * dp
        dotRect.set(x1 - coreHalf, y1 - coreHalf, x1 + coreHalf, y1 + coreHalf)
        arrowFillPaint.color = withAlpha(accent, (252 * alphaFactor).toInt())
        canvas.drawRect(dotRect, arrowFillPaint)

        val angle = atan2((y2 - cy).toDouble(), (x2 - cx).toDouble()).toFloat()
        drawArrowHead(canvas, x2, y2, angle, 12f * dp, accent, alphaFactor)
    }

    /** 绘制部署朝向双翼箭头（MITER 尖角 + 重墨黑套壳）。 */
    private fun drawDirectionChevron(
        canvas: Canvas,
        ox: Float,
        oy: Float,
        w: Float,
        h: Float,
        arrow: NormArrowUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!isFiniteArrow(arrow)) return
        val x1 = ox + arrow.x1.coerceIn(0f, 1f) * w
        val y1 = oy + arrow.y1.coerceIn(0f, 1f) * h
        val x2 = ox + arrow.x2.coerceIn(0f, 1f) * w
        val y2 = oy + arrow.y2.coerceIn(0f, 1f) * h
        if (hypot(x2 - x1, y2 - y1) < 4f) return

        val angle = atan2((y2 - y1).toDouble(), (x2 - x1).toDouble())
        val wing = 10.5f * dp
        val spread = 0.58
        val lx = x2 - (wing * cos(angle - spread)).toFloat()
        val ly = y2 - (wing * sin(angle - spread)).toFloat()
        val rx = x2 - (wing * cos(angle + spread)).toFloat()
        val ry = y2 - (wing * sin(angle + spread)).toFloat()

        workPath.reset()
        workPath.moveTo(x1, y1)
        workPath.lineTo(x2, y2)
        workPath.moveTo(lx, ly)
        workPath.lineTo(x2, y2)
        workPath.lineTo(rx, ry)

        casingStrokePaint.strokeWidth = dirChevronPaint.strokeWidth + 2.4f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        dirChevronPaint.color = withAlpha(accent, (252 * alphaFactor).toInt())
        canvas.drawPath(workPath, dirChevronPaint)
    }

    /** 绘制技能/撤退轮盘目标扩张准星环（内外双环均带重墨黑套壳）。 */
    private fun drawRadialRipple(
        canvas: Canvas,
        ox: Float,
        oy: Float,
        w: Float,
        h: Float,
        target: NormRectUi,
        accent: Int,
        alphaFactor: Float,
        nowMonoMs: Long,
    ) {
        if (!toRectF(target, ox, oy, w, h, workRect)) return
        val cx = workRect.centerX()
        val cy = workRect.centerY()
        val baseRadius = (min(workRect.width(), workRect.height()) * 0.5f).coerceAtLeast(14f * dp)

        casingStrokePaint.strokeWidth = rippleStrokePaint.strokeWidth + 2.4f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawCircle(cx, cy, baseRadius, casingStrokePaint)

        rippleStrokePaint.color = withAlpha(accent, (250 * alphaFactor).toInt())
        canvas.drawCircle(cx, cy, baseRadius, rippleStrokePaint)

        val phase = ((nowMonoMs % RIPPLE_PERIOD_MS).toFloat() / RIPPLE_PERIOD_MS.toFloat())
        val rippleRadius = baseRadius * (1f + 0.85f * phase)
        val rippleFactor = (1f - phase) * alphaFactor
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * 0.85f * rippleFactor).toInt())
        canvas.drawCircle(cx, cy, rippleRadius, casingStrokePaint)
        rippleStrokePaint.color = withAlpha(accent, (220f * rippleFactor).toInt().coerceIn(0, 255))
        canvas.drawCircle(cx, cy, rippleRadius, rippleStrokePaint)
    }

    /** 缓存挖孔与状态栏安全内边距到基本类型字段，避免 onDraw 每帧访问 insets 或分配 Pair。 */
    private fun updateSafeBadgeOrigin(insets: WindowInsets?) {
        var insetLeft = 0
        var insetTop = 0
        var statusBarTop = fallbackStatusBarHeightPx
        if (insets != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val sb = insets.getInsetsIgnoringVisibility(WindowInsets.Type.statusBars())
                statusBarTop = sb.top
            } else {
                @Suppress("DEPRECATION")
                statusBarTop = insets.systemWindowInsetTop
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                insets.displayCutout?.let { c ->
                    insetLeft = c.safeInsetLeft
                    insetTop = c.safeInsetTop
                }
            }
        }
        cachedBadgeX = maxOf(insetLeft, 0) + 12f * dp
        cachedBadgeY = maxOf(insetTop, statusBarTop) + 8f * dp
    }

    /** 绘制左上角 Swiss Editorial 纸白墨边遥测徽章（2dp 锐角 + 2dp 墨线 + 等宽极简遥测，onDraw 零分配）。 */
    private fun drawCornerBadge(canvas: Canvas, viewW: Float, accent: Int, isFailSafe: Boolean) {
        if (textLayoutDirty) {
            recomputeEllipsizedTexts(viewW)
        }
        val left = cachedBadgeX
        val top = cachedBadgeY
        val padH = 10f * dp
        val padV = 6.5f * dp
        val dotSz = 7f * dp
        val dotGap = 7f * dp
        val maxBoxW = min(viewW * 0.42f, 240f * dp).coerceAtLeast(110f * dp)

        val titleLine = cachedTitleText
        val metaLine = cachedMetaText
        val titleW = cachedTitleW
        val metaW = cachedMetaW
        val contentW = maxOf(titleW + dotSz + dotGap, metaW)
        val titleH = titleFm.bottom - titleFm.top
        val metaH = metaFm.bottom - metaFm.top
        val lineGap = 2f * dp

        val boxW = (contentW + padH * 2).coerceAtMost(maxBoxW)
        val boxH = titleH + lineGap + metaH + padV * 2

        badgeRect.set(left, top, left + boxW, top + boxH)
        val corner = 2f * dp
        badgeBgPaint.color = COLOR_BADGE_BG
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBgPaint)
        badgeBorderPaint.strokeWidth = 2f * dp
        badgeBorderPaint.color = if (isFailSafe) COLOR_DANGER else COLOR_INK
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBorderPaint)

        val titleBaseline = top + padV - titleFm.top
        val dotLeft = left + padH
        val dotTop = top + padV + (titleH - dotSz) * 0.5f
        dotRect.set(dotLeft, dotTop, dotLeft + dotSz, dotTop + dotSz)
        badgeDotPaint.color = accent
        canvas.drawRect(dotRect, badgeDotPaint)
        dotStrokePaint.color = COLOR_INK
        canvas.drawRect(dotRect, dotStrokePaint)

        canvas.drawText(titleLine, 0, titleLine.length, dotLeft + dotSz + dotGap, titleBaseline, badgeTitlePaint)

        val metaBaseline = top + padV + titleH + lineGap - metaFm.top
        canvas.drawText(metaLine, 0, metaLine.length, left + padH, metaBaseline, badgeMetaPaint)
    }

    private fun drawArrowHead(
        canvas: Canvas,
        tipX: Float,
        tipY: Float,
        angleRad: Float,
        size: Float,
        accent: Int,
        alphaFactor: Float,
    ) {
        val spread = 0.48
        val x1 = tipX - (size * cos(angleRad - spread)).toFloat()
        val y1 = tipY - (size * sin(angleRad - spread)).toFloat()
        val x2 = tipX - (size * cos(angleRad + spread)).toFloat()
        val y2 = tipY - (size * sin(angleRad + spread)).toFloat()
        workPath.reset()
        workPath.moveTo(tipX, tipY)
        workPath.lineTo(x1, y1)
        workPath.lineTo(x2, y2)
        workPath.close()

        casingStrokePaint.strokeWidth = 2.6f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (CASING_ALPHA * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        arrowFillPaint.color = withAlpha(accent, (252 * alphaFactor).toInt())
        canvas.drawPath(workPath, arrowFillPaint)
    }

    private fun toRectF(box: NormRectUi, ox: Float, oy: Float, w: Float, h: Float, out: RectF): Boolean {
        if (!box.x0.isFinite() || !box.y0.isFinite() || !box.x1.isFinite() || !box.y1.isFinite()) {
            return false
        }
        val l = ox + box.x0.coerceIn(0f, 1f) * w
        val t = oy + box.y0.coerceIn(0f, 1f) * h
        val r = ox + box.x1.coerceIn(0f, 1f) * w
        val b = oy + box.y1.coerceIn(0f, 1f) * h
        if (r <= l + 1f || b <= t + 1f) return false
        out.set(l, t, r, b)
        return true
    }

    private fun isFiniteArrow(a: NormArrowUi): Boolean =
        a.x1.isFinite() && a.y1.isFinite() && a.x2.isFinite() && a.y2.isFinite()

    private fun withAlpha(color: Int, alpha: Int): Int =
        Color.argb(alpha.coerceIn(0, 255), Color.red(color), Color.green(color), Color.blue(color))

    companion object {
        private const val STALE_HOLD_MS = 1_400L
        private const val STALE_FADE_END_MS = 1_800L
        private const val MINIMAL_HOLD_MS = 380L
        private const val MINIMAL_FADE_MS = 270L
        private const val MINIMAL_TOTAL_MS = MINIMAL_HOLD_MS + MINIMAL_FADE_MS
        private const val RIPPLE_PERIOD_MS = 900L

        private const val CASING_ALPHA = 230                     // 0xE6 → #E6101010 重墨套壳

        private val COLOR_LIME = Color.rgb(204, 255, 0)          // #CCFF00 酸橙（默认）
        private val COLOR_ORANGE = Color.rgb(255, 77, 0)         // #FF4D00 国际橙
        private val COLOR_CYAN = Color.rgb(0, 229, 255)          // #00E5FF 电青
        private val COLOR_DRY_YELLOW = Color.rgb(255, 230, 0)    // #FFE600 cyan 主题下的预演区分色
        private val COLOR_DANGER = Color.rgb(239, 68, 68)        // #EF4444 熔断深红硬锁
        private val COLOR_CASING = Color.rgb(16, 16, 16)         // #101010 墨黑套壳基色
        private val COLOR_BADGE_BG = Color.argb(245, 250, 249, 245) // #F5FAF9F5 纸白徽章底
        private val COLOR_INK = Color.rgb(16, 16, 16)            // #101010 墨黑正文/硬边
        private val COLOR_INK_MUTED = Color.rgb(88, 87, 82)      // #585752 副标等宽灰
    }
}

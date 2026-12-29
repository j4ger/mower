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
 * 实时作战战术幽灵覆层（纯原生硬件加速 Canvas View）。
 *
 * 为什么采用深色半透明磨砂徽章 + 深色外描边套壳（Outer Casing）：
 * - 明日方舟同时存在高亮度雪原/沙漠与极暗深海地图，单色亮线在亮图上易丢对比度；
 *   所有括号、拖拽弧线、朝向箭与轮盘环先画 `+2dp` 深色套壳再叠主色，可稳定维持 >7:1 对比度；
 * - 所有 `Paint`/`Path`/`RectF`/`FontMetrics` 均预分配，徽章文案在 `render()` 中预格式化缓存，
 *   并在 `STALE_HOLD_MS` 调度单次延迟触发器驱动真实 1800ms 过期淡出，空闲期零 CPU/零堆分配。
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
    private var lastUpdateMonoMs: Long = 0L

    /** 超轻日常提示淡出完毕后的回调（通知无障碍服务立刻置 View.GONE，零常驻 GPU 图层）。 */
    var onFadedOut: (() -> Unit)? = null

    private var fadeCallbackFired: Boolean = false

    // 预格式化徽章文本缓存（仅在 render() 变更时更新，onDraw 零 String.format 分配）
    @Volatile
    private var cachedTitleRaw: String = "预演 · 待机"
    @Volatile
    private var cachedMetaRaw: String = "演示模式 · 0.0fps · 0ms · T1 · 0%"
    @Volatile
    private var cachedMinimalLabel: String = ""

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

    // 预分配绘制对象，杜绝 onDraw 路径上产生临时 GC 压力
    private val casingStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val tileFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val tileBracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * dp
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val dockFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dockStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
    }
    private val dragSolidPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val dragDashEffect = DashPathEffect(floatArrayOf(9f * dp, 6f * dp), 0f)
    private val arrowFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dirChevronPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * dp
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val rippleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
    }
    private val gridLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * dp
        color = Color.argb(64, 255, 255, 255)
    }
    private val gridBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * dp
        color = Color.argb(135, 56, 189, 248)
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = COLOR_BADGE_BG
    }
    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.1f * dp
        color = COLOR_BADGE_BORDER
    }
    private val badgeDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val badgeTitlePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_TEXT_PRIMARY
        textSize = 12.5f * dp
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }
    private val badgeMetaPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_TEXT_SECONDARY
        textSize = 10.5f * dp
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
    }
    private val minimalPillPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_TEXT_PRIMARY
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 11f, resources.displayMetrics)
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }
    private val minimalStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * dp
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    // 预分配 FontMetrics 与几何缓冲，onDraw 零分配
    private val titleFm = Paint.FontMetrics()
    private val metaFm = Paint.FontMetrics()
    private val minimalFm = Paint.FontMetrics()
    private val workRect = RectF()
    private val badgeRect = RectF()
    private val workPath = Path()

    init {
        setWillNotDraw(false)
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        badgeTitlePaint.getFontMetrics(titleFm)
        badgeMetaPaint.getFontMetrics(metaFm)
        minimalPillPaint.getFontMetrics(minimalFm)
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

    /** 推送最新的作战幽灵与遥测投影（可在任意线程调用，内部预格式化文本并重置过期淡出定时器）。 */
    fun render(state: CombatHudState) {
        hudState = state
        fadeCallbackFired = false
        if (state.minimalOverlay) {
            cachedMinimalLabel = state.badgeText.trim()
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
            cachedMetaRaw = String.format(
                Locale.US,
                "%s · %.1ffps · %.0fms · T%d · %d%%",
                state.backendTag.ifBlank { "演示" },
                state.fps.coerceAtLeast(0f),
                state.latencyMs.coerceAtLeast(0f),
                state.trialIdx.coerceAtLeast(1),
                confPct,
            )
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
        cachedMinimalLabel = ""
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
            s.dryRun -> COLOR_DRY_RUN
            else -> COLOR_TAKEOVER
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

        drawCornerBadge(canvas, w, accentColor)

        if (needsNextFrame) {
            postInvalidateOnAnimation()
        }
    }

    /**
     * 日常自动化超轻落点提示：
     * 仅绘制 2dp 翡翠绿细涟漪/虚线箭头 + 紧贴落点上方的微型深色磨砂胶囊，650ms 淡出后回调隐藏整层 View。
     */
    private fun drawMinimalDailyHint(canvas: Canvas, w: Float, h: Float, s: CombatHudState) {
        val now = SystemClock.elapsedRealtime()
        val ageMs = if (lastUpdateMonoMs > 0L) (now - lastUpdateMonoMs).coerceAtLeast(0L) else MINIMAL_TOTAL_MS
        if (ageMs >= MINIMAL_TOTAL_MS) {
            if (!fadeCallbackFired) {
                fadeCallbackFired = true
                // 延迟到 onDraw 返回后通知服务置 View.GONE，释放全屏 GPU 图层
                post { onFadedOut?.invoke() }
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

        val target = s.radialTarget
        val drag = s.dragArrow
        when {
            target != null && toRectF(target, 0f, 0f, w, h, workRect) -> {
                val cx = workRect.centerX()
                val cy = workRect.centerY()
                val baseR = (min(workRect.width(), workRect.height()) * 0.5f).coerceIn(13f * dp, 22f * dp)
                val expandR = baseR * (1f + 1.15f * progress)
                val ringAlpha = ((1f - progress * 0.72f) * alphaFactor).coerceIn(0f, 1f)

                // 外扩张细涟漪环 + 轻套壳描边
                casingStrokePaint.strokeWidth = 3.8f * dp
                casingStrokePaint.pathEffect = null
                casingStrokePaint.color = withAlpha(COLOR_CASING, (115 * ringAlpha).toInt())
                canvas.drawCircle(cx, cy, expandR, casingStrokePaint)

                minimalStrokePaint.pathEffect = null
                minimalStrokePaint.color = withAlpha(COLOR_DAILY_EMERALD, (230 * ringAlpha).toInt())
                canvas.drawCircle(cx, cy, expandR, minimalStrokePaint)

                // 核心落点细环 + 微圆点
                casingStrokePaint.strokeWidth = 3.6f * dp
                casingStrokePaint.color = withAlpha(COLOR_CASING, (130 * alphaFactor).toInt())
                canvas.drawCircle(cx, cy, baseR * 0.55f, casingStrokePaint)

                minimalStrokePaint.color = withAlpha(COLOR_DAILY_EMERALD, (245 * alphaFactor).toInt())
                canvas.drawCircle(cx, cy, baseR * 0.55f, minimalStrokePaint)

                arrowFillPaint.color = withAlpha(COLOR_DAILY_EMERALD, (245 * alphaFactor).toInt())
                canvas.drawCircle(cx, cy, 3f * dp, arrowFillPaint)

                anchorX = cx
                anchorY = cy
                clearanceAbove = baseR + 12f * dp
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

                    casingStrokePaint.strokeWidth = 4f * dp
                    casingStrokePaint.pathEffect = dragDashEffect
                    casingStrokePaint.color = withAlpha(COLOR_CASING, (135 * alphaFactor).toInt())
                    canvas.drawPath(workPath, casingStrokePaint)

                    minimalStrokePaint.pathEffect = dragDashEffect
                    minimalStrokePaint.color = withAlpha(COLOR_DAILY_EMERALD, (240 * alphaFactor).toInt())
                    canvas.drawPath(workPath, minimalStrokePaint)

                    arrowFillPaint.color = withAlpha(COLOR_DAILY_EMERALD, (240 * alphaFactor).toInt())
                    canvas.drawCircle(x1, y1, 3.2f * dp, arrowFillPaint)

                    val angle = atan2((y2 - y1).toDouble(), (x2 - x1).toDouble()).toFloat()
                    drawArrowHead(canvas, x2, y2, angle, 9.5f * dp, COLOR_DAILY_EMERALD, alphaFactor)

                    anchorX = (x1 + x2) * 0.5f
                    anchorY = min(y1, y2)
                    clearanceAbove = 14f * dp
                }
            }
        }

        val label = cachedMinimalLabel
        if (label.isNotEmpty()) {
            drawMinimalFloatingPill(canvas, w, h, anchorX, anchorY, clearanceAbove, label, alphaFactor)
        }

        postInvalidateOnAnimation()
    }

    /** 绘制紧贴落点/滑动中点的小巧微型胶囊，自动避开屏幕四边与挖孔区。 */
    private fun drawMinimalFloatingPill(
        canvas: Canvas,
        viewW: Float,
        viewH: Float,
        anchorX: Float,
        anchorY: Float,
        clearanceAbove: Float,
        rawText: String,
        alphaFactor: Float,
    ) {
        val (safeL, safeT) = safeBadgeOrigin()
        val padH = 9f * dp
        val padV = 4.5f * dp
        val maxPillW = min(viewW * 0.45f, 180f * dp)
        val ellipsized = TextUtils.ellipsize(
            rawText,
            minimalPillPaint,
            (maxPillW - padH * 2).coerceAtLeast(36f * dp),
            TextUtils.TruncateAt.END,
        ).toString()

        val textW = minimalPillPaint.measureText(ellipsized)
        val textH = minimalFm.bottom - minimalFm.top
        val boxW = textW + padH * 2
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
        val radius = boxH * 0.5f

        badgeBgPaint.color = withAlpha(COLOR_BADGE_BG, (224 * alphaFactor).toInt())
        canvas.drawRoundRect(badgeRect, radius, radius, badgeBgPaint)
        badgeBorderPaint.color = withAlpha(COLOR_DAILY_EMERALD, (165 * alphaFactor).toInt())
        canvas.drawRoundRect(badgeRect, radius, radius, badgeBorderPaint)

        minimalPillPaint.color = withAlpha(COLOR_TEXT_PRIMARY, (248 * alphaFactor).toInt())
        val baseline = top + padV - minimalFm.top
        canvas.drawText(ellipsized, left + padH, baseline, minimalPillPaint)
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

    /** 绘制干员部署槽卡片高亮框（带深色外描边套壳）。 */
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
        val radius = 8f * dp
        dockFillPaint.color = withAlpha(accent, (38 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, dockFillPaint)

        casingStrokePaint.strokeWidth = dockStrokePaint.strokeWidth + 2f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, casingStrokePaint)

        dockStrokePaint.color = withAlpha(accent, (235 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, dockStrokePaint)
    }

    /** 绘制目标棋盘格四角战术括号（带深色套壳，亮暗地图均清晰通透）。 */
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

        tileFillPaint.color = withAlpha(accent, (32 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, 4f * dp, 4f * dp, tileFillPaint)

        workPath.reset()
        workPath.moveTo(l, t + arm); workPath.lineTo(l, t); workPath.lineTo(l + arm, t)
        workPath.moveTo(r - arm, t); workPath.lineTo(r, t); workPath.lineTo(r, t + arm)
        workPath.moveTo(r, b - arm); workPath.lineTo(r, b); workPath.lineTo(r - arm, b)
        workPath.moveTo(l + arm, b); workPath.lineTo(l, b); workPath.lineTo(l, b - arm)

        casingStrokePaint.strokeWidth = tileBracketPaint.strokeWidth + 2f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        tileBracketPaint.color = withAlpha(accent, (245 * alphaFactor).toInt())
        canvas.drawPath(workPath, tileBracketPaint)
    }

    /** 绘制从干员槽位到目标格的弧形拖拽轨迹（深色外描边套壳 + 预演虚线 / 接管实线）。 */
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

        casingStrokePaint.strokeWidth = dragSolidPaint.strokeWidth + 2.2f * dp
        casingStrokePaint.pathEffect = if (dryRun) dragDashEffect else null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        dragSolidPaint.color = withAlpha(accent, (240 * alphaFactor).toInt())
        dragSolidPaint.pathEffect = if (dryRun) dragDashEffect else null
        canvas.drawPath(workPath, dragSolidPaint)

        arrowFillPaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawCircle(x1, y1, 5.5f * dp, arrowFillPaint)
        arrowFillPaint.color = withAlpha(accent, (245 * alphaFactor).toInt())
        canvas.drawCircle(x1, y1, 4f * dp, arrowFillPaint)

        val angle = atan2((y2 - cy).toDouble(), (x2 - cx).toDouble()).toFloat()
        drawArrowHead(canvas, x2, y2, angle, 11.5f * dp, accent, alphaFactor)
    }

    /** 绘制部署朝向双翼箭头（Chevron Vector + 深色套壳）。 */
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

        casingStrokePaint.strokeWidth = dirChevronPaint.strokeWidth + 2f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        dirChevronPaint.color = withAlpha(accent, (248 * alphaFactor).toInt())
        canvas.drawPath(workPath, dirChevronPaint)
    }

    /** 绘制技能/撤退轮盘目标扩张涟漪（带深色套壳）。 */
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

        casingStrokePaint.strokeWidth = rippleStrokePaint.strokeWidth + 2f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (140 * alphaFactor).toInt())
        canvas.drawCircle(cx, cy, baseRadius, casingStrokePaint)

        rippleStrokePaint.color = withAlpha(accent, (240 * alphaFactor).toInt())
        canvas.drawCircle(cx, cy, baseRadius, rippleStrokePaint)

        val phase = ((nowMonoMs % RIPPLE_PERIOD_MS).toFloat() / RIPPLE_PERIOD_MS.toFloat())
        val rippleRadius = baseRadius * (1f + 0.85f * phase)
        val rippleAlpha = ((1f - phase) * 200f * alphaFactor).toInt().coerceIn(0, 255)
        rippleStrokePaint.color = withAlpha(accent, rippleAlpha)
        canvas.drawCircle(cx, cy, rippleRadius, rippleStrokePaint)
    }

    /** 读取挖孔与状态栏安全内边距，避免左上角徽章遮挡前置挖孔摄像头或状态栏时钟。 */
    private fun safeBadgeOrigin(): Pair<Float, Float> {
        var insetLeft = 0
        var insetTop = 0
        var statusBarTop = fallbackStatusBarHeightPx
        val insets = rootWindowInsets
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
        val left = maxOf(insetLeft, 0) + 12f * dp
        val top = maxOf(insetTop, statusBarTop) + 8f * dp
        return left to top
    }

    /** 绘制左上角深色磨砂遥测微徽章（高对比度，自适应挖孔与最大宽度省略）。 */
    private fun drawCornerBadge(canvas: Canvas, viewW: Float, accent: Int) {
        val (left, top) = safeBadgeOrigin()
        val padH = 11f * dp
        val padV = 7f * dp
        val dotRadius = 4f * dp
        val dotGap = 7f * dp
        val maxBoxW = min(viewW * 0.42f, 260f * dp).coerceAtLeast(110f * dp)
        val maxTitleW = (maxBoxW - padH * 2 - dotRadius * 2 - dotGap).coerceAtLeast(40f * dp)
        val maxMetaW = (maxBoxW - padH * 2).coerceAtLeast(40f * dp)

        val titleLine = TextUtils.ellipsize(cachedTitleRaw, badgeTitlePaint, maxTitleW, TextUtils.TruncateAt.END).toString()
        val metaLine = TextUtils.ellipsize(cachedMetaRaw, badgeMetaPaint, maxMetaW, TextUtils.TruncateAt.END).toString()

        val titleW = badgeTitlePaint.measureText(titleLine)
        val metaW = badgeMetaPaint.measureText(metaLine)
        val contentW = maxOf(titleW + dotRadius * 2 + dotGap, metaW)
        val titleH = titleFm.bottom - titleFm.top
        val metaH = metaFm.bottom - metaFm.top
        val lineGap = 2f * dp

        val boxW = (contentW + padH * 2).coerceAtMost(maxBoxW)
        val boxH = titleH + lineGap + metaH + padV * 2

        badgeRect.set(left, top, left + boxW, top + boxH)
        val corner = 12f * dp
        badgeBgPaint.color = COLOR_BADGE_BG
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBgPaint)
        badgeBorderPaint.color = withAlpha(accent, 140)
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBorderPaint)

        val titleBaseline = top + padV - titleFm.top
        val dotCx = left + padH + dotRadius
        val dotCy = top + padV + titleH * 0.5f
        badgeDotPaint.color = accent
        canvas.drawCircle(dotCx, dotCy, dotRadius, badgeDotPaint)
        canvas.drawText(titleLine, dotCx + dotRadius + dotGap, titleBaseline, badgeTitlePaint)

        val metaBaseline = top + padV + titleH + lineGap - metaFm.top
        canvas.drawText(metaLine, left + padH, metaBaseline, badgeMetaPaint)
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

        casingStrokePaint.strokeWidth = 2f * dp
        casingStrokePaint.pathEffect = null
        casingStrokePaint.color = withAlpha(COLOR_CASING, (150 * alphaFactor).toInt())
        canvas.drawPath(workPath, casingStrokePaint)

        arrowFillPaint.color = withAlpha(accent, (245 * alphaFactor).toInt())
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

        private val COLOR_DRY_RUN = Color.rgb(56, 189, 248)
        private val COLOR_TAKEOVER = Color.rgb(52, 211, 153)
        private val COLOR_DAILY_EMERALD = Color.rgb(16, 185, 129)
        private val COLOR_DANGER = Color.rgb(248, 113, 113)
        private val COLOR_CASING = Color.rgb(10, 16, 24)
        private val COLOR_BADGE_BG = Color.argb(230, 17, 24, 32)
        private val COLOR_BADGE_BORDER = Color.argb(90, 203, 213, 225)
        private val COLOR_TEXT_PRIMARY = Color.rgb(241, 245, 249)
        private val COLOR_TEXT_SECONDARY = Color.rgb(203, 213, 225)
    }
}

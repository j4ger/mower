package dev.j4ger.mower.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Looper
import android.os.SystemClock
import android.view.View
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
 * 为什么不用 Jetpack Compose 渲染全屏幽灵覆层：
 * - 无障碍服务中的全屏悬浮层仅做只读几何投影，不承接任何触摸事件；
 * - 原生 `View.onDraw` 零重组开销、无额外 LifecycleOwner/SavedStateRegistry 胶水，
 *   所有 `Paint`/`Path`/`RectF` 均在构造期预分配，4fps 更新与涟漪动画期间零堆分配。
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

    // 预分配绘制对象，杜绝 onDraw 路径上产生临时 GC 压力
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
    private val dragGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f * dp
        strokeCap = Paint.Cap.ROUND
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
        color = Color.argb(115, 56, 189, 248)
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
    private val badgeTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_TEXT_PRIMARY
        textSize = 12.5f * dp
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }
    private val badgeMetaPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = COLOR_TEXT_SECONDARY
        textSize = 10.5f * dp
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
    }

    private val workRect = RectF()
    private val badgeRect = RectF()
    private val workPath = Path()

    init {
        setWillNotDraw(false)
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    /** 更新覆层显示开关与 16:9 网格线开关。 */
    fun setDisplayOptions(overlayEnabled: Boolean, gridEnabled: Boolean) {
        if (showOverlay == overlayEnabled && showGrid == gridEnabled) return
        showOverlay = overlayEnabled
        showGrid = gridEnabled
        postInvalidateOnAnimation()
    }

    /** 推送最新的作战幽灵与遥测投影（可在任意线程调用，内部自动安全刷新）。 */
    fun render(state: CombatHudState) {
        hudState = state
        lastUpdateMonoMs = if (state.active || state.calibrationPreviewActive) {
            SystemClock.elapsedRealtime()
        } else {
            0L
        }
        postInvalidateOnAnimation()
    }

    /** 瞬间抹除全部战术意图几何图形（人工打断、切后台或熔断瞬间调用）。 */
    fun clearIntent() {
        hudState = CombatHudState()
        lastUpdateMonoMs = 0L
        if (Looper.myLooper() == Looper.getMainLooper()) {
            invalidate()
        } else if (handler != null) {
            postInvalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 1f || h <= 1f) return

        val s = hudState
        val isPreview = s.calibrationPreviewActive
        val shouldDraw = (s.active && showOverlay) || isPreview
        if (!shouldDraw) return

        val now = SystemClock.elapsedRealtime()
        val ageMs = if (lastUpdateMonoMs > 0L) (now - lastUpdateMonoMs).coerceAtLeast(0L) else 0L

        // 1800ms 过期自动淡出，防止捕获短暂中断时残留误导性旧意图（校准预览除外）
        val intentAlphaFactor = when {
            isPreview -> 1f
            ageMs <= STALE_HOLD_MS -> 1f
            ageMs >= STALE_FADE_END_MS -> 0f
            else -> 1f - (ageMs - STALE_HOLD_MS).toFloat() / (STALE_FADE_END_MS - STALE_HOLD_MS).toFloat()
        }

        if (showGrid || isPreview) {
            drawReferenceGrid(canvas, w, h)
        }

        val accentColor = when {
            s.failSafeReason != null -> COLOR_DANGER
            s.dryRun -> COLOR_DRY_RUN
            else -> COLOR_TAKEOVER
        }

        var needsNextFrame = false

        if (intentAlphaFactor > 0.01f) {
            s.dockBox?.let { drawDockBox(canvas, w, h, it, accentColor, intentAlphaFactor) }
            s.tileBox?.let { drawTileBrackets(canvas, w, h, it, accentColor, intentAlphaFactor) }
            s.dragArrow?.let { drawDragArc(canvas, w, h, it, accentColor, s.dryRun, intentAlphaFactor) }
            s.dirVector?.let { drawDirectionChevron(canvas, w, h, it, accentColor, intentAlphaFactor) }
            s.radialTarget?.let {
                drawRadialRipple(canvas, w, h, it, accentColor, intentAlphaFactor, now)
                needsNextFrame = true
            }
            if (!isPreview && ageMs in STALE_HOLD_MS until STALE_FADE_END_MS) {
                needsNextFrame = true
            }
        }

        // 左上角磨砂白遥测微徽章始终保持清晰，便于随时确认预演/接管与 FPS 状态
        drawCornerBadge(canvas, s, accentColor)

        if (needsNextFrame) {
            postInvalidateOnAnimation()
        }
    }

    /** 16:9 战术参考网格（用于校验不同挖孔/全面屏比例下棋盘坐标是否对齐）。 */
    private fun drawReferenceGrid(canvas: Canvas, w: Float, h: Float) {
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
        val left = (w - gridW) * 0.5f
        val top = (h - gridH) * 0.5f
        val right = left + gridW
        val bottom = top + gridH

        // 外框标记 16:9 安全参考视口
        canvas.drawRect(left, top, right, bottom, gridBorderPaint)

        // 10 列 × 6 行轻线参考网格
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

    /** 绘制干员部署槽卡片高亮框。 */
    private fun drawDockBox(
        canvas: Canvas,
        w: Float,
        h: Float,
        box: NormRectUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!toRectF(box, w, h, workRect)) return
        val radius = 8f * dp
        dockFillPaint.color = withAlpha(accent, (36 * alphaFactor).toInt())
        dockStrokePaint.color = withAlpha(accent, (220 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, radius, radius, dockFillPaint)
        canvas.drawRoundRect(workRect, radius, radius, dockStrokePaint)
    }

    /** 绘制目标棋盘格四角战术括号（干净通透，不遮挡地面敌方单位）。 */
    private fun drawTileBrackets(
        canvas: Canvas,
        w: Float,
        h: Float,
        box: NormRectUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!toRectF(box, w, h, workRect)) return
        val l = workRect.left
        val t = workRect.top
        val r = workRect.right
        val b = workRect.bottom
        val arm = min(workRect.width(), workRect.height()) * 0.30f

        tileFillPaint.color = withAlpha(accent, (30 * alphaFactor).toInt())
        canvas.drawRoundRect(workRect, 4f * dp, 4f * dp, tileFillPaint)

        tileBracketPaint.color = withAlpha(accent, (240 * alphaFactor).toInt())
        workPath.reset()
        // 左上角
        workPath.moveTo(l, t + arm)
        workPath.lineTo(l, t)
        workPath.lineTo(l + arm, t)
        // 右上角
        workPath.moveTo(r - arm, t)
        workPath.lineTo(r, t)
        workPath.lineTo(r, t + arm)
        // 右下角
        workPath.moveTo(r, b - arm)
        workPath.lineTo(r, b)
        workPath.lineTo(r - arm, b)
        // 左下角
        workPath.moveTo(l + arm, b)
        workPath.lineTo(l, b)
        workPath.lineTo(l, b - arm)
        canvas.drawPath(workPath, tileBracketPaint)
    }

    /** 绘制从干员槽位到目标格的弧形拖拽轨迹（预演虚线 / 接管实线）。 */
    private fun drawDragArc(
        canvas: Canvas,
        w: Float,
        h: Float,
        arrow: NormArrowUi,
        accent: Int,
        dryRun: Boolean,
        alphaFactor: Float,
    ) {
        if (!isFiniteArrow(arrow)) return
        val x1 = arrow.x1.coerceIn(0f, 1f) * w
        val y1 = arrow.y1.coerceIn(0f, 1f) * h
        val x2 = arrow.x2.coerceIn(0f, 1f) * w
        val y2 = arrow.y2.coerceIn(0f, 1f) * h
        val dist = hypot(x2 - x1, y2 - y1)
        if (dist < 4f) return

        // 控制点沿中垂线微拱，视觉上区分拖拽路径与直线方向矢量
        val mx = (x1 + x2) * 0.5f
        val my = (y1 + y2) * 0.5f
        val lift = (dist * 0.14f).coerceIn(12f * dp, 64f * dp)
        val cx = mx
        val cy = (my - lift).coerceAtLeast(8f * dp)

        workPath.reset()
        workPath.moveTo(x1, y1)
        workPath.quadTo(cx, cy, x2, y2)

        dragGlowPaint.color = withAlpha(accent, (48 * alphaFactor).toInt())
        canvas.drawPath(workPath, dragGlowPaint)

        dragSolidPaint.color = withAlpha(accent, (235 * alphaFactor).toInt())
        dragSolidPaint.pathEffect = if (dryRun) dragDashEffect else null
        canvas.drawPath(workPath, dragSolidPaint)

        // 起点圆点 + 终点实心箭头
        arrowFillPaint.color = withAlpha(accent, (235 * alphaFactor).toInt())
        canvas.drawCircle(x1, y1, 4f * dp, arrowFillPaint)

        val angle = atan2((y2 - cy).toDouble(), (x2 - cx).toDouble()).toFloat()
        drawArrowHead(canvas, x2, y2, angle, 11f * dp, arrowFillPaint)
    }

    /** 绘制部署朝向双翼箭头（Chevron Vector）。 */
    private fun drawDirectionChevron(
        canvas: Canvas,
        w: Float,
        h: Float,
        arrow: NormArrowUi,
        accent: Int,
        alphaFactor: Float,
    ) {
        if (!isFiniteArrow(arrow)) return
        val x1 = arrow.x1.coerceIn(0f, 1f) * w
        val y1 = arrow.y1.coerceIn(0f, 1f) * h
        val x2 = arrow.x2.coerceIn(0f, 1f) * w
        val y2 = arrow.y2.coerceIn(0f, 1f) * h
        if (hypot(x2 - x1, y2 - y1) < 4f) return

        val color = withAlpha(accent, (245 * alphaFactor).toInt())
        dirChevronPaint.color = color
        canvas.drawLine(x1, y1, x2, y2, dirChevronPaint)

        val angle = atan2((y2 - y1).toDouble(), (x2 - x1).toDouble())
        val wing = 10f * dp
        val spread = 0.58 // ~33°
        val lx = x2 - (wing * cos(angle - spread)).toFloat()
        val ly = y2 - (wing * sin(angle - spread)).toFloat()
        val rx = x2 - (wing * cos(angle + spread)).toFloat()
        val ry = y2 - (wing * sin(angle + spread)).toFloat()
        workPath.reset()
        workPath.moveTo(lx, ly)
        workPath.lineTo(x2, y2)
        workPath.lineTo(rx, ry)
        canvas.drawPath(workPath, dirChevronPaint)
    }

    /** 绘制技能/撤退轮盘目标扩张涟漪。 */
    private fun drawRadialRipple(
        canvas: Canvas,
        w: Float,
        h: Float,
        target: NormRectUi,
        accent: Int,
        alphaFactor: Float,
        nowMonoMs: Long,
    ) {
        if (!toRectF(target, w, h, workRect)) return
        val cx = workRect.centerX()
        val cy = workRect.centerY()
        val baseRadius = (min(workRect.width(), workRect.height()) * 0.5f).coerceAtLeast(14f * dp)

        // 中心实圈
        rippleStrokePaint.color = withAlpha(accent, (235 * alphaFactor).toInt())
        canvas.drawCircle(cx, cy, baseRadius, rippleStrokePaint)

        // 周期扩张涟漪圈（900ms 一个周期）
        val phase = ((nowMonoMs % RIPPLE_PERIOD_MS).toFloat() / RIPPLE_PERIOD_MS.toFloat())
        val rippleRadius = baseRadius * (1f + 0.85f * phase)
        val rippleAlpha = ((1f - phase) * 200f * alphaFactor).toInt().coerceIn(0, 255)
        rippleStrokePaint.color = withAlpha(accent, rippleAlpha)
        canvas.drawCircle(cx, cy, rippleRadius, rippleStrokePaint)
    }

    /** 绘制左上角磨砂白遥测微徽章（明快 Material You 风格，兼容亮/暗战场画面）。 */
    private fun drawCornerBadge(canvas: Canvas, s: CombatHudState, accent: Int) {
        val modeTag = when {
            s.failSafeReason != null -> "熔断"
            s.calibrationPreviewActive -> "校准"
            s.dryRun -> "预演"
            else -> "接管"
        }
        val titleLine = if (s.failSafeReason != null) {
            "$modeTag · ${s.failSafeReason}"
        } else {
            "$modeTag · ${s.badgeText.ifBlank { "观察中" }}"
        }
        val confPct = (s.confidence.coerceIn(0f, 1f) * 100f).toInt()
        val metaLine = String.format(
            Locale.US,
            "%s · %.1ffps · %.0fms · T%d · %d%%",
            s.backendTag.ifBlank { "演示" },
            s.fps.coerceAtLeast(0f),
            s.latencyMs.coerceAtLeast(0f),
            s.trialIdx.coerceAtLeast(1),
            confPct,
        )

        val padH = 11f * dp
        val padV = 7f * dp
        val dotRadius = 4f * dp
        val dotGap = 7f * dp
        val titleW = badgeTitlePaint.measureText(titleLine)
        val metaW = badgeMetaPaint.measureText(metaLine)
        val contentW = maxOf(titleW + dotRadius * 2 + dotGap, metaW)
        val titleH = badgeTitlePaint.fontMetrics.run { bottom - top }
        val metaH = badgeMetaPaint.fontMetrics.run { bottom - top }
        val lineGap = 2f * dp

        val left = 16f * dp
        val top = 14f * dp
        val boxW = contentW + padH * 2
        val boxH = titleH + lineGap + metaH + padV * 2

        badgeRect.set(left, top, left + boxW, top + boxH)
        val corner = 12f * dp
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBgPaint)
        badgeBorderPaint.color = withAlpha(accent, 95)
        canvas.drawRoundRect(badgeRect, corner, corner, badgeBorderPaint)

        val titleBaseline = top + padV - badgeTitlePaint.fontMetrics.top
        val dotCx = left + padH + dotRadius
        val dotCy = top + padV + titleH * 0.5f
        badgeDotPaint.color = accent
        canvas.drawCircle(dotCx, dotCy, dotRadius, badgeDotPaint)
        canvas.drawText(titleLine, dotCx + dotRadius + dotGap, titleBaseline, badgeTitlePaint)

        val metaBaseline = top + padV + titleH + lineGap - badgeMetaPaint.fontMetrics.top
        canvas.drawText(metaLine, left + padH, metaBaseline, badgeMetaPaint)
    }

    private fun drawArrowHead(
        canvas: Canvas,
        tipX: Float,
        tipY: Float,
        angleRad: Float,
        size: Float,
        paint: Paint,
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
        canvas.drawPath(workPath, paint)
    }

    private fun toRectF(box: NormRectUi, w: Float, h: Float, out: RectF): Boolean {
        if (!box.x0.isFinite() || !box.y0.isFinite() || !box.x1.isFinite() || !box.y1.isFinite()) {
            return false
        }
        val l = box.x0.coerceIn(0f, 1f) * w
        val t = box.y0.coerceIn(0f, 1f) * h
        val r = box.x1.coerceIn(0f, 1f) * w
        val b = box.y1.coerceIn(0f, 1f) * h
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
        private const val RIPPLE_PERIOD_MS = 900L

        private val COLOR_DRY_RUN = Color.rgb(14, 165, 233)
        private val COLOR_TAKEOVER = Color.rgb(16, 185, 129)
        private val COLOR_DANGER = Color.rgb(239, 68, 68)
        private val COLOR_BADGE_BG = Color.argb(238, 255, 255, 255)
        private val COLOR_BADGE_BORDER = Color.argb(70, 15, 23, 42)
        private val COLOR_TEXT_PRIMARY = Color.rgb(15, 23, 42)
        private val COLOR_TEXT_SECONDARY = Color.rgb(71, 85, 105)
    }
}

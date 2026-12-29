package dev.j4ger.mower.capture

import android.content.Context
import android.hardware.display.DisplayManager
import android.os.Build
import android.view.Display
import android.view.WindowManager

/**
 * 当前捕获视口与物理屏几何元数据（含分级挖孔安全边距）。
 *
 * 为什么独立封装坐标夹紧边界：
 * - 无障碍 `dispatchGesture` 若传入 `NaN`/`Infinity` 或负坐标/越界坐标，部分厂商 ROM 会静默吞掉整段手势甚至抛 `IllegalArgumentException`；
 * - 真机横屏时前置摄像头挖孔区域可能吃掉靠近边缘的点击，按 API 分级提取 `DisplayCutout` 安全内边距做最后一道硬件级护栏。
 */
data class DisplayViewportMeta(
    val displayWidth: Int,
    val displayHeight: Int,
    val frameWidth: Int,
    val frameHeight: Int,
    val rotation: Int,
    val safeLeft: Int = 0,
    val safeTop: Int = 0,
    val safeRight: Int = 0,
    val safeBottom: Int = 0,
) {
    /** 最小安全横向像素边界（至少离物理边缘留 2px，避开全面屏侧滑返回触发带）。 */
    val minSafeX: Float
        get() = maxOf(safeLeft, EDGE_GUARD_PX).toFloat().coerceAtMost((displayWidth - 1).coerceAtLeast(0).toFloat())

    val maxSafeX: Float
        get() = (displayWidth - maxOf(safeRight, EDGE_GUARD_PX) - 1)
            .coerceAtLeast(minSafeX.toInt())
            .coerceAtLeast(0)
            .toFloat()

    val minSafeY: Float
        get() = maxOf(safeTop, EDGE_GUARD_PX).toFloat().coerceAtMost((displayHeight - 1).coerceAtLeast(0).toFloat())

    val maxSafeY: Float
        get() = (displayHeight - maxOf(safeBottom, EDGE_GUARD_PX) - 1)
            .coerceAtLeast(minSafeY.toInt())
            .coerceAtLeast(0)
            .toFloat()

    val isValid: Boolean
        get() = displayWidth > 0 && displayHeight > 0

    /** 校验原始像素 X 坐标是否有限并夹紧至安全视口内；NaN / Inf 或视口未就绪返回 null。 */
    fun clampSafeX(rawX: Float): Float? {
        if (!isValid || !rawX.isFinite()) return null
        return rawX.coerceIn(minSafeX, maxSafeX)
    }

    /** 校验原始像素 Y 坐标是否有限并夹紧至安全视口内；NaN / Inf 或视口未就绪返回 null。 */
    fun clampSafeY(rawY: Float): Float? {
        if (!isValid || !rawY.isFinite()) return null
        return rawY.coerceIn(minSafeY, maxSafeY)
    }

    /** 将 Rust 输出的归一化坐标 `[0.0, 1.0]` 映射为安全屏幕像素 X；非法值直接拒绝返回 null。 */
    fun normToSafeX(normX: Float): Float? {
        if (!isValid || !normX.isFinite() || normX < -0.02f || normX > 1.02f) return null
        return clampSafeX(normX.coerceIn(0f, 1f) * displayWidth)
    }

    /** 将 Rust 输出的归一化坐标 `[0.0, 1.0]` 映射为安全屏幕像素 Y；非法值直接拒绝返回 null。 */
    fun normToSafeY(normY: Float): Float? {
        if (!isValid || !normY.isFinite() || normY < -0.02f || normY > 1.02f) return null
        return clampSafeY(normY.coerceIn(0f, 1f) * displayHeight)
    }

    companion object {
        private const val EDGE_GUARD_PX = 2

        /** 从系统服务分级采集挖孔安全区，构造当前帧对应的视口快照。 */
        fun fromContext(
            context: Context,
            displayWidth: Int,
            displayHeight: Int,
            frameWidth: Int,
            frameHeight: Int,
            rotation: Int,
        ): DisplayViewportMeta {
            var left = 0
            var top = 0
            var right = 0
            var bottom = 0
            runCatching {
                val cutout = when {
                    Build.VERSION.SDK_INT >= Build.VERSION_CODES.R -> {
                        val wm = context.getSystemService(WindowManager::class.java)
                        wm?.currentWindowMetrics?.windowInsets?.displayCutout
                    }
                    Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q -> {
                        val dm = context.getSystemService(DisplayManager::class.java)
                        dm?.getDisplay(Display.DEFAULT_DISPLAY)?.cutout
                    }
                    else -> null
                }
                if (cutout != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    left = cutout.safeInsetLeft
                    top = cutout.safeInsetTop
                    right = cutout.safeInsetRight
                    bottom = cutout.safeInsetBottom
                }
            }
            // 防御性夹紧：若 ROM 返回异常过大的 inset（超过屏宽/高 1/4），忽略避免压缩出无效零宽区域
            val maxInsetX = displayWidth / 4
            val maxInsetY = displayHeight / 4
            return DisplayViewportMeta(
                displayWidth = displayWidth,
                displayHeight = displayHeight,
                frameWidth = frameWidth,
                frameHeight = frameHeight,
                rotation = rotation,
                safeLeft = left.coerceIn(0, maxInsetX),
                safeTop = top.coerceIn(0, maxInsetY),
                safeRight = right.coerceIn(0, maxInsetX),
                safeBottom = bottom.coerceIn(0, maxInsetY),
            )
        }
    }
}

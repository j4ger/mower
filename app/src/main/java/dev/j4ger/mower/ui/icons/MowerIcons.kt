package dev.j4ger.mower.ui.icons

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathBuilder
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp

/**
 * 极简几何矢量图标集。
 *
 * 自绘矢量避免引入数十 MB 的 material-icons-extended 依赖，同时保持全界面统一的
 * 1.85dp 圆头描边笔触与视觉克制感。
 */
object MowerIcons {

    private fun strokeIcon(
        name: String,
        strokeWidth: Float = 1.85f,
        block: PathBuilder.() -> Unit,
    ): ImageVector = ImageVector.Builder(
        name = name,
        defaultWidth = 24.dp,
        defaultHeight = 24.dp,
        viewportWidth = 24f,
        viewportHeight = 24f,
    ).path(
        fill = null,
        stroke = SolidColor(Color.Black),
        strokeLineWidth = strokeWidth,
        strokeLineCap = StrokeCap.Round,
        strokeLineJoin = StrokeJoin.Round,
        pathBuilder = block,
    ).build()

    /** 除草机品牌标志：两片利落几何草叶 + 底部平切线。 */
    val BrandLeaf: ImageVector by lazy {
        strokeIcon("BrandLeaf", strokeWidth = 2f) {
            // 右侧主叶
            moveTo(12f, 19f)
            curveTo(12f, 12.5f, 15.2f, 7.5f, 20f, 5f)
            curveTo(19.5f, 11.2f, 16.5f, 16f, 12f, 19f)
            // 左侧辅叶
            moveTo(12f, 19f)
            curveTo(11.4f, 14f, 8.6f, 10.6f, 4.5f, 9f)
            curveTo(5.2f, 14f, 8f, 17.4f, 12f, 19f)
            // 底部草坪基准线
            moveTo(5f, 20.5f)
            lineTo(19f, 20.5f)
        }
    }

    val Play: ImageVector by lazy {
        ImageVector.Builder(
            name = "Play",
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f,
        ).path(
            fill = SolidColor(Color.Black),
            pathFillType = PathFillType.NonZero,
        ) {
            moveTo(8f, 5.8f)
            curveTo(8f, 4.9f, 9f, 4.4f, 9.75f, 4.9f)
            lineTo(18.6f, 11.1f)
            curveTo(19.2f, 11.55f, 19.2f, 12.45f, 18.6f, 12.9f)
            lineTo(9.75f, 19.1f)
            curveTo(9f, 19.6f, 8f, 19.1f, 8f, 18.2f)
            close()
        }.build()
    }

    val Stop: ImageVector by lazy {
        ImageVector.Builder(
            name = "Stop",
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f,
        ).path(fill = SolidColor(Color.Black)) {
            moveTo(7.5f, 6f)
            lineTo(16.5f, 6f)
            curveTo(17.33f, 6f, 18f, 6.67f, 18f, 7.5f)
            lineTo(18f, 16.5f)
            curveTo(18f, 17.33f, 17.33f, 18f, 16.5f, 18f)
            lineTo(7.5f, 18f)
            curveTo(6.67f, 18f, 6f, 17.33f, 6f, 16.5f)
            lineTo(6f, 7.5f)
            curveTo(6f, 6.67f, 6.67f, 6f, 7.5f, 6f)
            close()
        }.build()
    }

    val Pause: ImageVector by lazy {
        strokeIcon("Pause", strokeWidth = 2.4f) {
            moveTo(9f, 6.5f)
            lineTo(9f, 17.5f)
            moveTo(15f, 6.5f)
            lineTo(15f, 17.5f)
        }
    }

    val Check: ImageVector by lazy {
        strokeIcon("Check", strokeWidth = 2.2f) {
            moveTo(5.5f, 12.5f)
            lineTo(10f, 17f)
            lineTo(18.5f, 7.5f)
        }
    }

    val ChevronRight: ImageVector by lazy {
        strokeIcon("ChevronRight", strokeWidth = 2f) {
            moveTo(9.5f, 6.5f)
            lineTo(15f, 12f)
            lineTo(9.5f, 17.5f)
        }
    }

    val Minus: ImageVector by lazy {
        strokeIcon("Minus", strokeWidth = 2.1f) {
            moveTo(6f, 12f)
            lineTo(18f, 12f)
        }
    }

    val Plus: ImageVector by lazy {
        strokeIcon("Plus", strokeWidth = 2.1f) {
            moveTo(12f, 6f)
            lineTo(12f, 18f)
            moveTo(6f, 12f)
            lineTo(18f, 12f)
        }
    }

    /** 诊断/脉冲心电图图标：用于顶栏调试遥测入口。 */
    val Pulse: ImageVector by lazy {
        strokeIcon("Pulse") {
            moveTo(3f, 12f)
            lineTo(7.2f, 12f)
            lineTo(9.6f, 6.5f)
            lineTo(13.8f, 17.5f)
            lineTo(16.6f, 12f)
            lineTo(21f, 12f)
        }
    }

    val ShieldCheck: ImageVector by lazy {
        strokeIcon("ShieldCheck") {
            moveTo(12f, 3.2f)
            lineTo(19f, 6.2f)
            lineTo(19f, 11.4f)
            curveTo(19f, 16f, 16f, 19.4f, 12f, 20.8f)
            curveTo(8f, 19.4f, 5f, 16f, 5f, 11.4f)
            lineTo(5f, 6.2f)
            close()
            moveTo(9f, 12.2f)
            lineTo(11.1f, 14.3f)
            lineTo(15.2f, 9.8f)
        }
    }

    val ShieldAlert: ImageVector by lazy {
        strokeIcon("ShieldAlert") {
            moveTo(12f, 3.2f)
            lineTo(19f, 6.2f)
            lineTo(19f, 11.4f)
            curveTo(19f, 16f, 16f, 19.4f, 12f, 20.8f)
            curveTo(8f, 19.4f, 5f, 16f, 5f, 11.4f)
            lineTo(5f, 6.2f)
            close()
            moveTo(12f, 8.6f)
            lineTo(12f, 12.8f)
            moveTo(12f, 15.8f)
            lineTo(12.01f, 15.8f)
        }
    }

    val Gamepad: ImageVector by lazy {
        strokeIcon("Gamepad") {
            moveTo(6.5f, 8f)
            lineTo(17.5f, 8f)
            curveTo(19.7f, 8f, 21f, 9.8f, 21f, 12f)
            curveTo(21f, 14.2f, 19.7f, 16f, 17.5f, 16f)
            lineTo(6.5f, 16f)
            curveTo(4.3f, 16f, 3f, 14.2f, 3f, 12f)
            curveTo(3f, 9.8f, 4.3f, 8f, 6.5f, 8f)
            close()
            moveTo(8f, 10.4f)
            lineTo(8f, 13.6f)
            moveTo(6.4f, 12f)
            lineTo(9.6f, 12f)
            moveTo(15.2f, 11.2f)
            lineTo(15.21f, 11.2f)
            moveTo(17.4f, 12.8f)
            lineTo(17.41f, 12.8f)
        }
    }

    val Bolt: ImageVector by lazy {
        strokeIcon("Bolt") {
            moveTo(13.2f, 3.5f)
            lineTo(6.5f, 13f)
            lineTo(11.8f, 13f)
            lineTo(10.8f, 20.5f)
            lineTo(17.5f, 11f)
            lineTo(12.2f, 11f)
            close()
        }
    }

    val Sun: ImageVector by lazy {
        strokeIcon("Sun") {
            moveTo(12f, 8f)
            curveTo(14.21f, 8f, 16f, 9.79f, 16f, 12f)
            curveTo(16f, 14.21f, 14.21f, 16f, 12f, 16f)
            curveTo(9.79f, 16f, 8f, 14.21f, 8f, 12f)
            curveTo(8f, 9.79f, 9.79f, 8f, 12f, 8f)
            close()
            moveTo(12f, 3f)
            lineTo(12f, 5f)
            moveTo(12f, 19f)
            lineTo(12f, 21f)
            moveTo(3f, 12f)
            lineTo(5f, 12f)
            moveTo(19f, 12f)
            lineTo(21f, 12f)
            moveTo(5.6f, 5.6f)
            lineTo(7f, 7f)
            moveTo(17f, 17f)
            lineTo(18.4f, 18.4f)
            moveTo(18.4f, 5.6f)
            lineTo(17f, 7f)
            moveTo(7f, 17f)
            lineTo(5.6f, 18.4f)
        }
    }

    val Moon: ImageVector by lazy {
        strokeIcon("Moon") {
            moveTo(19.2f, 14.6f)
            curveTo(18.2f, 15.1f, 17f, 15.3f, 15.8f, 15.3f)
            curveTo(11.9f, 15.3f, 8.7f, 12.1f, 8.7f, 8.2f)
            curveTo(8.7f, 7f, 9f, 5.8f, 9.5f, 4.8f)
            curveTo(6.3f, 5.9f, 4f, 8.9f, 4f, 12.5f)
            curveTo(4f, 16.9f, 7.6f, 20.5f, 12f, 20.5f)
            curveTo(15.5f, 20.5f, 18.4f, 18.1f, 19.2f, 14.6f)
            close()
        }
    }

    val ThemeAuto: ImageVector by lazy {
        strokeIcon("ThemeAuto") {
            moveTo(12f, 3.5f)
            curveTo(16.69f, 3.5f, 20.5f, 7.31f, 20.5f, 12f)
            curveTo(20.5f, 16.69f, 16.69f, 20.5f, 12f, 20.5f)
            curveTo(7.31f, 20.5f, 3.5f, 16.69f, 3.5f, 12f)
            curveTo(3.5f, 7.31f, 7.31f, 3.5f, 12f, 3.5f)
            close()
            moveTo(12f, 3.5f)
            lineTo(12f, 20.5f)
            moveTo(12f, 8.5f)
            lineTo(16.8f, 8.5f)
            moveTo(12f, 12f)
            lineTo(17.8f, 12f)
            moveTo(12f, 15.5f)
            lineTo(16.8f, 15.5f)
        }
    }

    val AlertTriangle: ImageVector by lazy {
        strokeIcon("AlertTriangle") {
            moveTo(10.6f, 4.8f)
            lineTo(3.6f, 17.4f)
            curveTo(3.05f, 18.4f, 3.77f, 19.6f, 4.9f, 19.6f)
            lineTo(19.1f, 19.6f)
            curveTo(20.23f, 19.6f, 20.95f, 18.4f, 20.4f, 17.4f)
            lineTo(13.4f, 4.8f)
            curveTo(12.8f, 3.7f, 11.2f, 3.7f, 10.6f, 4.8f)
            close()
            moveTo(12f, 9.6f)
            lineTo(12f, 13.4f)
            moveTo(12f, 16.3f)
            lineTo(12.01f, 16.3f)
        }
    }

    val Eye: ImageVector by lazy {
        strokeIcon("Eye") {
            moveTo(2.8f, 12f)
            curveTo(4.7f, 8.2f, 8f, 6.2f, 12f, 6.2f)
            curveTo(16f, 6.2f, 19.3f, 8.2f, 21.2f, 12f)
            curveTo(19.3f, 15.8f, 16f, 17.8f, 12f, 17.8f)
            curveTo(8f, 17.8f, 4.7f, 15.8f, 2.8f, 12f)
            close()
            moveTo(12f, 9.3f)
            curveTo(13.49f, 9.3f, 14.7f, 10.51f, 14.7f, 12f)
            curveTo(14.7f, 13.49f, 13.49f, 14.7f, 12f, 14.7f)
            curveTo(10.51f, 14.7f, 9.3f, 13.49f, 9.3f, 12f)
            curveTo(9.3f, 10.51f, 10.51f, 9.3f, 12f, 9.3f)
            close()
        }
    }
}

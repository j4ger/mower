package dev.j4ger.mower.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// 品牌色取自「除草机」语义：草坪绿为主，琥珀为绕行，红为停机。
private val Lawn = Color(0xFF7ADB8F)
private val LawnDim = Color(0xFF2E5C39)
private val Amber = Color(0xFFF5B04C)

/**
 * 除草机主题：固定深色。面板常在夜间/游戏中打开，深色既护眼也避免
 * 白底闪屏干扰（manifest 侧配 Theme.Material.NoActionBar 兜底启动帧）。
 */
@Composable
fun MowerTheme(content: @Composable () -> Unit) {
    val scheme = darkColorScheme(
        primary = Lawn,
        onPrimary = Color(0xFF0B1F10),
        primaryContainer = LawnDim,
        onPrimaryContainer = Color(0xFFD7F5DC),
        secondary = Amber,
        onSecondary = Color(0xFF241703),
        error = Color(0xFFE57373),
        surface = Color(0xFF14171A),
        onSurface = Color(0xFFE3E6E3),
        onSurfaceVariant = Color(0xFF9BA39B),
        surfaceVariant = Color(0xFF1F2427),
        outline = Color(0xFF454D47),
        background = Color(0xFF101315),
    )
    MaterialTheme(colorScheme = scheme, content = content)
}

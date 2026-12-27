package dev.j4ger.mower.ui

import android.app.Activity
import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.phaseLabel

// 回落色板（Android 11 及以下或关闭动态取色时使用）：柔和翡翠绿 Material 3 Tonal Palette
private val SageLightScheme = lightColorScheme(
    primary = Color(0xFF146C43),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFB4F3CF),
    onPrimaryContainer = Color(0xFF002111),
    secondary = Color(0xFF4C6356),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFCFE9D8),
    onSecondaryContainer = Color(0xFF092015),
    tertiary = Color(0xFF7D5700),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFFFEFC4),
    onTertiaryContainer = Color(0xFF281900),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFF6FBF6),
    onBackground = Color(0xFF181D19),
    surface = Color(0xFFF6FBF6),
    onSurface = Color(0xFF181D19),
    surfaceVariant = Color(0xFFDEE5DE),
    onSurfaceVariant = Color(0xFF414942),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFECF3EC),
    surfaceContainer = Color(0xFFE6EEE6),
    surfaceContainerHigh = Color(0xFFE0EAE1),
    surfaceContainerHighest = Color(0xFFDBE4DC),
    outline = Color(0xFF727972),
    outlineVariant = Color(0xFFD2DDD3),
)

private val SageDarkScheme = darkColorScheme(
    primary = Color(0xFF7FE0A8),
    onPrimary = Color(0xFF00391F),
    primaryContainer = Color(0xFF005230),
    onPrimaryContainer = Color(0xFFB4F3CF),
    secondary = Color(0xFFB3CCBC),
    onSecondary = Color(0xFF1F3529),
    secondaryContainer = Color(0xFF354B3F),
    onSecondaryContainer = Color(0xFFCFE9D8),
    tertiary = Color(0xFFF5C148),
    onTertiary = Color(0xFF422C00),
    tertiaryContainer = Color(0xFF5D4200),
    onTertiaryContainer = Color(0xFFFFEFC4),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF631717),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF101511),
    onBackground = Color(0xFFE2E8E2),
    surface = Color(0xFF101511),
    onSurface = Color(0xFFE2E8E2),
    surfaceVariant = Color(0xFF414942),
    onSurfaceVariant = Color(0xFFA0ADA3),
    surfaceContainerLowest = Color(0xFF0B0F0C),
    surfaceContainerLow = Color(0xFF181E1A),
    surfaceContainer = Color(0xFF1C231E),
    surfaceContainerHigh = Color(0xFF232B26),
    surfaceContainerHighest = Color(0xFF2D3630),
    outline = Color(0xFF6E7B71),
    outlineVariant = Color(0xFF29332C),
)

private val MowerTypography = Typography(
    headlineLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 28.sp,
        lineHeight = 34.sp,
        letterSpacing = (-0.6).sp,
    ),
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 24.sp,
        lineHeight = 30.sp,
        letterSpacing = (-0.4).sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 19.sp,
        lineHeight = 25.sp,
        letterSpacing = (-0.2).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 21.sp,
    ),
)

private val MowerShapes = Shapes(
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(28.dp),
)

/**
 * 除草机 Material You（MD3）主题：
 * Android 12+ 默认启用壁纸动态取色（`dynamicLightColorScheme` / `dynamicDarkColorScheme`），
 * 浅/深色默认跟随系统，并在「设置」里支持手动切换。
 */
@Composable
fun MowerTheme(
    themeMode: String = "system",
    dynamicColor: Boolean = true,
    content: @Composable () -> Unit,
) {
    val dark = when (themeMode) {
        "dark" -> true
        "light" -> false
        else -> isSystemInDarkTheme()
    }
    val context = LocalContext.current
    val scheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        }
        dark -> SageDarkScheme
        else -> SageLightScheme
    }

    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as? Activity)?.window ?: return@SideEffect
            WindowCompat.getInsetsController(window, view).apply {
                isAppearanceLightStatusBars = !dark
                isAppearanceLightNavigationBars = !dark
            }
        }
    }

    MaterialTheme(
        colorScheme = scheme,
        typography = MowerTypography,
        shapes = MowerShapes,
        content = content,
    )
}

/** 统一间距令牌。 */
object Gap {
    val xs = 4.dp
    val s = 8.dp
    val m = 12.dp
    val l = 16.dp
    val xl = 24.dp
}

/** 状态主色：四态语义。 */
@Composable
fun stateColor(mode: BorderMode): Color = when (mode) {
    BorderMode.MOWING -> MaterialTheme.colorScheme.primary
    BorderMode.DETOUR -> MaterialTheme.colorScheme.tertiary
    BorderMode.FAIL_SAFE -> MaterialTheme.colorScheme.error
    BorderMode.IDLE -> MaterialTheme.colorScheme.primary
}

/** 运行状态的极简摘要（标题 + 副标题）。 */
fun statusSummary(s: RuntimeState): Pair<String, String> {
    val title = when {
        s.stopHint != null && s.border == BorderMode.FAIL_SAFE -> "已停机"
        s.stopHint != null -> "已完成"
        s.interactive -> "已暂停"
        !s.capturing -> "就绪"
        s.activeTaskLabel.isNotEmpty() -> s.activeTaskLabel
        s.farmPhase.isEmpty() -> "准备中"
        else -> phaseLabel(s.farmPhase)
    }
    val parts = mutableListOf<String>()
    if (s.capturing) {
        if (s.taskTotal > 0) parts += "${(s.taskIndex + 1).coerceAtMost(s.taskTotal)}/${s.taskTotal}"
        if (s.farmSanity >= 0) parts += "理智 ${s.farmSanity}"
    }
    return title to if (parts.isEmpty()) s.message else parts.joinToString(" · ")
}

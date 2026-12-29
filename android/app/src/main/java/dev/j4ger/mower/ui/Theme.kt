package dev.j4ger.mower.ui

import android.app.Activity
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.phaseLabel

/**
 * 瑞士编辑志三款标志性印刷主墨：
 * 橙墨在浅色纸面配 #101010 炭黑文字对比度达 5.74:1（优于白字 3.33:1），且还原瑞士海报黑墨套印质感。
 */
@Immutable
data class SwissAccentSpec(
    val key: String,
    val label: String,
    val lightAccent: Color,
    val lightOnAccent: Color,
    val darkAccent: Color,
    val darkOnAccent: Color,
)

val SWISS_ACCENTS: List<SwissAccentSpec> = listOf(
    SwissAccentSpec(
        key = "lime",
        label = "酸柠",
        lightAccent = Color(0xFFCCFF00),
        lightOnAccent = Color(0xFF101010),
        darkAccent = Color(0xFFD4FF2A),
        darkOnAccent = Color(0xFF10100F),
    ),
    SwissAccentSpec(
        key = "orange",
        label = "信号橙",
        lightAccent = Color(0xFFFF4D00),
        lightOnAccent = Color(0xFF101010),
        darkAccent = Color(0xFFFF5E1A),
        darkOnAccent = Color(0xFF10100F),
    ),
    SwissAccentSpec(
        key = "cyan",
        label = "电光青",
        lightAccent = Color(0xFF00E5FF),
        lightOnAccent = Color(0xFF101010),
        darkAccent = Color(0xFF26ECFF),
        darkOnAccent = Color(0xFF10100F),
    ),
)

private fun resolveAccent(key: String): SwissAccentSpec =
    SWISS_ACCENTS.firstOrNull { it.key == key } ?: SWISS_ACCENTS.first()

private fun swissLightScheme(accent: SwissAccentSpec): ColorScheme = lightColorScheme(
    primary = Color(0xFF101010),
    onPrimary = Color(0xFFFAF9F5),
    primaryContainer = accent.lightAccent,
    onPrimaryContainer = accent.lightOnAccent,
    secondary = Color(0xFF2C2C2A),
    onSecondary = Color(0xFFFAF9F5),
    secondaryContainer = Color(0xFFECEAE1),
    onSecondaryContainer = Color(0xFF101010),
    tertiary = Color(0xFFD97706),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFFEF3C7),
    onTertiaryContainer = Color(0xFF78350F),
    error = Color(0xFFD91E18),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFEECEB),
    onErrorContainer = Color(0xFF7F1D1D),
    background = Color(0xFFFAF9F5),
    onBackground = Color(0xFF101010),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF101010),
    surfaceVariant = Color(0xFFEAE8DF),
    onSurfaceVariant = Color(0xFF585752),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF3F1EA),
    surfaceContainer = Color(0xFFECEAE1),
    surfaceContainerHigh = Color(0xFFE5E3D9),
    surfaceContainerHighest = Color(0xFFDDDAD0),
    outline = Color(0xFF101010),
    outlineVariant = Color(0xFFD4D2C9),
)

private fun swissDarkScheme(accent: SwissAccentSpec): ColorScheme = darkColorScheme(
    primary = accent.darkAccent,
    onPrimary = accent.darkOnAccent,
    primaryContainer = accent.darkAccent,
    onPrimaryContainer = accent.darkOnAccent,
    secondary = Color(0xFFD6D5CD),
    onSecondary = Color(0xFF10100F),
    secondaryContainer = Color(0xFF252522),
    onSecondaryContainer = Color(0xFFF5F4EE),
    tertiary = Color(0xFFF59E0B),
    onTertiary = Color(0xFF10100F),
    tertiaryContainer = Color(0xFF3A2906),
    onTertiaryContainer = Color(0xFFFDE68A),
    error = Color(0xFFFF5A52),
    onError = Color(0xFF10100F),
    errorContainer = Color(0xFF3B1312),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF10100F),
    onBackground = Color(0xFFF5F4EE),
    surface = Color(0xFF181816),
    onSurface = Color(0xFFF5F4EE),
    surfaceVariant = Color(0xFF282825),
    onSurfaceVariant = Color(0xFFA3A29A),
    surfaceContainerLowest = Color(0xFF0C0C0B),
    surfaceContainerLow = Color(0xFF1A1A18),
    surfaceContainer = Color(0xFF22221F),
    surfaceContainerHigh = Color(0xFF2A2A26),
    surfaceContainerHighest = Color(0xFF33332F),
    outline = Color(0xFFF5F4EE),
    outlineVariant = Color(0xFF33332F),
)

/**
 * 瑞士编辑志设计令牌：统一墨线粗细、可选印刷主墨、硬偏移阴影与海报级等宽排版。
 */
@Immutable
data class SwissTokenSet(
    val isDark: Boolean,
    val accentKey: String,
    val ink: Color,
    val rule: Color,
    val ruleMuted: Color,
    val acid: Color,
    val onAcid: Color,
    val shadow: Color,
    val paperDot: Color,
    val ruleThin: Dp = 1.dp,
    val ruleBold: Dp = 1.5.dp,
    val ruleHeavy: Dp = 2.dp,
    val hardShadowOffset: Dp = 3.dp,
    val heroShadowOffset: Dp = 5.dp,
    val mastheadStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 28.sp,
        lineHeight = 32.sp,
        letterSpacing = (-1.4).sp,
    ),
    val mastheadCompactStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 20.sp,
        lineHeight = 24.sp,
        letterSpacing = (-0.9).sp,
    ),
    val displayStageStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 64.sp,
        lineHeight = 66.sp,
        letterSpacing = (-3).sp,
        fontFeatureSettings = "tnum",
    ),
    val displayStageCompactStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 36.sp,
        lineHeight = 40.sp,
        letterSpacing = (-1.5).sp,
        fontFeatureSettings = "tnum",
    ),
    val displayRoundStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Black,
        fontSize = 32.sp,
        lineHeight = 36.sp,
        letterSpacing = (-1).sp,
        fontFeatureSettings = "tnum",
    ),
    val displayNumStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 44.sp,
        lineHeight = 48.sp,
        letterSpacing = (-1.8).sp,
        fontFeatureSettings = "tnum",
    ),
    val monoNumStyle: TextStyle = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontFeatureSettings = "tnum",
    ),
)

private fun buildSwissTokens(dark: Boolean, accent: SwissAccentSpec): SwissTokenSet =
    if (dark) {
        SwissTokenSet(
            isDark = true,
            accentKey = accent.key,
            ink = Color(0xFFF5F4EE),
            rule = Color(0xFFF5F4EE),
            ruleMuted = Color(0xFF3A3A36),
            acid = accent.darkAccent,
            onAcid = accent.darkOnAccent,
            // 深色碳底上纯黑阴影不可见，改用硬灰块偏移保持编辑志版画层次
            shadow = Color(0xFF3A3A36),
            paperDot = Color(0xFFF5F4EE).copy(alpha = 0.07f),
        )
    } else {
        SwissTokenSet(
            isDark = false,
            accentKey = accent.key,
            ink = Color(0xFF101010),
            rule = Color(0xFF101010),
            ruleMuted = Color(0xFFD4D2C9),
            acid = accent.lightAccent,
            onAcid = accent.lightOnAccent,
            shadow = Color(0xFF101010),
            paperDot = Color(0xFF101010).copy(alpha = 0.08f),
        )
    }

val LocalSwissTokens = staticCompositionLocalOf { buildSwissTokens(false, SWISS_ACCENTS.first()) }

/** 瑞士编辑志令牌快捷入口。 */
object SwissTokens {
    val current: SwissTokenSet
        @Composable get() = LocalSwissTokens.current
}

private val MowerTypography = Typography(
    headlineLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 30.sp,
        lineHeight = 34.sp,
        letterSpacing = (-0.8).sp,
        fontFeatureSettings = "tnum",
    ),
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Black,
        fontSize = 24.sp,
        lineHeight = 28.sp,
        letterSpacing = (-0.6).sp,
        fontFeatureSettings = "tnum",
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.ExtraBold,
        fontSize = 18.sp,
        lineHeight = 24.sp,
        letterSpacing = (-0.3).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 15.sp,
        lineHeight = 20.sp,
        letterSpacing = (-0.1).sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 13.sp,
        lineHeight = 16.sp,
        fontFeatureSettings = "tnum",
    ),
)

private val SharpCorner = RoundedCornerShape(0.dp)

// 零圆角锐利几何，保证全站卡片、按钮与抽屉保持统一网格感
private val MowerShapes = Shapes(
    extraSmall = SharpCorner,
    small = SharpCorner,
    medium = SharpCorner,
    large = SharpCorner,
    extraLarge = SharpCorner,
)

/**
 * 除草机瑞士编辑志主题：
 * 保留 [dynamicColor] 参数以兼容既有调用签名；通过 [accentKey] 切换酸柠/信号橙/电光青三款印刷主墨。
 */
@Composable
fun MowerTheme(
    themeMode: String = "system",
    @Suppress("UNUSED_PARAMETER") dynamicColor: Boolean = false,
    accentKey: String = "lime",
    content: @Composable () -> Unit,
) {
    val dark = when (themeMode) {
        "dark" -> true
        "light" -> false
        else -> isSystemInDarkTheme()
    }
    val accent = resolveAccent(accentKey)
    val scheme = if (dark) swissDarkScheme(accent) else swissLightScheme(accent)
    val tokens = buildSwissTokens(dark, accent)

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

    CompositionLocalProvider(LocalSwissTokens provides tokens) {
        MaterialTheme(
            colorScheme = scheme,
            typography = MowerTypography,
            shapes = MowerShapes,
            content = content,
        )
    }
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
    BorderMode.MOWING -> SwissTokens.current.acid
    BorderMode.DETOUR -> MaterialTheme.colorScheme.tertiary
    BorderMode.FAIL_SAFE -> MaterialTheme.colorScheme.error
    BorderMode.IDLE -> MaterialTheme.colorScheme.outline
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

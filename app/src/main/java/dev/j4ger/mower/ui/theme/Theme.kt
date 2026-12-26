package dev.j4ger.mower.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** 主题外观偏好：默认跟随系统，允许用户在面板右上角即时切换。 */
enum class ThemePreference {
    SYSTEM,
    LIGHT,
    DARK,
}

/**
 * 除草机专属语义色板（Botanical Precision：静谧草坪 × 精密工具）。
 *
 * 与 BorderMode 四态对齐：翡翠绿（运行）、琥珀（暂停/绕行）、珊瑚红（停机警戒）、雾灰（待命）。
 */
@Immutable
data class MowerExtendedColors(
    val isDark: Boolean,
    val canvas: Color,
    val card: Color,
    val cardBorder: Color,
    val recessed: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textTertiary: Color,
    val emerald: Color,
    val emeraldSoft: Color,
    val onEmerald: Color,
    val amber: Color,
    val amberSoft: Color,
    val onAmber: Color,
    val coral: Color,
    val coralSoft: Color,
    val onCoral: Color,
    val slate: Color,
    val slateSoft: Color,
)

private val LightExtendedColors = MowerExtendedColors(
    isDark = false,
    canvas = Color(0xFFF4F6F3),
    card = Color(0xFFFFFFFF),
    cardBorder = Color(0xFFE4E8E2),
    recessed = Color(0xFFEBEEE9),
    textPrimary = Color(0xFF141A16),
    textSecondary = Color(0xFF5A655E),
    textTertiary = Color(0xFF8A948D),
    emerald = Color(0xFF18794E),
    emeraldSoft = Color(0xFFE3F4EC),
    onEmerald = Color(0xFFFFFFFF),
    amber = Color(0xFFB86E08),
    amberSoft = Color(0xFFFEF3DC),
    onAmber = Color(0xFFFFFFFF),
    coral = Color(0xFFC93B3B),
    coralSoft = Color(0xFFFDEAEA),
    onCoral = Color(0xFFFFFFFF),
    slate = Color(0xFF6B7670),
    slateSoft = Color(0xFFE9ECE9),
)

private val DarkExtendedColors = MowerExtendedColors(
    isDark = true,
    canvas = Color(0xFF0D110F),
    card = Color(0xFF151B18),
    cardBorder = Color(0xFF242E28),
    recessed = Color(0xFF1C2420),
    textPrimary = Color(0xFFECF2EE),
    textSecondary = Color(0xFF93A199),
    textTertiary = Color(0xFF606E66),
    emerald = Color(0xFF34D38B),
    emeraldSoft = Color(0xFF133324),
    onEmerald = Color(0xFF042617),
    amber = Color(0xFFF5B041),
    amberSoft = Color(0xFF342610),
    onAmber = Color(0xFF281A04),
    coral = Color(0xFFF87171),
    coralSoft = Color(0xFF381919),
    onCoral = Color(0xFF2F0909),
    slate = Color(0xFF83918A),
    slateSoft = Color(0xFF1F2723),
)

private val LightMaterialColors = lightColorScheme(
    primary = LightExtendedColors.emerald,
    onPrimary = LightExtendedColors.onEmerald,
    primaryContainer = LightExtendedColors.emeraldSoft,
    onPrimaryContainer = Color(0xFF0C4A2E),
    secondary = LightExtendedColors.slate,
    onSecondary = Color.White,
    secondaryContainer = LightExtendedColors.recessed,
    onSecondaryContainer = LightExtendedColors.textPrimary,
    background = LightExtendedColors.canvas,
    onBackground = LightExtendedColors.textPrimary,
    surface = LightExtendedColors.card,
    onSurface = LightExtendedColors.textPrimary,
    surfaceVariant = LightExtendedColors.recessed,
    onSurfaceVariant = LightExtendedColors.textSecondary,
    outline = LightExtendedColors.cardBorder,
    outlineVariant = LightExtendedColors.cardBorder,
    error = LightExtendedColors.coral,
    onError = LightExtendedColors.onCoral,
    errorContainer = LightExtendedColors.coralSoft,
    onErrorContainer = LightExtendedColors.coral,
)

private val DarkMaterialColors = darkColorScheme(
    primary = DarkExtendedColors.emerald,
    onPrimary = DarkExtendedColors.onEmerald,
    primaryContainer = DarkExtendedColors.emeraldSoft,
    onPrimaryContainer = Color(0xFFA7F3D0),
    secondary = DarkExtendedColors.slate,
    onSecondary = Color(0xFF0D110F),
    secondaryContainer = DarkExtendedColors.recessed,
    onSecondaryContainer = DarkExtendedColors.textPrimary,
    background = DarkExtendedColors.canvas,
    onBackground = DarkExtendedColors.textPrimary,
    surface = DarkExtendedColors.card,
    onSurface = DarkExtendedColors.textPrimary,
    surfaceVariant = DarkExtendedColors.recessed,
    onSurfaceVariant = DarkExtendedColors.textSecondary,
    outline = DarkExtendedColors.cardBorder,
    outlineVariant = DarkExtendedColors.cardBorder,
    error = DarkExtendedColors.coral,
    onError = DarkExtendedColors.onCoral,
    errorContainer = DarkExtendedColors.coralSoft,
    onErrorContainer = DarkExtendedColors.coral,
)

private val MowerTypography = Typography(
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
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
        letterSpacing = (-0.1).sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 17.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 18.sp,
        letterSpacing = 0.1.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.2.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 14.sp,
        letterSpacing = 0.3.sp,
    ),
)

private val MowerShapes = Shapes(
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(22.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

val LocalMowerColors = staticCompositionLocalOf { LightExtendedColors }

object MowerTheme {
    val colors: MowerExtendedColors
        @Composable get() = LocalMowerColors.current
}

@Composable
fun MowerTheme(
    preference: ThemePreference = ThemePreference.SYSTEM,
    content: @Composable () -> Unit,
) {
    val darkTheme = when (preference) {
        ThemePreference.SYSTEM -> isSystemInDarkTheme()
        ThemePreference.LIGHT -> false
        ThemePreference.DARK -> true
    }
    val extended = if (darkTheme) DarkExtendedColors else LightExtendedColors
    val material = if (darkTheme) DarkMaterialColors else LightMaterialColors

    CompositionLocalProvider(LocalMowerColors provides extended) {
        MaterialTheme(
            colorScheme = material,
            typography = MowerTypography,
            shapes = MowerShapes,
            content = content,
        )
    }
}

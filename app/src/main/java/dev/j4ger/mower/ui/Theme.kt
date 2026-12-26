package dev.j4ger.mower.ui

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.phaseLabel

// 品牌色取自 Botanical Precision 语义色板：翡翠绿（运行）、琥珀（暂停/绕行）、珊瑚红（停机）。
private val Lawn = Color(0xFF34D38B)
private val LawnDim = Color(0xFF133324)
private val Amber = Color(0xFFF5B041)
private val Coral = Color(0xFFF87171)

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
)

private val MowerShapes = Shapes(
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(22.dp),
)

/**
 * 除草机主题：固定深色。面板常在夜间/游戏中打开，深色既护眼也避免
 * 白底闪屏干扰（manifest 侧配 Theme.Material.NoActionBar 兜底启动帧）。
 */
@Composable
fun MowerTheme(content: @Composable () -> Unit) {
    val scheme = darkColorScheme(
        primary = Lawn,
        onPrimary = Color(0xFF042617),
        primaryContainer = LawnDim,
        onPrimaryContainer = Color(0xFFA7F3D0),
        secondary = Amber,
        onSecondary = Color(0xFF281A04),
        secondaryContainer = Color(0xFF342610),
        onSecondaryContainer = Color(0xFFFDE68A),
        error = Coral,
        onError = Color(0xFF2F0909),
        errorContainer = Color(0xFF381919),
        onErrorContainer = Coral,
        surface = Color(0xFF151B18),
        onSurface = Color(0xFFECF2EE),
        onSurfaceVariant = Color(0xFF93A199),
        surfaceVariant = Color(0xFF1C2420),
        outline = Color(0xFF242E28),
        outlineVariant = Color(0xFF242E28),
        background = Color(0xFF0D110F),
        onBackground = Color(0xFFECF2EE),
    )
    MaterialTheme(
        colorScheme = scheme,
        typography = MowerTypography,
        shapes = MowerShapes,
        content = content,
    )
}

/**
 * 间距令牌。
 *
 * 之前各页各写各的 dp（同一张卡片内外 12/14/16 混用），间距不统一是"看着简陋"的
 * 主要来源之一。集中成一组令牌后，页面只表达"这是段落/组/行"，不再各自拍数字。
 */
object Gap {
    val xs = 4.dp
    val s = 8.dp
    val m = 12.dp
    val l = 16.dp
    val xl = 24.dp
}

/** 状态主色：四态语义，面板与悬浮球共用（避免两处各写一套色值而慢慢对不上）。 */
@Composable
fun stateColor(mode: BorderMode): Color = when (mode) {
    BorderMode.MOWING -> MaterialTheme.colorScheme.primary
    BorderMode.DETOUR -> MaterialTheme.colorScheme.secondary
    BorderMode.FAIL_SAFE -> MaterialTheme.colorScheme.error
    BorderMode.IDLE -> MaterialTheme.colorScheme.outline
}

/**
 * 运行状态的"一句话"：标题 + 副标题。
 *
 * 面板与悬浮球共用同一套说法——悬浮球只有 46dp，只能放一个字，但那个字与这里的
 * 标题必须同源，否则状态一多两处必然对不上。
 */
fun statusSummary(s: RuntimeState): Pair<String, String> {
    val title = when {
        s.stopHint != null && s.border == BorderMode.FAIL_SAFE -> "已停机"
        s.stopHint != null -> "已收工"
        s.interactive -> "已暂停"
        !s.capturing -> "待命"
        s.activeTaskLabel.isNotEmpty() -> s.activeTaskLabel
        s.farmPhase.isEmpty() -> "捕获中"
        else -> phaseLabel(s.farmPhase)
    }
    val parts = mutableListOf<String>()
    if (s.capturing) {
        if (s.taskTotal > 0) {
            parts += "步骤 ${(s.taskIndex + 1).coerceAtMost(s.taskTotal)}/${s.taskTotal}"
        } else if (s.maxRounds > 0) {
            parts += "第 ${s.farmRound}/${s.maxRounds} 轮"
        }
        s.lastScreen?.let { parts += "屏 $it" }
        if (s.farmSanity >= 0) parts += "理智 ${s.farmSanity}"
    }
    return title to if (parts.isEmpty()) s.message else parts.joinToString(" · ")
}

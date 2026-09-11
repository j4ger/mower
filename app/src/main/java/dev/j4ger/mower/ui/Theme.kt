package dev.j4ger.mower.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.phaseLabel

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
        s.farmPhase.isEmpty() -> "捕获中"
        else -> phaseLabel(s.farmPhase)
    }
    val parts = mutableListOf<String>()
    if (s.capturing) {
        s.lastScreen?.let { parts += "屏幕 $it" }
        if (s.maxRounds > 0) parts += "第 ${s.farmRound}/${s.maxRounds} 轮"
        if (s.farmSanity >= 0) parts += "理智 ${s.farmSanity}"
        if (s.batchSize > 1) parts += "批次 ×${s.batchSize}"
    }
    return title to if (parts.isEmpty()) s.message else parts.joinToString(" · ")
}

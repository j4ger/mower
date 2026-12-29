package dev.j4ger.mower.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchColors
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * 零模糊硬偏移墨影：用纯实心矩形偏移替代高斯模糊，既契合瑞士印刷版画美学，也天然兼容 API 24+。
 */
fun Modifier.swissHardShadow(
    offset: Dp = 3.dp,
    color: Color,
): Modifier = drawBehind {
    val px = offset.toPx()
    drawRect(
        color = color,
        topLeft = Offset(px, px),
        size = size,
    )
}

/**
 * 零分配印刷点阵纸面底纹：用 `drawWithCache` 缓存步长与微方点尺寸，赋予主画布编辑志打样纸质感而不增加视觉噪点。
 */
fun Modifier.swissPaperGrid(
    dotColor: Color,
    spacing: Dp = 20.dp,
    dotSize: Dp = 1.2.dp,
): Modifier = drawWithCache {
    val step = spacing.toPx().coerceAtLeast(8f)
    val dot = dotSize.toPx().coerceAtLeast(1f)
    val dotRect = Size(dot, dot)
    onDrawBehind {
        var y = step * 0.5f
        while (y < size.height) {
            var x = step * 0.5f
            while (x < size.width) {
                drawRect(
                    color = dotColor,
                    topLeft = Offset(x, y),
                    size = dotRect,
                )
                x += step
            }
            y += step
        }
    }
}

/**
 * 45° 红黑斜纹安全熔断警示条：`drawWithCache` + `clipRect` 零分配绘制，用于 `FAIL_SAFE` 顶带。
 */
fun Modifier.swissHazardStripes(
    stripeColor: Color,
    backgroundColor: Color = Color(0xFF101010),
    stripeWidth: Dp = 6.dp,
): Modifier = drawWithCache {
    val sw = stripeWidth.toPx().coerceAtLeast(4f)
    val step = sw * 2f
    onDrawBehind {
        clipRect {
            drawRect(color = backgroundColor)
            val h = size.height
            var x = -h
            while (x < size.width + h) {
                drawLine(
                    color = stripeColor,
                    start = Offset(x, h),
                    end = Offset(x + h, 0f),
                    strokeWidth = sw,
                )
                x += step
            }
        }
    }
}

/** 瑞士编辑志开关配色：浅色为炭黑轨 + 印刷主墨豆，深色为主墨轨 + 炭黑豆，状态一眼可辨。 */
@Composable
fun swissSwitchColors(): SwitchColors {
    val swiss = SwissTokens.current
    return if (swiss.isDark) {
        SwitchDefaults.colors(
            checkedThumbColor = swiss.onAcid,
            checkedTrackColor = swiss.acid,
            checkedBorderColor = swiss.acid,
            uncheckedThumbColor = swiss.ink,
            uncheckedTrackColor = MaterialTheme.colorScheme.surfaceContainerLow,
            uncheckedBorderColor = swiss.ruleMuted,
            disabledCheckedThumbColor = swiss.onAcid.copy(alpha = 0.5f),
            disabledCheckedTrackColor = swiss.acid.copy(alpha = 0.35f),
            disabledUncheckedThumbColor = swiss.ink.copy(alpha = 0.38f),
            disabledUncheckedTrackColor = MaterialTheme.colorScheme.surfaceContainerLow,
            disabledUncheckedBorderColor = swiss.ruleMuted.copy(alpha = 0.5f),
        )
    } else {
        SwitchDefaults.colors(
            checkedThumbColor = swiss.acid,
            checkedTrackColor = swiss.ink,
            checkedBorderColor = swiss.ink,
            uncheckedThumbColor = swiss.ink,
            uncheckedTrackColor = MaterialTheme.colorScheme.surfaceContainerLow,
            uncheckedBorderColor = swiss.ink,
            disabledCheckedThumbColor = swiss.acid.copy(alpha = 0.5f),
            disabledCheckedTrackColor = swiss.ink.copy(alpha = 0.38f),
            disabledUncheckedThumbColor = swiss.ink.copy(alpha = 0.38f),
            disabledUncheckedTrackColor = MaterialTheme.colorScheme.surfaceContainerLow,
            disabledUncheckedBorderColor = swiss.ruleMuted,
        )
    }
}

/**
 * 瑞士编辑志分组框：锐利直角 + 实心墨框 + 纯净纸面；主卡可配置 2dp 粗框与 5dp 硬偏移阴影。
 */
@Composable
fun TonalGroupCard(
    modifier: Modifier = Modifier,
    containerColor: Color = MaterialTheme.colorScheme.surface,
    borderColor: Color = SwissTokens.current.rule,
    borderWidth: Dp = SwissTokens.current.ruleBold,
    hardShadow: Boolean = false,
    shadowOffset: Dp = SwissTokens.current.heroShadowOffset,
    content: @Composable ColumnScope.() -> Unit,
) {
    val swiss = SwissTokens.current
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .then(
                if (hardShadow) Modifier.swissHardShadow(shadowOffset, swiss.shadow)
                else Modifier,
            ),
        shape = RectangleShape,
        color = containerColor,
        border = BorderStroke(borderWidth, borderColor),
    ) {
        Column(content = content)
    }
}

/** 瑞士编辑志直角状态印章：用于紧凑展示 2–4 字状态标签。 */
@Composable
fun SwissTag(
    text: String,
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainerLow,
    contentColor: Color = MaterialTheme.colorScheme.onSurface,
    borderColor: Color? = SwissTokens.current.rule,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier,
        shape = RectangleShape,
        color = containerColor,
        border = borderColor?.let { BorderStroke(SwissTokens.current.ruleThin, it) },
    ) {
        Text(
            text = text,
            fontSize = 11.sp,
            fontWeight = FontWeight.ExtraBold,
            color = contentColor,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
        )
    }
}

/** 分组内的单行设置项：满足 48dp 最小点击高度，支持右侧数值或自定义控件。 */
@Composable
fun GroupRow(
    title: String,
    value: String? = null,
    onClick: (() -> Unit)? = null,
    trailing: (@Composable () -> Unit)? = null,
) {
    val swiss = SwissTokens.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 48.dp)
            .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(Gap.m),
    ) {
        Text(
            title,
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f),
        )
        if (!value.isNullOrEmpty()) {
            Text(
                value,
                style = swiss.monoNumStyle.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        trailing?.invoke()
    }
}

/** 分组内的开关行：极简标题优先，仅在关键提示时渲染可选副标题。 */
@Composable
fun GroupSwitchRow(
    title: String,
    checked: Boolean,
    enabled: Boolean = true,
    subtitle: String? = null,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 48.dp)
            .clickable(enabled = enabled) { onCheckedChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(Gap.m),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                title,
                style = MaterialTheme.typography.titleMedium,
                color = if (enabled) MaterialTheme.colorScheme.onSurface
                else MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (!subtitle.isNullOrBlank()) {
                Text(
                    subtitle,
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Switch(
            checked = checked,
            enabled = enabled,
            onCheckedChange = onCheckedChange,
            colors = swissSwitchColors(),
        )
    }
}

/** 分组内通栏分割线（零水平缩进，贴合瑞士网格规范）。 */
@Composable
fun GroupDivider(
    color: Color = SwissTokens.current.ruleMuted,
    thickness: Dp = SwissTokens.current.ruleThin,
) {
    HorizontalDivider(
        thickness = thickness,
        color = color,
    )
}

/** 数字步进行：48dp 无障碍热区内嵌锐利方形墨框加减按钮 + 等宽数字。 */
@Composable
fun GroupStepperRow(
    title: String,
    value: Int,
    enabled: Boolean = true,
    range: IntRange,
    onChange: (Int) -> Unit,
) {
    val swiss = SwissTokens.current
    val canDec = enabled && value > range.first
    val canInc = enabled && value < range.last

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 52.dp)
            .padding(horizontal = 16.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(Gap.xs),
    ) {
        Text(
            title,
            style = MaterialTheme.typography.titleMedium,
            color = if (enabled) MaterialTheme.colorScheme.onSurface
            else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
        )
        // 外层 48dp 热区包裹 38dp 方形墨框按钮，兼顾视觉克制与 TalkBack 触控规范
        Box(
            modifier = Modifier
                .size(48.dp)
                .semantics { contentDescription = "减少$title" }
                .clickable(enabled = canDec, role = Role.Button) { onChange(value - 1) },
            contentAlignment = Alignment.Center,
        ) {
            Surface(
                modifier = Modifier.size(38.dp),
                shape = RectangleShape,
                color = if (canDec) MaterialTheme.colorScheme.surfaceContainerLow
                else MaterialTheme.colorScheme.surface,
                border = BorderStroke(
                    swiss.ruleBold,
                    if (canDec) swiss.rule else swiss.ruleMuted,
                ),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        "−",
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Black,
                        color = if (canDec) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.45f),
                    )
                }
            }
        }
        Text(
            value.toString(),
            style = swiss.monoNumStyle.copy(fontSize = 17.sp),
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.padding(horizontal = 6.dp),
        )
        Box(
            modifier = Modifier
                .size(48.dp)
                .semantics { contentDescription = "增加$title" }
                .clickable(enabled = canInc, role = Role.Button) { onChange(value + 1) },
            contentAlignment = Alignment.Center,
        ) {
            Surface(
                modifier = Modifier.size(38.dp),
                shape = RectangleShape,
                color = if (canInc) MaterialTheme.colorScheme.surfaceContainerLow
                else MaterialTheme.colorScheme.surface,
                border = BorderStroke(
                    swiss.ruleBold,
                    if (canInc) swiss.rule else swiss.ruleMuted,
                ),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        "+",
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Black,
                        color = if (canInc) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.45f),
                    )
                }
            }
        }
    }
}

/** 调试页复用段落卡：1.5dp 实心墨框 + 标题底部通栏细线。 */
@Composable
fun SectionCard(
    modifier: Modifier = Modifier,
    title: String? = null,
    subtitle: String? = null,
    trailing: (@Composable () -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val swiss = SwissTokens.current
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RectangleShape,
        color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(swiss.ruleBold, swiss.rule),
    ) {
        Column {
            if (title != null) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(title, style = MaterialTheme.typography.titleMedium)
                        if (!subtitle.isNullOrBlank()) {
                            Text(
                                subtitle,
                                fontSize = 11.sp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    trailing?.invoke()
                }
                GroupDivider(color = swiss.ruleMuted)
            }
            Column(
                modifier = Modifier.padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(Gap.m),
                content = content,
            )
        }
    }
}

/** 键值小行（调试页用）：等宽数值排版。 */
@Composable
fun InfoRow(label: String, value: String, emphasized: Boolean = false) {
    val swiss = SwissTokens.current
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(
            label,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(64.dp),
        )
        Text(
            value,
            style = swiss.monoNumStyle.copy(
                fontSize = if (emphasized) 13.sp else 12.sp,
                fontWeight = if (emphasized) FontWeight.Bold else FontWeight.Normal,
            ),
            color = if (emphasized) MaterialTheme.colorScheme.onSurface
            else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
        )
    }
}

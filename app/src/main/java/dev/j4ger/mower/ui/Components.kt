package dev.j4ger.mower.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * 段落卡片：统一的标题/副标题/内容间距。
 *
 * 存在的意义是**统一**——之前每张卡片各自 padding，同一屏里内外间距就有三种，
 * 视觉上"不齐"就是这么来的。这里只开放"标题 + 可选副标题 + 可选右上角 + 内容"。
 */
@Composable
fun SectionCard(
    modifier: Modifier = Modifier,
    title: String? = null,
    subtitle: String? = null,
    trailing: (@Composable () -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    ElevatedCard(modifier = modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(Gap.l),
            verticalArrangement = Arrangement.spacedBy(Gap.m),
        ) {
            if (title != null) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                        if (subtitle != null) {
                            Text(
                                subtitle,
                                fontSize = 11.sp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    trailing?.invoke()
                }
            }
            content()
        }
    }
}

/**
 * 折叠卡片：标题行常显（带一行摘要），内容点开才出现。
 *
 * 主页的"杂乱"主要来自把所有信息都平铺——参数、概览、客户端选择其实都是
 * 低频信息。收进折叠卡片后，默认一屏只有一个英雄按钮 + 一行状态 + 两行摘要。
 */
@Composable
fun ExpandableCard(
    title: String,
    summary: String,
    expanded: Boolean,
    onToggle: () -> Unit,
    content: @Composable ColumnScope.() -> Unit,
) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { onToggle() }
                    .padding(horizontal = Gap.l, vertical = Gap.m),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                    Text(
                        summary,
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Text(
                    if (expanded) "收起" else "展开",
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.primary,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            if (expanded) {
                Column(
                    modifier = Modifier.padding(start = Gap.l, end = Gap.l, bottom = Gap.l),
                    verticalArrangement = Arrangement.spacedBy(Gap.m),
                ) { content() }
            }
        }
    }
}

/** 就绪小胶囊：一句话 + 通过与否；未通过且给了 [onClick] 时可点去处理。 */
@Composable
fun ReadinessPill(
    label: String,
    ok: Boolean,
    onClick: (() -> Unit)? = null,
) {
    val tint = if (ok) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error
    Surface(
        color = tint.copy(alpha = 0.14f),
        shape = RoundedCornerShape(50),
        modifier = Modifier
            .then(if (onClick != null && !ok) Modifier.clickableRow(onClick) else Modifier)
            .border(1.dp, tint.copy(alpha = 0.5f), RoundedCornerShape(50)),
    ) {
        Text(
            text = (if (ok) "✓ " else "! ") + label,
            fontSize = 12.sp,
            color = tint,
            modifier = Modifier.padding(horizontal = Gap.m, vertical = 5.dp),
        )
    }
}

/** 数字步进行：左标签 + 中点按减/加。运行中禁用（参数下次启动生效）。 */
@Composable
fun StepperRow(
    label: String,
    value: Int,
    hint: String?,
    enabled: Boolean,
    range: IntRange,
    onChange: (Int) -> Unit,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, fontSize = 14.sp)
            if (hint != null) {
                Text(hint, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        StepperButton("−", enabled && value > range.first) { onChange(value - 1) }
        Text(
            value.toString(),
            fontSize = 17.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.padding(horizontal = Gap.m),
        )
        StepperButton("+", enabled && value < range.last) { onChange(value + 1) }
    }
}

@Composable
private fun StepperButton(label: String, enabled: Boolean, onClick: () -> Unit) {
    OutlinedButton(
        onClick = onClick,
        enabled = enabled,
        shape = CircleShape,
        contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp),
        modifier = Modifier.size(34.dp),
    ) { Text(label, fontSize = 16.sp) }
}

/** 键值小行：标签定宽，值可长（右对齐易读）。 */
@Composable
fun InfoRow(label: String, value: String, emphasized: Boolean = false) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(
            label,
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(width = 68.dp, height = 16.dp),
        )
        Text(
            value,
            fontSize = if (emphasized) 13.sp else 12.sp,
            fontWeight = if (emphasized) FontWeight.SemiBold else FontWeight.Normal,
            color = if (emphasized) MaterialTheme.colorScheme.onSurface
            else MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
        )
    }
}

/** 圆形状态灯：状态色底 + 一个字。 */
@Composable
fun StatusOrb(glyph: String, color: Color, size: Int = 54) {
    Surface(
        color = color.copy(alpha = 0.18f),
        shape = CircleShape,
        modifier = Modifier
            .size(size.dp)
            .border(2.dp, color, CircleShape),
    ) {
        Column(
            modifier = Modifier.background(Color.Transparent),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(glyph, fontSize = (size / 2.6).sp, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

/** 窄屏下点击区依旧够大的 row 点击修饰（胶囊用）。 */
private fun Modifier.clickableRow(onClick: () -> Unit): Modifier =
    this.then(Modifier.clickable(onClick = onClick))

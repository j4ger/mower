package dev.j4ger.mower.ui.components

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.ui.icons.MowerIcons
import dev.j4ger.mower.ui.theme.MowerTheme

private val SANITY_PRESETS = listOf(30, 60, 120, 135)

/**
 * 任务配置卡片：采用清晰的分段模式切换 + 可扩展的参数槽位，
 * 便于后续模型交互方式调整时平滑接入新的任务类型。
 */
@Composable
fun TaskConfigCard(
    state: RuntimeState,
    onFarmModeChange: (Boolean) -> Unit,
    onSanityChange: (Int) -> Unit,
    onHeartbeatChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors
    val editable = !state.capturing

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = colors.card,
        border = BorderStroke(1.dp, colors.cardBorder),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = "工作模式",
                    style = MaterialTheme.typography.titleMedium,
                    color = colors.textPrimary,
                )
                if (!editable) {
                    Text(
                        text = "运行中已锁定",
                        style = MaterialTheme.typography.labelSmall,
                        color = colors.textTertiary,
                    )
                }
            }

            ModeSegmentedControl(
                farmMode = state.farmMode,
                enabled = editable,
                onSelect = onFarmModeChange,
            )

            AnimatedContent(
                targetState = state.farmMode,
                transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(150)) },
                label = "taskModeContent",
            ) { isFarm ->
                if (isFarm) {
                    FarmSanitySection(
                        sanityInput = state.sanityInput,
                        enabled = editable,
                        onSanityChange = onSanityChange,
                    )
                } else {
                    ObserveModeSection(
                        heartbeatEnabled = state.testHeartbeat,
                        onHeartbeatChange = onHeartbeatChange,
                    )
                }
            }
        }
    }
}

@Composable
private fun ModeSegmentedControl(
    farmMode: Boolean,
    enabled: Boolean,
    onSelect: (Boolean) -> Unit,
) {
    val colors = MowerTheme.colors

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(colors.recessed)
            .padding(4.dp)
            .alpha(if (enabled) 1f else 0.65f),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        SegmentTab(
            label = "日常刷理智",
            icon = MowerIcons.Bolt,
            selected = farmMode,
            enabled = enabled,
            onClick = { onSelect(true) },
            modifier = Modifier.weight(1f),
        )
        SegmentTab(
            label = "画面观察",
            icon = MowerIcons.Eye,
            selected = !farmMode,
            enabled = enabled,
            onClick = { onSelect(false) },
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun SegmentTab(
    label: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    selected: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors
    val container by animateColorAsState(
        targetValue = if (selected) colors.card else colors.recessed.copy(alpha = 0f),
        animationSpec = tween(220),
        label = "segBg",
    )
    val content by animateColorAsState(
        targetValue = if (selected) colors.textPrimary else colors.textSecondary,
        animationSpec = tween(220),
        label = "segContent",
    )

    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .clickable(enabled = enabled, onClick = onClick),
        shape = RoundedCornerShape(10.dp),
        color = container,
        border = if (selected) BorderStroke(1.dp, colors.cardBorder) else null,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (selected) colors.emerald else content,
                modifier = Modifier.size(16.dp),
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelLarge,
                color = content,
            )
        }
    }
}

@Composable
private fun FarmSanitySection(
    sanityInput: Int,
    enabled: Boolean,
    onSanityChange: (Int) -> Unit,
) {
    val colors = MowerTheme.colors
    val focusManager = LocalFocusManager.current
    // 独立文本缓冲：允许用户顺畅退格清空后再输入，失焦或完成时回写有效数值
    var textValue by remember { mutableStateOf(sanityInput.toString()) }
    LaunchedEffect(sanityInput) {
        if (textValue.toIntOrNull() != sanityInput) {
            textValue = sanityInput.toString()
        }
    }

    val estimatedRounds = (sanityInput / FARM_SANITY_COST_UI).coerceAtMost(FARM_MAX_ROUNDS_UI)
    val insufficient = sanityInput < FARM_SANITY_COST_UI

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled) 1f else 0.6f),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // 关卡说明轻标签
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = "当前关卡方案",
                style = MaterialTheme.typography.bodySmall,
                color = colors.textSecondary,
            )
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = colors.emeraldSoft,
            ) {
                Text(
                    text = "1-7 固源岩 · 自动导航",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.emerald,
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                )
            }
        }

        // 入场理智步进器 + 直接编辑数值
        Surface(
            shape = RoundedCornerShape(16.dp),
            color = colors.recessed,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = "入场理智",
                            style = MaterialTheme.typography.labelLarge,
                            color = colors.textPrimary,
                        )
                        Text(
                            text = if (insufficient) {
                                "理智不足一轮消耗（-$FARM_SANITY_COST_UI）"
                            } else {
                                "预计执行 $estimatedRounds 轮 · 不足自动收工"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = if (insufficient) colors.amber else colors.textSecondary,
                        )
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        StepperButton(
                            icon = MowerIcons.Minus,
                            contentDescription = "减少 $FARM_SANITY_COST_UI 理智",
                            enabled = enabled && sanityInput > 0,
                            onClick = {
                                val next = (sanityInput - FARM_SANITY_COST_UI).coerceAtLeast(0)
                                textValue = next.toString()
                                onSanityChange(next)
                            },
                        )

                        Box(
                            modifier = Modifier
                                .widthIn(min = 56.dp, max = 72.dp)
                                .height(38.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(colors.card)
                                .padding(horizontal = 6.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            BasicTextField(
                                value = textValue,
                                onValueChange = { raw ->
                                    val digits = raw.filter { it.isDigit() }.take(3)
                                    textValue = digits
                                    digits.toIntOrNull()?.let { n ->
                                        onSanityChange(n.coerceIn(0, 999))
                                    }
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .onFocusChanged { focusState ->
                                        if (!focusState.isFocused && textValue.isEmpty()) {
                                            textValue = sanityInput.toString()
                                        }
                                    },
                                enabled = enabled,
                                singleLine = true,
                                textStyle = TextStyle(
                                    color = colors.textPrimary,
                                    fontSize = 18.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    textAlign = TextAlign.Center,
                                    fontFeatureSettings = "tnum",
                                ),
                                cursorBrush = SolidColor(colors.emerald),
                                keyboardOptions = KeyboardOptions(
                                    keyboardType = KeyboardType.Number,
                                    imeAction = ImeAction.Done,
                                ),
                                keyboardActions = KeyboardActions(
                                    onDone = {
                                        if (textValue.isEmpty()) {
                                            textValue = sanityInput.toString()
                                        }
                                        focusManager.clearFocus()
                                    },
                                ),
                            )
                        }

                        StepperButton(
                            icon = MowerIcons.Plus,
                            contentDescription = "增加 $FARM_SANITY_COST_UI 理智",
                            enabled = enabled && sanityInput < 999,
                            onClick = {
                                val next = (sanityInput + FARM_SANITY_COST_UI).coerceAtMost(999)
                                textValue = next.toString()
                                onSanityChange(next)
                            },
                        )
                    }
                }

                // 快捷预设理智胶囊
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    SANITY_PRESETS.forEach { preset ->
                        val selected = sanityInput == preset
                        Surface(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(10.dp))
                                .clickable(enabled = enabled) {
                                    textValue = preset.toString()
                                    onSanityChange(preset)
                                },
                            shape = RoundedCornerShape(10.dp),
                            color = if (selected) colors.emeraldSoft else colors.card,
                            border = BorderStroke(
                                width = 1.dp,
                                color = if (selected) colors.emerald.copy(alpha = 0.45f) else colors.cardBorder,
                            ),
                        ) {
                            Text(
                                text = "$preset",
                                style = MaterialTheme.typography.labelMedium.copy(
                                    fontFeatureSettings = "tnum",
                                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                ),
                                color = if (selected) colors.emerald else colors.textSecondary,
                                textAlign = TextAlign.Center,
                                modifier = Modifier.padding(vertical = 7.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StepperButton(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    contentDescription: String,
    enabled: Boolean,
    onClick: () -> Unit,
) {
    val colors = MowerTheme.colors
    Surface(
        modifier = Modifier
            .size(36.dp)
            .clip(CircleShape)
            .clickable(enabled = enabled, onClick = onClick),
        shape = CircleShape,
        color = colors.card,
        border = BorderStroke(1.dp, colors.cardBorder),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = if (enabled) colors.textPrimary else colors.textTertiary,
                modifier = Modifier.size(16.dp),
            )
        }
    }
}

@Composable
private fun ObserveModeSection(
    heartbeatEnabled: Boolean,
    onHeartbeatChange: (Boolean) -> Unit,
) {
    val colors = MowerTheme.colors

    Surface(
        shape = RoundedCornerShape(16.dp),
        color = colors.recessed,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Text(
                    text = "静止心跳点击（回环验证）",
                    style = MaterialTheme.typography.labelLarge,
                    color = colors.textPrimary,
                )
                Text(
                    text = "不自动拉起游戏；开启后画面静止约 2.5 秒时轻点屏幕中心",
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.textSecondary,
                )
            }
            Switch(
                checked = heartbeatEnabled,
                onCheckedChange = onHeartbeatChange,
                colors = SwitchDefaults.colors(
                    checkedThumbColor = colors.onEmerald,
                    checkedTrackColor = colors.emerald,
                    uncheckedThumbColor = colors.textSecondary,
                    uncheckedTrackColor = colors.card,
                    uncheckedBorderColor = colors.cardBorder,
                ),
            )
        }
    }
}

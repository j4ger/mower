package dev.j4ger.mower.ui.components

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.ui.icons.MowerIcons
import dev.j4ger.mower.ui.theme.MowerTheme

/** 1-7 单次刷理智轮次上限（与 CaptureService.FARM_MAX_ROUNDS 对齐）。 */
internal const val FARM_MAX_ROUNDS_UI = 10
internal const val FARM_SANITY_COST_UI = 6

private enum class HeroTone { IDLE, ACTIVE, PAUSED, ALERT }

/**
 * 顶部状态主卡：把运行态、屏幕边框呼吸语义、刷理智进度与暂停恢复收敛在同一视觉锚点。
 */
@Composable
fun StatusHeroCard(
    state: RuntimeState,
    onResumeInteractive: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors
    val tone = when {
        state.border == BorderMode.FAIL_SAFE || state.farmPhase == "failsafe" -> HeroTone.ALERT
        state.interactive || state.targetHidden || state.border == BorderMode.DETOUR -> HeroTone.PAUSED
        state.capturing || state.border == BorderMode.MOWING -> HeroTone.ACTIVE
        else -> HeroTone.IDLE
    }

    val accentColor by animateColorAsState(
        targetValue = when (tone) {
            HeroTone.ACTIVE -> colors.emerald
            HeroTone.PAUSED -> colors.amber
            HeroTone.ALERT -> colors.coral
            HeroTone.IDLE -> if (state.accessibilityReady) colors.emerald else colors.slate
        },
        animationSpec = tween(350),
        label = "heroAccent",
    )

    val softBgColor by animateColorAsState(
        targetValue = when (tone) {
            HeroTone.ACTIVE -> colors.emeraldSoft
            HeroTone.PAUSED -> colors.amberSoft
            HeroTone.ALERT -> colors.coralSoft
            HeroTone.IDLE -> colors.slateSoft
        },
        animationSpec = tween(350),
        label = "heroSoftBg",
    )

    val cardBorderColor by animateColorAsState(
        targetValue = when (tone) {
            HeroTone.ACTIVE -> colors.emerald.copy(alpha = if (colors.isDark) 0.32f else 0.24f)
            HeroTone.PAUSED -> colors.amber.copy(alpha = if (colors.isDark) 0.36f else 0.28f)
            HeroTone.ALERT -> colors.coral.copy(alpha = if (colors.isDark) 0.45f else 0.35f)
            HeroTone.IDLE -> colors.cardBorder
        },
        animationSpec = tween(350),
        label = "heroCardBorder",
    )

    val headline = when {
        tone == HeroTone.ALERT -> "已停机警戒"
        state.interactive -> "除草已暂停"
        state.targetHidden -> "息屏挂起中"
        state.border == BorderMode.DETOUR -> "绕行恢复中"
        state.farmMode && state.farmPhase == "done" -> "今日草坪已清理"
        state.capturing && state.farmMode -> "正在自动除草"
        state.capturing -> "画面观察中"
        state.accessibilityReady -> "一切就绪"
        else -> "等待授权通道"
    }

    val borderBadge = when (state.border) {
        BorderMode.IDLE -> "待机"
        BorderMode.MOWING -> "翠绿呼吸"
        BorderMode.DETOUR -> "琥珀绕行"
        BorderMode.FAIL_SAFE -> "红灯停机"
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = colors.card,
        border = BorderStroke(1.dp, cardBorderColor),
        tonalElevation = 0.dp,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                StatusBeacon(
                    tone = tone,
                    accentColor = accentColor,
                    softBgColor = softBgColor,
                )

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        AnimatedContent(
                            targetState = headline,
                            transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(150)) },
                            label = "heroHeadline",
                        ) { title ->
                            Text(
                                text = title,
                                style = MaterialTheme.typography.titleLarge,
                                color = colors.textPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }

                    val displayMessage = when {
                        state.message.isBlank() || (state.message == "待命" && !state.capturing) ->
                            if (state.accessibilityReady) {
                                "放下它，把今日草坪清理干净"
                            } else {
                                "请先在系统设置中开启「除草机」无障碍服务"
                            }
                        else -> state.message
                    }
                    AnimatedContent(
                        targetState = displayMessage,
                        transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(150)) },
                        label = "heroMessage",
                    ) { msg ->
                        Text(
                            text = msg,
                            style = MaterialTheme.typography.bodySmall,
                            color = colors.textSecondary,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }

                // 边框状态微型胶囊
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = softBgColor,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(6.dp)
                                .clip(CircleShape)
                                .background(accentColor),
                        )
                        Text(
                            text = borderBadge,
                            style = MaterialTheme.typography.labelSmall,
                            color = accentColor,
                        )
                    }
                }
            }

            // INTERACTIVE 暂停提示条：一键收起面板并恢复工作
            AnimatedVisibility(
                visible = state.interactive,
                enter = fadeIn(tween(220)) + expandVertically(),
                exit = fadeOut(tween(180)) + shrinkVertically(),
            ) {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = colors.amberSoft,
                    border = BorderStroke(1.dp, colors.amber.copy(alpha = 0.25f)),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "已停止帧流与手势注入",
                                style = MaterialTheme.typography.labelLarge,
                                color = colors.textPrimary,
                            )
                            Text(
                                text = "收起面板立即重同步恢复 · 10 分钟后自动续跑",
                                style = MaterialTheme.typography.bodySmall,
                                color = colors.textSecondary,
                            )
                        }
                        Button(
                            onClick = onResumeInteractive,
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = colors.amber,
                                contentColor = colors.onAmber,
                            ),
                            contentPadding = androidx.compose.foundation.layout.PaddingValues(
                                horizontal = 14.dp,
                                vertical = 8.dp,
                            ),
                        ) {
                            Text("继续", style = MaterialTheme.typography.labelLarge)
                        }
                    }
                }
            }

            // 刷理智实时进度仪表（仅在刷理智运行中或已有阶段记录时优雅展开）
            AnimatedVisibility(
                visible = state.farmMode && (state.capturing || state.farmPhase.isNotEmpty()),
                enter = fadeIn(tween(240)) + expandVertically(),
                exit = fadeOut(tween(180)) + shrinkVertically(),
            ) {
                FarmProgressStrip(
                    phase = state.farmPhase,
                    round = state.farmRound,
                    sanity = state.farmSanity,
                    accentColor = accentColor,
                )
            }
        }
    }
}

@Composable
private fun StatusBeacon(
    tone: HeroTone,
    accentColor: Color,
    softBgColor: Color,
) {
    val infiniteTransition = rememberInfiniteTransition(label = "beaconPulse")
    val pulseScale by infiniteTransition.animateFloat(
        initialValue = 0.72f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1700, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulseScale",
    )
    val pulseAlpha by infiniteTransition.animateFloat(
        initialValue = 0.36f,
        targetValue = 0.08f,
        animationSpec = infiniteRepeatable(
            animation = tween(1700, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulseAlpha",
    )

    Box(
        modifier = Modifier.size(54.dp),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(54.dp)) {
            if (tone == HeroTone.ACTIVE) {
                drawCircle(
                    color = accentColor.copy(alpha = pulseAlpha),
                    radius = (size.minDimension / 2f) * pulseScale,
                )
            }
            drawCircle(
                color = softBgColor,
                radius = size.minDimension * 0.40f,
            )
        }
        val icon = when (tone) {
            HeroTone.ACTIVE -> MowerIcons.BrandLeaf
            HeroTone.PAUSED -> MowerIcons.Pause
            HeroTone.ALERT -> MowerIcons.AlertTriangle
            HeroTone.IDLE -> MowerIcons.BrandLeaf
        }
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = accentColor,
            modifier = Modifier.size(22.dp),
        )
    }
}

@Composable
private fun FarmProgressStrip(
    phase: String,
    round: Long,
    sanity: Long,
    accentColor: Color,
) {
    val colors = MowerTheme.colors
    val phaseLabel = when (phase) {
        "nav" -> "自动导航"
        "battle" -> "代理作战中"
        "settle" -> "战后结算"
        "done" -> "已完成"
        "failsafe" -> "需人工介入"
        else -> "准备阶段"
    }

    val progress by animateFloatAsState(
        targetValue = (round.coerceIn(0L, FARM_MAX_ROUNDS_UI.toLong()).toFloat() / FARM_MAX_ROUNDS_UI),
        animationSpec = tween(420, easing = FastOutSlowInEasing),
        label = "farmProgress",
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(colors.recessed)
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = phaseLabel,
                    style = MaterialTheme.typography.labelLarge,
                    color = colors.textPrimary,
                )
                Text(
                    text = "·  第 $round / $FARM_MAX_ROUNDS_UI 轮",
                    style = MaterialTheme.typography.labelMedium.copy(
                        fontFeatureSettings = "tnum",
                    ),
                    color = colors.textSecondary,
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Icon(
                    imageVector = MowerIcons.Bolt,
                    contentDescription = null,
                    tint = accentColor,
                    modifier = Modifier.size(14.dp),
                )
                Text(
                    text = if (sanity >= 0) "$sanity" else "—",
                    style = MaterialTheme.typography.labelLarge.copy(
                        fontFeatureSettings = "tnum",
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                    ),
                    color = colors.textPrimary,
                )
                Spacer(modifier = Modifier.width(1.dp))
                Text(
                    text = "理智",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textSecondary,
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(999.dp))
                .background(colors.cardBorder),
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(progress.coerceIn(0f, 1f))
                    .height(6.dp)
                    .clip(RoundedCornerShape(999.dp))
                    .background(accentColor),
            )
        }
    }
}

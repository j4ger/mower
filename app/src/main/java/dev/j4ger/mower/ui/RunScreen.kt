package dev.j4ger.mower.ui

import android.content.Intent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.statusGlyph

/**
 * 运行页：**一键除草**。
 *
 * 视觉中心是一枚大圆按钮，状态、进度、下一步动作全在圆上——
 * 待命 = 绿色「开始除草」；运行中 = 轮次进度环 + 「暂停」；
 * 暂停 = 琥珀「继续」；收工/停机 = 「点按复位」。其余信息全部降级：
 * 告警只在出事时出现，参数收成一行摘要（点开才展开），概览与客户端
 * 选择折叠进「详情」。页面默认一屏只有：状态行 + 大圆按钮 + 停止。
 */
@Composable
fun RunScreen() {
    val activity = LocalContext.current as? dev.j4ger.mower.MainActivity
    val state by RuntimeBus.state.collectAsState()

    Column(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = Gap.l),
            verticalArrangement = Arrangement.spacedBy(Gap.m),
        ) {
            Spacer(Modifier.height(Gap.s))
            StatusHeader(state)
            state.stopHint?.let { StopNotice(state, it) }
            if (state.interactive) {
                PausedBanner(onResume = {
                    CaptureService.resumeFromInteractive()
                    activity?.finish()
                })
            }
            NotReadyRow(state, onOpenA11y = {
                activity?.startActivity(Intent(android.provider.Settings.ACTION_ACCESSIBILITY_SETTINGS))
            })
            ConfigCard(state)
            DetailsCard { activity?.selectClient(it) }
            Spacer(Modifier.height(Gap.s))
        }
        HeroAction(
            state,
            onStart = {
                // 农场模式直接进授权流程；回环模式只请求捕获
                if (state.farmMode) activity?.startFarming() else activity?.startProjectionFlow()
            },
            onStop = { activity?.let { CaptureService.stop(it) } },
            onResume = {
                CaptureService.resumeFromInteractive()
                activity?.finish()
            },
        )
    }
}

/** 顶部状态行：状态灯 + 一句话。不是卡片，让位给英雄按钮。 */
@Composable
private fun StatusHeader(state: RuntimeState) {
    val (title, sub) = statusSummary(state)
    Row(verticalAlignment = Alignment.CenterVertically) {
        StatusOrb(statusGlyph(state), stateColor(state.border), size = 44)
        Spacer(Modifier.width(Gap.m))
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 18.sp, fontWeight = FontWeight.Bold)
            Text(
                sub,
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        PhaseBadge(state.farmPhase)
    }
}

/**
 * 英雄按钮：一整块圆形，环是轮次进度，圆内是"状态字 + 下一步动作"。
 * 运行中圆环带呼吸（与悬浮光环同一节奏，两处看一眼就知道还活着）。
 */
@Composable
private fun HeroAction(
    state: RuntimeState,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onResume: () -> Unit,
) {
    val running = state.capturing && !state.interactive && state.stopHint == null
    val paused = state.interactive
    val finished = state.stopHint != null
    val color = stateColor(state.border)

    // 主按钮的语义随状态切换：这也是"一键"的实质——任何状态下圆上只有一件事可做
    data class Hero(
        val glyph: String,
        val label: String,
        val enabled: Boolean,
        val onClick: () -> Unit,
    )
    val hero = when {
        finished -> Hero("停", "已收工 · 点按复位", true, onStop)
        paused -> Hero("续", "继续除草", true, onResume)
        running -> Hero(statusGlyph(state), "暂停", true, { CaptureService.enterInteractive() })
        state.accessibilityReady ->
            if (state.farmMode) Hero("除", "开始除草", true, onStart)
            else Hero("捕", "开始捕获", true, onStart)
        else -> Hero("!", "无障碍未开启", false, {})
    }

    val progress = if (state.maxRounds > 0) {
        (state.farmRound.toFloat() / state.maxRounds).coerceIn(0f, 1f)
    } else {
        0f
    }
    val pulse = rememberInfiniteTransition(label = "hero").animateFloat(
        initialValue = 0.35f,
        targetValue = 0.8f,
        animationSpec = infiniteRepeatable(tween(1600), RepeatMode.Reverse),
        label = "ring",
    )
    val ringAlpha = if (running) pulse.value else 0.35f

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.background)
            .padding(top = Gap.m, bottom = Gap.l),
    ) {
        Box(contentAlignment = Alignment.Center, modifier = Modifier.size(216.dp)) {
            Canvas(modifier = Modifier.size(216.dp).graphicsLayer { alpha = ringAlpha }) {
                val stroke = 10.dp.toPx()
                drawArc(
                    color = color,
                    startAngle = -90f,
                    sweepAngle = 360f,
                    useCenter = false,
                    style = Stroke(width = stroke, cap = androidx.compose.ui.graphics.StrokeCap.Round),
                )
                if (progress > 0f) {
                    drawArc(
                        color = color,
                        startAngle = -90f,
                        sweepAngle = 360f * progress,
                        useCenter = false,
                        style = Stroke(width = stroke, cap = androidx.compose.ui.graphics.StrokeCap.Round),
                    )
                }
            }
            Surface(
                onClick = hero.onClick,
                enabled = hero.enabled,
                shape = CircleShape,
                color = MaterialTheme.colorScheme.surface,
                border = androidx.compose.foundation.BorderStroke(2.dp, color),
                modifier = Modifier.size(164.dp),
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center,
                    modifier = Modifier.padding(Gap.l),
                ) {
                    Text(
                        hero.glyph,
                        fontSize = 44.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (hero.enabled) color else MaterialTheme.colorScheme.outline,
                    )
                    Spacer(Modifier.height(Gap.s))
                    Text(
                        hero.label,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.SemiBold,
                        textAlign = TextAlign.Center,
                        color = if (hero.enabled) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (running && state.maxRounds > 0) {
                        Spacer(Modifier.height(Gap.xs))
                        Text(
                            "第 ${state.farmRound}/${state.maxRounds} 轮",
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }
        if (state.capturing && !finished) {
            TextButton(onClick = onStop) {
                Text(
                    "停止除草",
                    fontSize = 13.sp,
                    color = MaterialTheme.colorScheme.error,
                )
            }
        }
    }
}

/**
 * 停机说明：**原因 + 下一步动作**（文案来自 Rust 侧的类型化 StopReason）。
 * 正常收工用中性色、故障用警示色——免得"理智跑完"和"认不出屏幕"长得一样。
 */
@Composable
private fun StopNotice(state: RuntimeState, hint: String) {
    val warn = state.farmPhase == "failsafe"
    SectionCard(title = if (warn) "已停机（需处理）" else "已收工") {
        Text(hint, fontSize = 13.sp)
        Text(
            "现场已落盘：fail_*.txt + 最近几帧（mowerctl.sh fail 可拉取）",
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (state.stopReason != null) {
            Text(
                "原因代码 ${state.stopReason}",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.error.copy(alpha = 0.8f),
            )
        }
    }
}

/** 就绪检查：**只在缺项时出现**（全就绪时一块都不显示，保持主页干净）。 */
@Composable
private fun NotReadyRow(state: RuntimeState, onOpenA11y: () -> Unit) {
    val needA11y = !state.accessibilityReady
    val needAssets = state.farmMode && !state.farmAvailable
    if (!needA11y && !needAssets) return
    SectionCard(title = "还差这些才能开工") {
        Row(horizontalArrangement = Arrangement.spacedBy(Gap.s)) {
            if (needA11y) ReadinessPill("无障碍", false, onOpenA11y)
            if (needAssets) ReadinessPill("感知素材", false, null)
        }
        Text(
            if (needA11y) "无障碍是注入通道；未开启时不会执行任何动作"
            else "缺感知素材时农场拒绝启动（宁停不乱点）",
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** 出战设置：折叠成一行摘要，点开才是步进行；运行中禁用（改的是下次启动）。 */
@Composable
private fun ConfigCard(state: RuntimeState) {
    var open by remember { mutableStateOf(false) }
    ExpandableCard(
        title = if (state.farmMode) "刷理智 1-7 · 出战设置" else "帧回环（未启用农场）",
        summary = "入场理智 ${state.sanityInput} · ${state.maxRounds} 轮 · 批次 ×${state.batchSize}",
        expanded = open,
        onToggle = { open = !open },
    ) {
        val running = state.capturing
        StepperRow(
            label = "入场理智",
            value = state.sanityInput,
            hint = "按实际值填；不足自动收工",
            enabled = !running,
            range = 0..999,
        ) { RuntimeBus.update { s -> s.copy(sanityInput = it) } }
        StepperRow(
            label = "最大轮数",
            value = state.maxRounds,
            hint = "跑满即正常收工",
            enabled = !running,
            range = 1..99,
        ) { RuntimeBus.update { s -> s.copy(maxRounds = it) } }
        StepperRow(
            label = "批次次数",
            value = state.batchSize,
            hint = if (state.batchSize > 1) "游戏内置连续作战；需已开「代理指挥」"
            else "1 = 逐轮（不用游戏批量）",
            enabled = !running,
            range = 1..10,
        ) { RuntimeBus.update { s -> s.copy(batchSize = it) } }
        if (running) {
            Text(
                "参数在下次启动生效（建流时已固化）",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/** 详情：联调数字与客户端选择，收进折叠卡片，正常使用时一眼略过。 */
@Composable
private fun DetailsCard(onSelectClient: (GameLauncher.Client) -> Unit) {
    val state by RuntimeBus.state.collectAsState()
    var open by remember { mutableStateOf(false) }
    if (state.clientChoices.isEmpty() && state.lastDumpPath.isEmpty() && state.framesProcessed == 0L) {
        // 还没跑过且无选择项：详情卡没内容，干脆不出现
        return
    }
    ExpandableCard(
        title = "详情",
        summary = "识别屏 ${state.lastScreen ?: "—"} · ${state.framesProcessed} 帧 · ${state.tapsDispatched} 次点击",
        expanded = open,
        onToggle = { open = !open },
    ) {
        InfoRow("识别屏", state.lastScreen ?: "—", emphasized = true)
        InfoRow("最近动作", state.lastAction)
        InfoRow(
            "帧 / 点击",
            "${state.framesProcessed} 帧 · ${state.tapsDispatched} 次点击" +
                if (state.frameSize.isNotEmpty()) " · ${state.frameSize}" else "",
        )
        if (state.lastDumpPath.isNotEmpty()) {
            HorizontalDivider()
            InfoRow("最近转储", state.lastDumpPath.substringAfterLast('/'))
        }
        if (state.clientChoices.isNotEmpty()) {
            HorizontalDivider()
            state.clientChoices.forEach { client ->
                OutlinedButton(
                    onClick = { onSelectClient(client) },
                    modifier = Modifier.fillMaxWidth(),
                ) { Text("启动${client.label}") }
            }
        }
    }
}

/** 面板展开即暂停（plan §4.2）：这条横幅解释"为什么现在是停着的"。 */
@Composable
private fun PausedBanner(onResume: () -> Unit) {
    SectionCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text("已暂停 · 面板交互中", fontSize = 14.sp, fontWeight = FontWeight.Bold)
                Text(
                    "帧流已关断，手势已取消——收起面板即继续并重同步",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            OutlinedButton(onResume) { Text("收起并继续") }
        }
    }
}

@Composable
private fun PhaseBadge(phase: String) {
    val (label, tint) = when (phase) {
        "nav" -> "导航" to MaterialTheme.colorScheme.primary
        "wait" -> "战斗" to MaterialTheme.colorScheme.primary
        "dismiss" -> "结算" to MaterialTheme.colorScheme.secondary
        "done" -> "完成" to MaterialTheme.colorScheme.primary
        "failsafe" -> "停机" to MaterialTheme.colorScheme.error
        else -> "待命" to MaterialTheme.colorScheme.outline
    }
    Text(
        label,
        fontSize = 11.sp,
        color = tint,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(start = Gap.s),
    )
}

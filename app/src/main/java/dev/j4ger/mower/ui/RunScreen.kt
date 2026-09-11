package dev.j4ger.mower.ui

import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.statusGlyph

/**
 * 运行页：**一屏回答三个问题**——现在在做什么、准备好了吗、接下来点什么。
 *
 * 布局按这个顺序分三层：顶部"在做什么"（状态主视觉，占最大权重）→ 中部"准备好了吗"
 * （就绪胶囊 + 任务参数 + 概览）→ 底部固定的主操作条。主操作条不放进滚动区，
 * 所以无论内容多少，开始/停止永远在同一位置——这是这一版最主要的交互改动。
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
                .padding(horizontal = Gap.l, vertical = Gap.m),
            verticalArrangement = Arrangement.spacedBy(Gap.m),
        ) {
            if (state.interactive) {
                PausedBanner(onResume = {
                    CaptureService.resumeFromInteractive()
                    activity?.finish()
                })
            }
            StatusHero(state)
            state.stopHint?.let { StopNotice(state, it) }
            ReadinessRow(state, onOpenA11y = {
                activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            })
            TaskCard(state)
            OverviewCard(state)
            if (state.clientChoices.isNotEmpty()) {
                ClientChooser(state.clientChoices) { activity?.selectClient(it) }
            }
            Spacer(Modifier.width(Gap.s))
        }

        PrimaryActionBar(
            state,
            onStart = {
                // 农场模式直接进授权流程；回环模式只请求捕获
                if (state.farmMode) activity?.startFarming() else activity?.startProjectionFlow()
            },
            onStop = { activity?.let { CaptureService.stop(it) } },
        )
    }
}

/** 状态主视觉：状态灯 + 一句话 + 关键数字。整页最大的信息块。 */
@Composable
private fun StatusHero(state: RuntimeState) {
    val (title, sub) = statusSummary(state)
    SectionCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            StatusOrb(statusGlyph(state), stateColor(state.border))
            Spacer(Modifier.width(Gap.l))
            Column(modifier = Modifier.weight(1f)) {
                Text(title, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                Text(
                    sub,
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            PhaseBadge(state.farmPhase)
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
    val tint = if (warn) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary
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
                color = tint.copy(alpha = 0.8f),
            )
        }
    }
}

/** 就绪检查：胶囊并排；未就绪的胶囊可直接点去处理。 */
@Composable
private fun ReadinessRow(state: RuntimeState, onOpenA11y: () -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(Gap.s)) {
        Row(horizontalArrangement = Arrangement.spacedBy(Gap.s)) {
            ReadinessPill("无障碍", state.accessibilityReady, onOpenA11y)
            ReadinessPill("捕获", state.capturing)
            ReadinessPill("感知素材", state.farmAvailable)
        }
        if (!state.accessibilityReady) {
            Text(
                "无障碍是注入与状态边框的前置通道；未开启时不会执行任何动作",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/** 任务与参数：参数只在未运行时可改（改的是"下次启动"的值）。 */
@Composable
private fun TaskCard(state: RuntimeState) {
    val running = state.capturing
    SectionCard(
        title = if (state.farmMode) "刷理智 1-7" else "帧回环（未启用农场）",
        subtitle = if (state.farmMode) "重复通关 · 按屏幕目标导航 · 每轮 -6 理智"
        else "仅验证采集与注入通道",
    ) {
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

/** 概览：联调用的数字，正常使用时可以一眼略过，故放最下面、字号最小。 */
@Composable
private fun OverviewCard(state: RuntimeState) {
    SectionCard(title = "概览") {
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
    }
}

/** 主操作条：固定在底部，位置不随内容滚动。 */
@Composable
private fun PrimaryActionBar(state: RuntimeState, onStart: () -> Unit, onStop: () -> Unit) {
    Column {
        HorizontalDivider()
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = Gap.l, vertical = Gap.m),
            horizontalArrangement = Arrangement.spacedBy(Gap.m),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Button(
                onClick = onStart,
                enabled = !state.capturing && state.accessibilityReady,
                modifier = Modifier.weight(1f),
            ) {
                Text(if (state.farmMode) "开始除草" else "开始捕获", fontSize = 15.sp)
            }
            OutlinedButton(
                onClick = onStop,
                enabled = state.capturing,
                colors = ButtonDefaults.outlinedButtonColors(
                    contentColor = MaterialTheme.colorScheme.error,
                ),
            ) { Text("停止") }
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
            Button(onClick = onResume) { Text("收起并继续") }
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

/** 多客户端待选（官服/B服/国际服同装时）。 */
@Composable
private fun ClientChooser(clients: List<GameLauncher.Client>, onSelect: (GameLauncher.Client) -> Unit) {
    SectionCard(title = "选择客户端") {
        clients.forEach { client ->
            OutlinedButton(
                onClick = { onSelect(client) },
                modifier = Modifier.fillMaxWidth(),
            ) { Text("启动${client.label}") }
        }
    }
}

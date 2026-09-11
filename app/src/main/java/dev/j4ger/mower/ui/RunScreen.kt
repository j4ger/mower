package dev.j4ger.mower.ui

import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.phaseLabel

/**
 * 运行页：状态一屏可见（阶段/轮数/理智/识别屏），主操作置底。
 * 面板展开即暂停（onResume → INTERACTIVE），所以这里看到的都是安全快照。
 */
@Composable
fun RunScreen() {
    val activity = LocalContext.current as? dev.j4ger.mower.MainActivity
    val state by RuntimeBus.state.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (state.interactive) InteractiveBanner(onResume = {
            CaptureService.resumeFromInteractive()
            activity?.finish()
        })

        StatusCard(state)
        if (state.stopHint != null) StopCard(state)
        ReadinessCard(state, onOpenA11y = {
            activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        })

        if (!state.capturing) TaskCard(state)

        if (state.clientChoices.isNotEmpty()) ClientChooser(state.clientChoices) {
            activity?.selectClient(it)
        }

        StartStopRow(
            state,
            onStart = {
                if (state.farmMode) activity?.startFarming() else activity?.startProjectionFlow()
            },
            onStop = { activity?.let { CaptureService.stop(it) } },
        )

        Text(
            "流程：开启无障碍服务 → 设定理智与轮数 → 开始除草（前台授权捕获）→ 自动拉起游戏。" +
                "运行中展开本面板即暂停（帧流关断），收起继续并重同步。",
            fontSize = 11.sp,
            lineHeight = 16.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** INTERACTIVE 横幅：面板展开期间 bot 必然处于暂停，给显眼提示与恢复出口。 */
@Composable
private fun InteractiveBanner(onResume: () -> Unit) {
    Surface(
        color = MaterialTheme.colorScheme.secondaryContainer,
        shape = MaterialTheme.shapes.medium,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("已暂停 · 面板交互中", fontWeight = FontWeight.Bold, fontSize = 15.sp)
                Text(
                    "帧流已关断、手势已取消；收起面板继续工作（10 分钟无操作自动恢复）",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Button(onClick = onResume) { Text("收起并继续") }
        }
    }
}

@Composable
private fun StatusCard(state: RuntimeState) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                StatusDot(state)
                Text(state.message, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            }

            if (state.farmMode) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    PhaseBadge(state.farmPhase)
                    val sanity = if (state.farmSanity >= 0) state.farmSanity.toString() else "?"
                    Text(
                        "第 ${state.farmRound}/${state.maxRounds} 轮 · 理智 $sanity",
                        fontSize = 14.sp,
                    )
                }
                LinearProgressIndicator(
                    progress = { if (state.maxRounds > 0) (state.farmRound.toFloat() / state.maxRounds).coerceIn(0f, 1f) else 0f },
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline)

            InfoRow("屏幕识别", when {
                state.lastScreen != null -> state.lastScreen
                state.capturing -> "未识别（UNKNOWN）"
                else -> "—"
            })
            InfoRow(
                "帧 / 点击",
                buildString {
                    append(if (state.frameSize.isEmpty()) "—" else state.frameSize)
                    append(" · ${state.framesProcessed} 帧 · ${state.tapsDispatched} 次点击")
                },
            )
            if (!state.farmMode) {
                InfoRow("差分", "静止 ${state.stillFrames} 帧 · 变化率 %.4f".format(state.lastChangedRatio))
                InfoRow("上次动作", state.lastAction)
            }
            if (state.targetHidden) {
                InfoRow("挂起", "目标不可见（熄屏）——亮屏自动重同步恢复")
            }
        }
    }
}

/** 运行状态圆点：与边框四态同色系，面板内一眼对照。 */
@Composable
private fun StatusDot(state: RuntimeState) {
    val color = when (state.border) {
        BorderMode.MOWING -> MaterialTheme.colorScheme.primary
        BorderMode.DETOUR -> MaterialTheme.colorScheme.secondary
        BorderMode.FAIL_SAFE -> MaterialTheme.colorScheme.error
        BorderMode.IDLE -> MaterialTheme.colorScheme.outline
    }
    androidx.compose.foundation.layout.Box(
        modifier = Modifier
            .size(12.dp)
            .background(color, CircleShape),
    )
}

@Composable
private fun PhaseBadge(phase: String) {
    val (label, bg) = when (phase) {
        "nav" -> phaseLabel(phase) to MaterialTheme.colorScheme.primaryContainer
        "wait" -> phaseLabel(phase) to MaterialTheme.colorScheme.surfaceVariant
        "dismiss" -> phaseLabel(phase) to MaterialTheme.colorScheme.secondaryContainer
        "done" -> phaseLabel(phase) to MaterialTheme.colorScheme.primaryContainer
        "failsafe" -> phaseLabel(phase) to MaterialTheme.colorScheme.error
        else -> "待命" to MaterialTheme.colorScheme.surfaceVariant
    }
    val fg = if (phase == "failsafe") Color(0xFF14171A) else MaterialTheme.colorScheme.onSurface
    Surface(color = bg, shape = MaterialTheme.shapes.small) {
        Text(label, fontSize = 12.sp, color = fg, modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp))
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(label, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size(width = 64.dp, height = 16.dp))
        Text(value, fontSize = 12.sp, modifier = Modifier.weight(1f))
    }
}


/**
 * 停机卡：把"为什么停"和"该怎么办"直接摊在面板上。
 *
 * 原因与提示都来自 Rust 侧的类型化 StopReason（单一真相源），面板只负责呈现：
 * 正常收工（done）用中性色，故障停机（failsafe）用警示色——以免"理智跑完收工"
 * 和"认不出屏幕停机"长得一样。
 */
@Composable
private fun StopCard(state: RuntimeState) {
    val warn = state.farmPhase == "failsafe"
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
            Text(
                if (warn) "已停机（需处理）" else "已收工",
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
                color = if (warn) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
            )
            Spacer(modifier = Modifier.padding(top = 4.dp))
            Text(state.stopHint ?: "", fontSize = 12.sp)
            Text(
                "现场已落盘：fail_*.txt + 最近几帧（mowerctl.sh fail 可拉取）",
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
@Composable
private fun ReadinessCard(state: RuntimeState, onOpenA11y: () -> Unit) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                if (state.accessibilityReady) "✓" else "!",
                color = if (state.accessibilityReady) MaterialTheme.colorScheme.primary
                else MaterialTheme.colorScheme.secondary,
                fontWeight = FontWeight.Bold,
                fontSize = 18.sp,
            )
            Column(modifier = Modifier.weight(1f).padding(start = 12.dp)) {
                Text(
                    if (state.accessibilityReady) "无障碍通道已就绪" else "无障碍服务未开启",
                    fontSize = 14.sp,
                )
                Text(
                    "注入点击/滑动与状态边框的通道，必须先开启",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (!state.accessibilityReady) {
                OutlinedButton(onClick = onOpenA11y) { Text("去开启") }
            }
        }
    }
}

/** 任务参数卡：启动后锁定（FarmConfig 建流时一次性读取）。 */
@Composable
private fun TaskCard(state: RuntimeState) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("刷理智模式", fontSize = 15.sp)
                    Text(
                        "1-7 重复通关 · 按屏幕指纹导航${if (state.farmAvailable || !state.capturing) "" else "（指纹库缺失，将降级回环）"}",
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = state.farmMode,
                    onCheckedChange = { checked -> RuntimeBus.update { it.copy(farmMode = checked) } },
                )
            }
            if (state.farmMode) {
                NumberField(
                    label = "入场理智",
                    value = state.sanityInput,
                    suffix = "每轮 -6，不足自动收工",
                    onCommit = { v -> RuntimeBus.update { it.copy(sanityInput = v.coerceIn(0, 999)) } },
                )
                NumberField(
                    label = "最大轮数",
                    value = state.maxRounds,
                    suffix = "验收基线 10 轮",
                    onCommit = { v -> RuntimeBus.update { it.copy(maxRounds = v.coerceIn(1, 99)) } },
                )
            }
        }
    }
}

/** 数字输入：允许编辑中间态（空串/部分输入），仅提交合法值。 */
@Composable
private fun NumberField(label: String, value: Int, suffix: String, onCommit: (Int) -> Unit) {
    var text by remember(value) { mutableStateOf(value.toString()) }
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        OutlinedTextField(
            value = text,
            onValueChange = { v ->
                text = v.filter { it.isDigit() }.take(3)
                text.toIntOrNull()?.let(onCommit)
            },
            label = { Text(label) },
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            modifier = Modifier.size(width = 120.dp, height = 64.dp),
        )
        Text(suffix, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun ClientChooser(clients: List<GameLauncher.Client>, onSelect: (GameLauncher.Client) -> Unit) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("检测到多个明日方舟客户端：", fontSize = 14.sp)
            clients.forEach { client ->
                OutlinedButton(onClick = { onSelect(client) }, modifier = Modifier.fillMaxWidth()) {
                    Text("启动${client.label}")
                }
            }
        }
    }
}

@Composable
private fun StartStopRow(state: RuntimeState, onStart: () -> Unit, onStop: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Button(
            onClick = onStart,
            enabled = !state.capturing,
            modifier = Modifier.weight(1f),
        ) {
            Text(if (state.capturing) "除草中…" else if (state.farmMode) "开始除草" else "开始捕获")
        }
        OutlinedButton(
            onClick = onStop,
            enabled = state.capturing,
            modifier = Modifier.weight(1f),
        ) { Text("停止") }
    }
}

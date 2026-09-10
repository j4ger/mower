package dev.j4ger.mower.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.LogLine
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.capture.CaptureService
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 调试页：真机联调工作台。手动动作走与生产同一无障碍通道；
 * 事件流水是 FSM 决策的机内视角（与 logcat 同源，省去连线也能看）。
 */
@Composable
fun DebugScreen() {
    val state by RuntimeBus.state.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ManualActionsCard(state)
        EventFeedCard(state.events, Modifier.weight(1f))
        CliCheatsheetCard()
    }
}

@Composable
private fun ManualActionsCard(state: dev.j4ger.mower.RuntimeState) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("手动动作（无障碍通道直注）", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { tapCenter() }) { Text("点中心") }
                OutlinedButton(onClick = { MowerAccessibilityService.instance?.globalBack() }) { Text("返回键") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { CaptureService.enterInteractive() }, enabled = state.capturing && !state.interactive) {
                    Text("暂停")
                }
                OutlinedButton(onClick = { CaptureService.resumeFromInteractive() }, enabled = state.interactive) {
                    Text("恢复")
                }
                OutlinedButton(onClick = { CaptureService.dumpNextFrame() }, enabled = state.capturing) {
                    Text("转储帧")
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(
                    checked = state.testHeartbeat,
                    onCheckedChange = { checked ->
                        RuntimeBus.update { it.copy(testHeartbeat = checked) }
                        CaptureService.setHeartbeat(checked)
                    },
                    enabled = !state.farmMode,
                )
                Column(modifier = Modifier.padding(start = 8.dp)) {
                    Text("心跳点击（回环模式）", fontSize = 13.sp)
                    Text("静止约 2.5s 后点屏幕中心，验证注入链路", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

private fun tapCenter() {
    val s = RuntimeBus.state.value
    val svc = MowerAccessibilityService.instance ?: run {
        RuntimeBus.log("手动点击失败：无障碍不可用")
        return
    }
    if (s.screenW > 0 && s.screenH > 0) svc.tapNow(s.screenW / 2, s.screenH / 2)
    else RuntimeBus.log("手动点击失败：屏幕尺寸未知（先启动一次捕获）")
}

/** 事件流水：最新在上，等宽字体对齐时间戳。 */
@Composable
private fun EventFeedCard(events: List<LogLine>, modifier: Modifier) {
    ElevatedCard(modifier = modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                "事件流水（最近 ${events.size} 条）",
                fontSize = 14.sp,
                fontWeight = FontWeight.SemiBold,
            )
            val fmt = SimpleDateFormat("HH:mm:ss", Locale.getDefault())
            LazyColumn(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                items(events.asReversed()) { line ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            fmt.format(Date(line.at)),
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Text(
                            line.text,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CliCheatsheetCard() {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text("CLI 速查（宿主机 adb 直达）", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Text(
                """
                mowerctl.sh status    状态快照（阶段/轮数/识别屏）
                mowerctl.sh screen    当前识别屏 + 最近决策
                mowerctl.sh events    机内事件流水（本页同源）
                mowerctl.sh sanity 171|rounds 3|farm_on|farm_off
                mowerctl.sh pause|resume|dump|tap x y|back|stop
                mowerctl.sh a11y      检查/恢复无障碍（MIUI 抢占）
                """.trimIndent(),
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                lineHeight = 16.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.LogLine
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.capture.CaptureService
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 调试页：真机联调工作台。三个固定段（手动动作 / 感知素材 / 事件流水），
 * 流水吃掉剩余高度——它是这一页的主角。
 *
 * 手动动作走**与生产同一条**无障碍通道，不另开调试旁路：调试时验到的行为就是生产行为。
 */
@Composable
fun DebugScreen() {
    val state by RuntimeBus.state.collectAsState()
    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.US) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = Gap.l, vertical = Gap.m),
        verticalArrangement = Arrangement.spacedBy(Gap.m),
    ) {
        ManualActionsCard(state)
        PerceptionCard(state)
        EventFeedCard(state.events, fmt, modifier = Modifier.weight(1f))
    }
}

@Composable
private fun ManualActionsCard(state: RuntimeState) {
    SectionCard(
        title = "手动动作",
        subtitle = "与生产同一条无障碍通道；面板展开时帧流已停，动作仍可注入",
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            OutlinedButton(
                onClick = { MowerAccessibilityService.instance?.globalBack() },
                modifier = Modifier.weight(1f),
            ) { Text("返回键", fontSize = 13.sp) }
            OutlinedButton(
                onClick = { CaptureService.dumpNextFrame() },
                modifier = Modifier.weight(1f),
            ) { Text("转储帧", fontSize = 13.sp) }
            OutlinedButton(
                onClick = { CaptureService.reloadFarm() },
                modifier = Modifier.weight(1f),
            ) { Text("重建农场", fontSize = 13.sp) }
        }
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            OutlinedButton(
                onClick = { CaptureService.enterInteractive() },
                enabled = state.capturing && !state.interactive,
                modifier = Modifier.weight(1f),
            ) { Text("暂停", fontSize = 13.sp) }
            OutlinedButton(
                onClick = { CaptureService.resumeFromInteractive() },
                enabled = state.interactive,
                modifier = Modifier.weight(1f),
            ) { Text("继续（重同步）", fontSize = 13.sp) }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text("回环心跳（M1）", fontSize = 13.sp)
                Text(
                    "连续静止约 2.5s 点屏幕中心；仅验证帧差与注入",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Switch(
                checked = state.testHeartbeat,
                onCheckedChange = { CaptureService.setHeartbeat(it) },
            )
        }
        Text(
            "最近动作：${state.lastAction}",
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** 感知引擎状态：v2 默认运行内置 MowerUIEncoder v1.1 + 异步 PP-OCRv4。 */
@Composable
private fun PerceptionCard(state: RuntimeState) {
    SectionCard(title = "感知引擎 · v2", subtitle = "离线视觉编码器 + 后台异步 OCR") {
        InfoRow(
            "推理后端",
            state.assetSummary.ifEmpty { if (state.farmAvailable) "UiEncoder v1.1 + PP-OCRv4" else "未就绪" },
            emphasized = true,
        )
        InfoRow("识别屏", state.lastScreen ?: "—")
        InfoRow("帧尺寸", state.frameSize.ifEmpty { "—" })
        if (state.lastDumpPath.isNotEmpty()) {
            InfoRow("最近转储", state.lastDumpPath)
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text("影子模式（只识别不点屏）", fontSize = 13.sp)
                Text(
                    "开启后正常跑状态识别与高危检测并写日志，绝不注入点击",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Switch(
                checked = state.uiShadowMode,
                onCheckedChange = { checked ->
                    RuntimeBus.update { it.copy(uiShadowMode = checked) }
                    CaptureService.reloadFarm()
                },
            )
        }
        Text(
            "支持外部 overlay_prototypes.json 增量热覆盖与日常计划免重加载热更",
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** 事件流水：倒序——最新一条永远在视线里。 */
@Composable
private fun EventFeedCard(events: List<LogLine>, fmt: SimpleDateFormat, modifier: Modifier) {
    SectionCard(
        title = "事件流水",
        subtitle = "机内决策视角（CLI events 同源）；最多保留 ${RuntimeBus.MAX_EVENTS} 条",
        trailing = {
            OutlinedButton(onClick = { RuntimeBus.clearEvents() }) { Text("清空", fontSize = 12.sp) }
        },
        modifier = modifier,
    ) {
        if (events.isEmpty()) {
            Text(
                "（暂无事件）",
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(280.dp),
                verticalArrangement = Arrangement.spacedBy(Gap.xs),
            ) {
                items(events.asReversed()) { line ->
                    Row {
                        Text(
                            fmt.format(Date(line.at)),
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Text(
                            line.text,
                            fontSize = 12.sp,
                            fontFamily = FontFamily.Monospace,
                            modifier = Modifier.padding(start = Gap.s),
                        )
                    }
                }
            }
        }
    }
}

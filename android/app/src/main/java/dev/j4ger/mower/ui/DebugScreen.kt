package dev.j4ger.mower.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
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
 * 调试与日志工作台（从「设置 → 调试与日志」进入，主屏零打扰）。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DebugScreen(onBack: () -> Unit) {
    val state by RuntimeBus.state.collectAsState()
    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.US) }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "返回")
                    }
                },
                title = { Text("调试与日志", style = MaterialTheme.typography.titleLarge) },
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = Gap.l, vertical = Gap.s),
            verticalArrangement = Arrangement.spacedBy(Gap.m),
        ) {
            ManualActionsCard(state)
            PerceptionCard(state)
            EventFeedCard(state.events, fmt, modifier = Modifier.weight(1f))
        }
    }
}

@Composable
private fun ManualActionsCard(state: RuntimeState) {
    SectionCard(title = "手动动作") {
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            FilledTonalButton(
                onClick = { MowerAccessibilityService.instance?.globalBack() },
                modifier = Modifier.weight(1f),
            ) { Text("返回键", fontSize = 13.sp) }
            FilledTonalButton(
                onClick = { CaptureService.dumpNextFrame() },
                modifier = Modifier.weight(1f),
            ) { Text("转储帧", fontSize = 13.sp) }
            FilledTonalButton(
                onClick = { CaptureService.reloadFarm() },
                modifier = Modifier.weight(1f),
            ) { Text("热更计划", fontSize = 13.sp) }
        }
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            FilledTonalButton(
                onClick = { CaptureService.enterInteractive() },
                enabled = state.capturing && !state.interactive,
                modifier = Modifier.weight(1f),
            ) { Text("暂停", fontSize = 13.sp) }
            FilledTonalButton(
                onClick = { CaptureService.resumeFromInteractive() },
                enabled = state.interactive,
                modifier = Modifier.weight(1f),
            ) { Text("继续", fontSize = 13.sp) }
        }
        InfoRow("最近动作", state.lastAction)
    }
}

@Composable
private fun PerceptionCard(state: RuntimeState) {
    SectionCard(title = "感知引擎") {
        InfoRow(
            "推理后端",
            state.assetSummary.ifEmpty { if (state.farmAvailable) "UiEncoder v1.2 + PP-OCRv4" else "未就绪" },
            emphasized = true,
        )
        InfoRow("识别屏", state.lastScreen ?: "—")
        InfoRow("帧尺寸", state.frameSize.ifEmpty { "—" })
        if (state.lastDumpPath.isNotEmpty()) {
            InfoRow("最近转储", state.lastDumpPath.substringAfterLast('/'))
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                "影子模式（只识别不点屏）",
                fontSize = 13.sp,
                modifier = Modifier.weight(1f),
            )
            Switch(
                checked = state.uiShadowMode,
                onCheckedChange = { checked ->
                    RuntimeBus.update { it.copy(uiShadowMode = checked) }
                    CaptureService.reloadFarm()
                },
            )
        }
    }
}

@Composable
private fun EventFeedCard(events: List<LogLine>, fmt: SimpleDateFormat, modifier: Modifier) {
    SectionCard(
        title = "事件流水",
        trailing = {
            TextButton(onClick = { RuntimeBus.clearEvents() }) { Text("清空", fontSize = 12.sp) }
        },
        modifier = modifier,
    ) {
        if (events.isEmpty()) {
            Text(
                "暂无事件",
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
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

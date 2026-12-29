package dev.j4ger.mower.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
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
 * 调试工具页（瑞士编辑志风格，从「设置 → 调试工具」进入）。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DebugScreen(onBack: () -> Unit) {
    val swiss = SwissTokens.current
    val state by RuntimeBus.state.collectAsState()
    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.US) }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            Column {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background,
                    ),
                    navigationIcon = {
                        IconButton(onClick = onBack) {
                            Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "返回")
                        }
                    },
                    title = { Text("调试工具", style = MaterialTheme.typography.titleLarge) },
                )
                HorizontalDivider(thickness = swiss.ruleThin, color = swiss.rule)
            }
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = Gap.l, vertical = Gap.m),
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
    val swiss = SwissTokens.current
    val actionPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp)
    SectionCard(title = "动作") {
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            OutlinedButton(
                onClick = { MowerAccessibilityService.instance?.globalBack() },
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleBold, swiss.rule),
                contentPadding = actionPadding,
                modifier = Modifier.weight(1f),
            ) { Text("返回", fontSize = 13.sp, fontWeight = FontWeight.Bold) }
            OutlinedButton(
                onClick = { CaptureService.dumpNextFrame() },
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleBold, swiss.rule),
                contentPadding = actionPadding,
                modifier = Modifier.weight(1f),
            ) { Text("转储帧", fontSize = 13.sp, fontWeight = FontWeight.Bold) }
            OutlinedButton(
                onClick = { CaptureService.reloadFarm() },
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleBold, swiss.rule),
                contentPadding = actionPadding,
                modifier = Modifier.weight(1f),
            ) { Text("热更", fontSize = 13.sp, fontWeight = FontWeight.Bold) }
        }
        Row(
            horizontalArrangement = Arrangement.spacedBy(Gap.s),
            modifier = Modifier.fillMaxWidth(),
        ) {
            val canPause = state.capturing && !state.interactive
            val canResume = state.interactive
            OutlinedButton(
                onClick = { CaptureService.enterInteractive() },
                enabled = canPause,
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleBold, if (canPause) swiss.rule else swiss.ruleMuted),
                contentPadding = actionPadding,
                modifier = Modifier.weight(1f),
            ) { Text("暂停", fontSize = 13.sp, fontWeight = FontWeight.Bold) }
            OutlinedButton(
                onClick = { CaptureService.resumeFromInteractive() },
                enabled = canResume,
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleBold, if (canResume) swiss.rule else swiss.ruleMuted),
                colors = ButtonDefaults.outlinedButtonColors(
                    containerColor = if (canResume) swiss.acid else MaterialTheme.colorScheme.surface,
                    contentColor = if (canResume) swiss.onAcid else MaterialTheme.colorScheme.onSurfaceVariant,
                ),
                contentPadding = actionPadding,
                modifier = Modifier.weight(1f),
            ) { Text("继续", fontSize = 13.sp, fontWeight = FontWeight.Bold) }
        }
        InfoRow("最近", state.lastAction)
    }
}

@Composable
private fun PerceptionCard(state: RuntimeState) {
    SectionCard(title = "感知") {
        InfoRow(
            "后端",
            state.assetSummary.ifEmpty { if (state.farmAvailable) "UiEncoder v1.2 + PP-OCRv4" else "未就绪" },
            emphasized = true,
        )
        InfoRow("识别屏", state.lastScreen ?: "—")
        InfoRow("尺寸", state.frameSize.ifEmpty { "—" })
        if (state.lastDumpPath.isNotEmpty()) {
            InfoRow("转储", state.lastDumpPath.substringAfterLast('/'))
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                "影子模式",
                style = MaterialTheme.typography.titleMedium,
                modifier = Modifier.weight(1f),
            )
            Switch(
                checked = state.uiShadowMode,
                colors = swissSwitchColors(),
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
    val swiss = SwissTokens.current
    SectionCard(
        title = "事件",
        trailing = {
            TextButton(onClick = { RuntimeBus.clearEvents() }) {
                Text("清空", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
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
                            style = swiss.monoNumStyle.copy(fontSize = 11.sp, fontWeight = FontWeight.Normal),
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Text(
                            line.text,
                            fontSize = 12.sp,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.padding(start = Gap.s),
                        )
                    }
                }
            }
        }
    }
}

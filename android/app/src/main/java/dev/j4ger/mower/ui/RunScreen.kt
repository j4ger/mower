package dev.j4ger.mower.ui

import android.content.Intent
import android.os.Build
import android.provider.Settings
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.rounded.List
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.AttentionUi
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.MowerPrefs
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.TaskReportUi
import dev.j4ger.mower.capture.CaptureService
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val QUICK_STAGES = listOf("" to "上次", "1-7" to "1-7", "CE-6" to "CE-6", "LS-6" to "LS-6", "AP-5" to "AP-5")

private enum class ActiveSheet { NONE, PLAN, RECORDS, SETTINGS }

/**
 * 极简单屏 Material You 主控台：
 * 每天高频操作（选关 + 开始除草）常驻一屏；低频日常开关、历史记录、外观与调试统一下沉到 BottomSheet。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RunScreen(onOpenDebug: () -> Unit) {
    val context = LocalContext.current
    val activity = context as? MainActivity
    val state by RuntimeBus.state.collectAsState()
    var activeSheet by remember { mutableStateOf(ActiveSheet.NONE) }

    val running = state.capturing && !state.interactive && state.stopHint == null
    val paused = state.interactive
    val finished = state.stopHint != null

    val saveAndUpdate: ((RuntimeState) -> RuntimeState) -> Unit = { transform ->
        RuntimeBus.update(transform)
        MowerPrefs.saveConfig(context)
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
                title = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Text(
                            "除草机",
                            style = MaterialTheme.typography.headlineMedium,
                            color = MaterialTheme.colorScheme.onBackground,
                        )
                        StatusDot(state)
                    }
                },
                actions = {
                    FilledTonalIconButton(
                        onClick = { activeSheet = ActiveSheet.RECORDS },
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                        ),
                    ) {
                        Icon(
                            Icons.AutoMirrored.Rounded.List,
                            contentDescription = "历史记录",
                            modifier = Modifier.size(20.dp),
                        )
                    }
                    Spacer(Modifier.width(4.dp))
                    FilledTonalIconButton(
                        onClick = { activeSheet = ActiveSheet.SETTINGS },
                        colors = IconButtonDefaults.filledTonalIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                        ),
                    ) {
                        Icon(
                            Icons.Rounded.Settings,
                            contentDescription = "设置",
                            modifier = Modifier.size(20.dp),
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                },
            )
        },
        bottomBar = {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 14.dp),
                contentAlignment = Alignment.Center,
            ) {
                BottomPrimaryBar(
                    state = state,
                    running = running,
                    paused = paused,
                    finished = finished,
                    onStart = {
                        if (state.farmMode) activity?.startFarming()
                        else activity?.startProjectionFlow()
                    },
                    onPause = { CaptureService.enterInteractive() },
                    onResume = {
                        CaptureService.resumeFromInteractive()
                        activity?.finish()
                    },
                    onStop = { activity?.let { CaptureService.stop(it) } },
                    onOpenA11y = {
                        activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    },
                    modifier = Modifier.widthIn(max = 520.dp),
                )
            }
        },
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding),
            contentAlignment = Alignment.TopCenter,
        ) {
            Column(
                modifier = Modifier
                    .widthIn(max = 520.dp)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                if (!state.accessibilityReady) {
                    PermissionBanner(
                        onOpenA11y = {
                            activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                        },
                    )
                }

                if (state.clientChoices.isNotEmpty()) {
                    ClientPickerCard(
                        clients = state.clientChoices,
                        onSelect = { activity?.selectClient(it) },
                    )
                }

                when {
                    running -> RunningHeroCard(state)
                    paused -> PausedHeroCard(state)
                    finished -> FinishedHeroCard(
                        state = state,
                        onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                        onOpenDebug = onOpenDebug,
                    )
                    else -> IdleHeroCard(
                        state = state,
                        onSelectStage = { code -> saveAndUpdate { it.copy(targetStage = code) } },
                        onOpenPlan = { activeSheet = ActiveSheet.PLAN },
                    )
                }

                if (state.attentions.isNotEmpty()) {
                    AttentionBanner(
                        items = state.attentions,
                        onDismiss = { RuntimeBus.update { it.copy(attentions = emptyList()) } },
                    )
                }
            }
        }
    }

    if (activeSheet != ActiveSheet.NONE) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet(
            onDismissRequest = { activeSheet = ActiveSheet.NONE },
            sheetState = sheetState,
            containerColor = MaterialTheme.colorScheme.background,
            shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
        ) {
            when (activeSheet) {
                ActiveSheet.PLAN -> PlanSheetContent(
                    state = state,
                    onUpdate = saveAndUpdate,
                    onClose = { activeSheet = ActiveSheet.NONE },
                )
                ActiveSheet.RECORDS -> RecordsSheetContent(
                    state = state,
                    onClearHistory = { MowerPrefs.clearHistory(context) },
                    onClose = { activeSheet = ActiveSheet.NONE },
                )
                ActiveSheet.SETTINGS -> SettingsSheetContent(
                    state = state,
                    onUpdate = saveAndUpdate,
                    onOpenDebug = {
                        activeSheet = ActiveSheet.NONE
                        onOpenDebug()
                    },
                    onClose = { activeSheet = ActiveSheet.NONE },
                )
                ActiveSheet.NONE -> Unit
            }
        }
    }
}

@Composable
private fun StatusDot(state: RuntimeState) {
    val running = state.capturing && !state.interactive && state.stopHint == null
    val color = when {
        !state.accessibilityReady -> MaterialTheme.colorScheme.error
        state.border == BorderMode.FAIL_SAFE -> MaterialTheme.colorScheme.error
        state.interactive -> MaterialTheme.colorScheme.tertiary
        running -> MaterialTheme.colorScheme.primary
        else -> MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
    }
    val pulse = rememberInfiniteTransition(label = "dot").animateFloat(
        initialValue = 0.35f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1200), RepeatMode.Reverse),
        label = "dotAlpha",
    )
    Box(
        modifier = Modifier
            .size(9.dp)
            .alpha(if (running) pulse.value else 1f)
            .clip(CircleShape)
            .background(color),
    )
}

@Composable
private fun PermissionBanner(onOpenA11y: () -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.errorContainer,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 18.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                "需开启无障碍权限",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.weight(1f),
            )
            FilledTonalButton(
                onClick = onOpenA11y,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = MaterialTheme.colorScheme.error,
                    contentColor = MaterialTheme.colorScheme.onError,
                ),
            ) { Text("去开启") }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ClientPickerCard(
    clients: List<GameLauncher.Client>,
    onSelect: (GameLauncher.Client) -> Unit,
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.secondaryContainer,
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                "选择客户端",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSecondaryContainer,
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                clients.forEach { client ->
                    Button(onClick = { onSelect(client) }) {
                        Text(client.label)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IdleHeroCard(
    state: RuntimeState,
    onSelectStage: (String) -> Unit,
    onOpenPlan: () -> Unit,
) {
    val activeLabels = buildList {
        if (state.enableCheckinMissions) add("邮件")
        if (state.enableRecruit) add("公招")
        if (state.enableBase) add("基建")
        if (state.enableCreditMall) add("信用")
        if (state.enableFarmSanity) add("刷理智")
        if (state.enableCheckinMissions) add("奖励")
    }
    val allEnabled = state.enableCheckinMissions && state.enableRecruit &&
        state.enableBase && state.enableCreditMall && state.enableFarmSanity
    val planHeadline = when {
        activeLabels.isEmpty() -> "未启用任务"
        allEnabled -> "全套日常 · ${state.maxRounds} 轮"
        state.enableFarmSanity -> "已选 ${activeLabels.size} 项 · ${state.maxRounds} 轮"
        else -> "已选 ${activeLabels.size} 项"
    }
    val curStage = state.targetStage.trim()
    val isCustomStage = curStage.isNotEmpty() && QUICK_STAGES.none { it.first.equals(curStage, ignoreCase = true) }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (state.enableFarmSanity) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        "作战关卡",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        curStage.ifEmpty { "续刷上次" },
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    QUICK_STAGES.forEach { (code, label) ->
                        val selected = curStage.equals(code, ignoreCase = true)
                        FilterChip(
                            selected = selected,
                            onClick = { onSelectStage(code) },
                            label = { Text(label, fontWeight = FontWeight.SemiBold) },
                            shape = RoundedCornerShape(12.dp),
                            border = null,
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                selectedContainerColor = MaterialTheme.colorScheme.primary,
                                selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
                            ),
                        )
                    }
                    if (isCustomStage) {
                        FilterChip(
                            selected = true,
                            onClick = onOpenPlan,
                            label = { Text(curStage, fontWeight = FontWeight.SemiBold) },
                            shape = RoundedCornerShape(12.dp),
                            border = null,
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = MaterialTheme.colorScheme.primary,
                                selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
                            ),
                        )
                    }
                }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.65f))
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .clickable(onClick = onOpenPlan)
                    .padding(vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        planHeadline,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    if (activeLabels.isNotEmpty()) {
                        Spacer(Modifier.height(2.dp))
                        Text(
                            activeLabels.joinToString(" · "),
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                Icon(
                    Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                    contentDescription = "配置",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun RunningHeroCard(state: RuntimeState) {
    val totalSteps = state.taskTotal.coerceAtLeast(1)
    val currentStep = (state.taskIndex + 1).coerceIn(1, totalSteps)
    val stage = state.targetStage.trim().ifEmpty { "续刷" }
    val headline = when {
        state.activeTaskLabel.contains("刷理智") && state.maxRounds > 0 ->
            "第 ${state.farmRound.coerceAtLeast(1)} / ${state.maxRounds} 轮"
        state.activeTaskLabel.isNotEmpty() -> state.activeTaskLabel
        else -> "运行中"
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.primaryContainer,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    "${state.activeTaskLabel.ifEmpty { "日常" }} · $stage",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.8f),
                )
                if (state.farmSanity >= 0) {
                    Text(
                        "理智 ${state.farmSanity}",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }
            Text(
                headline,
                style = MaterialTheme.typography.headlineLarge,
                color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                for (i in 1..totalSteps) {
                    val segColor = when {
                        i < currentStep -> MaterialTheme.colorScheme.primary
                        i == currentStep -> MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.65f)
                        else -> MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.16f)
                    }
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(5.dp)
                            .clip(CircleShape)
                            .background(segColor),
                    )
                }
            }
        }
    }
}

@Composable
private fun PausedHeroCard(state: RuntimeState) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.secondaryContainer,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                "已暂停",
                style = MaterialTheme.typography.headlineMedium,
                color = MaterialTheme.colorScheme.onSecondaryContainer,
            )
            if (state.activeTaskLabel.isNotEmpty()) {
                Text(
                    state.activeTaskLabel,
                    fontSize = 13.sp,
                    color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.8f),
                )
            }
        }
    }
}

@Composable
private fun FinishedHeroCard(
    state: RuntimeState,
    onOpenRecords: () -> Unit,
    onOpenDebug: () -> Unit,
) {
    val failSafe = state.farmPhase == "failsafe" || state.border == BorderMode.FAIL_SAFE
    val bg = if (failSafe) MaterialTheme.colorScheme.errorContainer
    else MaterialTheme.colorScheme.surfaceContainerLow
    val fg = if (failSafe) MaterialTheme.colorScheme.onErrorContainer
    else MaterialTheme.colorScheme.onSurface

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = bg,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                if (failSafe) "已安全停机" else "今日已完成",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = fg.copy(alpha = 0.78f),
            )
            Text(
                state.stopHint ?: if (failSafe) "需人工查看" else "全部任务已收工",
                style = MaterialTheme.typography.titleLarge,
                color = fg,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilledTonalButton(onClick = onOpenRecords) {
                    Text("查看明细")
                }
                if (failSafe) {
                    TextButton(onClick = onOpenDebug) {
                        Text("调试日志", color = fg)
                    }
                }
            }
        }
    }
}

@Composable
private fun AttentionBanner(items: List<AttentionUi>, onDismiss: () -> Unit) {
    val lead = items.first()
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.tertiaryContainer,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Icon(
                Icons.Rounded.Star,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onTertiaryContainer,
                modifier = Modifier.size(20.dp),
            )
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    lead.title,
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                )
                val sub = if (items.size > 1) "${lead.detail}（共 ${items.size} 项）" else lead.detail
                if (sub.isNotBlank()) {
                    Text(
                        sub,
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.8f),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
            TextButton(onClick = onDismiss) {
                Text("知道了", color = MaterialTheme.colorScheme.onTertiaryContainer)
            }
        }
    }
}

@Composable
private fun BottomPrimaryBar(
    state: RuntimeState,
    running: Boolean,
    paused: Boolean,
    finished: Boolean,
    onStart: () -> Unit,
    onPause: () -> Unit,
    onResume: () -> Unit,
    onStop: () -> Unit,
    onOpenA11y: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val pillHeight = 56.dp
    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        when {
            !state.accessibilityReady -> {
                Button(
                    onClick = onOpenA11y,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Text("开启无障碍", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }
            }
            running -> {
                FilledTonalButton(
                    onClick = onPause,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Text("暂停", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }
                Button(
                    onClick = onStop,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                        contentColor = MaterialTheme.colorScheme.onErrorContainer,
                    ),
                    modifier = Modifier.height(pillHeight),
                    contentPadding = PaddingValues(horizontal = 24.dp),
                ) {
                    Text("停止", fontSize = 15.sp, fontWeight = FontWeight.Bold)
                }
            }
            paused -> {
                Button(
                    onClick = onResume,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("继续除草", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }
                FilledTonalButton(
                    onClick = onStop,
                    shape = CircleShape,
                    modifier = Modifier.height(pillHeight),
                    contentPadding = PaddingValues(horizontal = 22.dp),
                ) {
                    Text("停止", fontSize = 15.sp, fontWeight = FontWeight.Bold)
                }
            }
            finished -> {
                val failSafe = state.border == BorderMode.FAIL_SAFE
                Button(
                    onClick = onStart,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(
                        if (failSafe) Icons.Rounded.Refresh else Icons.Rounded.PlayArrow,
                        contentDescription = null,
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        if (failSafe) "重新开始" else "再来一轮",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }
            else -> {
                Button(
                    onClick = onStart,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(
                        if (state.farmMode) "开始除草" else "开始捕获",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }
        }
    }
}

@Composable
private fun PlanSheetContent(
    state: RuntimeState,
    onUpdate: ((RuntimeState) -> RuntimeState) -> Unit,
    onClose: () -> Unit,
) {
    val editable = !state.capturing
    var customStage by remember(state.targetStage) { mutableStateOf(state.targetStage) }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp)
            .padding(bottom = 28.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("日常配置", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) { Text("完成") }
        }

        TonalGroupCard {
            GroupSwitchRow("邮件与奖励", state.enableCheckinMissions, editable) { v ->
                onUpdate { it.copy(enableCheckinMissions = v) }
            }
            GroupDivider()
            GroupSwitchRow("公开招募", state.enableRecruit, editable) { v ->
                onUpdate { it.copy(enableRecruit = v) }
            }
            GroupDivider()
            GroupSwitchRow("基建换班", state.enableBase, editable) { v ->
                onUpdate { it.copy(enableBase = v) }
            }
            GroupDivider()
            GroupSwitchRow("信用商店", state.enableCreditMall, editable) { v ->
                onUpdate { it.copy(enableCreditMall = v) }
            }
            GroupDivider()
            GroupSwitchRow("刷理智", state.enableFarmSanity, editable) { v ->
                onUpdate { it.copy(enableFarmSanity = v) }
            }
        }

        if (state.enableFarmSanity) {
            TonalGroupCard {
                GroupStepperRow("最大轮数", state.maxRounds, editable, 1..99) { v ->
                    onUpdate { it.copy(maxRounds = v) }
                }
                GroupDivider()
                GroupSwitchRow("使用理智顶液", state.allowRefill, editable) { v ->
                    onUpdate { it.copy(allowRefill = v) }
                }
                GroupDivider()
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 18.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    OutlinedTextField(
                        value = customStage,
                        onValueChange = {
                            customStage = it.uppercase(Locale.US).take(12)
                            onUpdate { s -> s.copy(targetStage = customStage.trim()) }
                        },
                        enabled = editable,
                        singleLine = true,
                        label = { Text("自定义关卡号（留空续刷上次）") },
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }

        if (state.enableRecruit) {
            TonalGroupCard {
                GroupSwitchRow("公招自动刷新 3★ 词条", state.allowRecruitRefresh, editable) { v ->
                    onUpdate { it.copy(allowRecruitRefresh = v) }
                }
            }
        }
    }
}

@Composable
private fun RecordsSheetContent(
    state: RuntimeState,
    onClearHistory: () -> Unit,
    onClose: () -> Unit,
) {
    val fmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.US) }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp)
            .padding(bottom = 28.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("运行记录", style = MaterialTheme.typography.titleLarge)
            Row {
                if (state.runHistory.isNotEmpty()) {
                    TextButton(onClick = onClearHistory) { Text("清空") }
                }
                TextButton(onClick = onClose) { Text("关闭") }
            }
        }

        if (state.taskReports.isNotEmpty()) {
            TonalGroupCard {
                state.taskReports.forEachIndexed { idx, r ->
                    if (idx > 0) GroupDivider()
                    TaskReportRow(r)
                }
            }
        }

        if (state.runHistory.isEmpty() && state.taskReports.isEmpty()) {
            TonalGroupCard {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 28.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text("暂无记录", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        } else if (state.runHistory.isNotEmpty()) {
            TonalGroupCard {
                state.runHistory.forEachIndexed { idx, item ->
                    if (idx > 0) GroupDivider()
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 18.dp, vertical = 13.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                "${fmt.format(Date(item.finishedAtMs))} · ${item.title}",
                                style = MaterialTheme.typography.titleMedium,
                            )
                            if (item.detail.isNotBlank()) {
                                Text(
                                    item.detail,
                                    fontSize = 12.sp,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        Text(
                            if (item.ok) "完成" else "停机",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = if (item.ok) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.error,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TaskReportRow(r: TaskReportUi) {
    val (glyph, tint) = when (r.status) {
        "done" -> "✓" to MaterialTheme.colorScheme.primary
        "running" -> "▶" to MaterialTheme.colorScheme.primary
        "failed" -> "✗" to MaterialTheme.colorScheme.error
        "skipped" -> "–" to MaterialTheme.colorScheme.onSurfaceVariant
        else -> "○" to MaterialTheme.colorScheme.outline
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 18.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(glyph, fontWeight = FontWeight.Bold, color = tint)
        Column(modifier = Modifier.weight(1f)) {
            Text(r.label, style = MaterialTheme.typography.titleMedium)
            if (r.summary.isNotBlank()) {
                Text(
                    r.summary,
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun SettingsSheetContent(
    state: RuntimeState,
    onUpdate: ((RuntimeState) -> RuntimeState) -> Unit,
    onOpenDebug: () -> Unit,
    onClose: () -> Unit,
) {
    val nextTheme: () -> Unit = {
        val next = when (state.themeMode) {
            "system" -> "light"
            "light" -> "dark"
            else -> "system"
        }
        onUpdate { it.copy(themeMode = next) }
    }
    val themeLabel = when (state.themeMode) {
        "light" -> "浅色"
        "dark" -> "深色"
        else -> "跟随系统"
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp)
            .padding(bottom = 28.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("设置", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) { Text("完成") }
        }

        TonalGroupCard {
            GroupRow("外观模式", themeLabel, onClick = nextTheme)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                GroupDivider()
                GroupSwitchRow("动态壁纸取色", state.dynamicColor) { v ->
                    onUpdate { it.copy(dynamicColor = v) }
                }
            }
        }

        TonalGroupCard {
            GroupSwitchRow("影子模式", state.uiShadowMode) { checked ->
                RuntimeBus.update { it.copy(uiShadowMode = checked) }
                CaptureService.reloadFarm()
            }
            GroupDivider()
            GroupRow(
                title = "调试与日志",
                onClick = onOpenDebug,
                trailing = {
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                },
            )
        }
    }
}

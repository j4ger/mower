package dev.j4ger.mower.ui

import android.content.Intent
import android.os.Build
import android.provider.Settings
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.togetherWith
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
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
import androidx.compose.material.icons.rounded.Warning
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
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.AttentionUi
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.MowerPrefs
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.TaskReportUi
import dev.j4ger.mower.WorkMode
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.CombatModelStore
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val QUICK_STAGES = listOf("" to "上次", "1-7" to "1-7", "CE-6" to "CE-6", "LS-6" to "LS-6", "AP-5" to "AP-5")

private val NORMAL_STOP_REASONS = setOf(
    "ROUNDS_DONE",
    "BUDGET_EXHAUSTED",
    "RoundsDone",
    "BudgetExhausted",
)

/** 统一判定异常停机/高危熔断态：覆盖日常 failsafe、作战 COMBAT_FAIL_SAFE 及任意非正常 stopReason。 */
private fun isFailSafeState(state: RuntimeState): Boolean {
    if (state.border == BorderMode.FAIL_SAFE || state.farmPhase == "failsafe") return true
    val reason = state.stopReason ?: return false
    return reason !in NORMAL_STOP_REASONS
}

private enum class ActiveSheet { NONE, PLAN, RECORDS, SETTINGS, COMBAT_CALIBRATION }

/**
 * 极简单屏 Material You 主控台：
 * 每天高频操作（选关 + 开始除草）常驻一屏；低频日常开关、历史记录、外观与调试统一下沉到 BottomSheet。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RunScreen(
    importingCombatModel: Boolean = false,
    onOpenDebug: () -> Unit,
) {
    val context = LocalContext.current
    val activity = context as? MainActivity
    val state by RuntimeBus.state.collectAsState()
    var activeSheet by rememberSaveable { mutableStateOf(ActiveSheet.NONE) }
    var calibrationHint by rememberSaveable { mutableStateOf<String?>(null) }
    val snackbarHostState = remember { SnackbarHostState() }
    var lastSnackbarMessage by rememberSaveable { mutableStateOf(state.message) }

    // 模型就绪后自动清掉「需导入模型」提示，避免残留过期引导语
    LaunchedEffect(state.combatModelStatus) {
        if (state.combatModelStatus != CombatModelStatus.NOT_IMPORTED) {
            calibrationHint = null
        }
    }

    // 把导入结果、未检测到客户端、捕获授权拒绝等一次性状态反馈通过 Snackbar 明确告知用户
    LaunchedEffect(state.message) {
        val msg = state.message.trim()
        if (msg.isNotEmpty() && msg != lastSnackbarMessage && msg != "待命") {
            lastSnackbarMessage = msg
            snackbarHostState.currentSnackbarData?.dismiss()
            snackbarHostState.showSnackbar(message = msg, duration = SnackbarDuration.Short)
        } else if (msg != lastSnackbarMessage) {
            lastSnackbarMessage = msg
        }
    }

    // 熔断/收工优先级高于暂停：点击红色 FAIL_SAFE 悬浮胶囊展开面板时必须直达停机卡，不陷入死「继续」按钮
    val isFailSafe = isFailSafeState(state)
    val finished = isFailSafe || state.stopHint != null
    val running = state.capturing && !state.interactive && !finished
    val paused = state.interactive && !finished

    val saveAndUpdate: ((RuntimeState) -> RuntimeState) -> Unit = { transform ->
        RuntimeBus.update(transform)
        MowerPrefs.saveConfig(context)
    }

    // 作战 AI 配置变更需同步通知捕获服务刷新策略后端与覆盖层状态
    val saveAndSyncCombat: ((RuntimeState) -> RuntimeState) -> Unit = { transform ->
        RuntimeBus.update(transform)
        MowerPrefs.saveConfig(context)
        CaptureService.syncCombatMode()
    }

    // 安全铁律：降级预演或退回日常时先零延迟取消无障碍队列全部在途手势，再同步后端状态
    val cancelAndSyncCombat: ((RuntimeState) -> RuntimeState) -> Unit = { transform ->
        MowerAccessibilityService.instance?.cancelPendingGestures()
        saveAndSyncCombat(transform)
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { SnackbarHost(snackbarHostState) },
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
                    isFailSafe = isFailSafe,
                    running = running,
                    paused = paused,
                    finished = finished,
                    onStart = {
                        if (state.workMode == WorkMode.COMBAT_AI || state.farmMode) activity?.startFarming()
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
                    finished -> FinishedHeroCard(
                        state = state,
                        onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                        onOpenDebug = onOpenDebug,
                    )
                    running && state.workMode == WorkMode.COMBAT_AI -> CombatRunningHeroCard(
                        state = state,
                        onDropToDryRun = {
                            cancelAndSyncCombat { it.copy(combatExecMode = CombatExecMode.DRY_RUN) }
                        },
                    )
                    running -> RunningHeroCard(state)
                    paused -> PausedHeroCard(
                        state = state,
                        onDropToDryRun = {
                            cancelAndSyncCombat { it.copy(combatExecMode = CombatExecMode.DRY_RUN) }
                        },
                        onUpgradeToTakeover = {
                            if (state.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                                calibrationHint = "需导入 V7 模型或开启演示"
                                activeSheet = ActiveSheet.COMBAT_CALIBRATION
                            } else {
                                saveAndSyncCombat { it.copy(combatExecMode = CombatExecMode.TAKEOVER) }
                            }
                        },
                        onOpenCalibration = {
                            calibrationHint = null
                            activeSheet = ActiveSheet.COMBAT_CALIBRATION
                        },
                    )
                    else -> {
                        // 渐进披露主卡：日常态保持零干扰，仅展开实验入口卡；切入 AI 作战时平滑切换为策略主卡
                        AnimatedContent(
                            targetState = state.workMode,
                            transitionSpec = {
                                (fadeIn(tween(200)) + slideInVertically(tween(220)) { it / 16 })
                                    .togetherWith(fadeOut(tween(150)))
                            },
                            label = "workModeHero",
                        ) { mode ->
                            when (mode) {
                                WorkMode.DAILY -> Column(
                                    verticalArrangement = Arrangement.spacedBy(14.dp),
                                ) {
                                    IdleHeroCard(
                                        state = state,
                                        onSelectStage = { code -> saveAndUpdate { it.copy(targetStage = code) } },
                                        onOpenPlan = { activeSheet = ActiveSheet.PLAN },
                                    )
                                    CombatAiCompactCard(
                                        state = state,
                                        onEnterCombatAi = {
                                            saveAndSyncCombat { it.copy(workMode = WorkMode.COMBAT_AI) }
                                        },
                                    )
                                }
                                WorkMode.COMBAT_AI -> CombatAiHeroCard(
                                    state = state,
                                    onBackToDaily = {
                                        cancelAndSyncCombat { it.copy(workMode = WorkMode.DAILY) }
                                    },
                                    onSelectExecMode = { targetMode ->
                                        if (targetMode == CombatExecMode.TAKEOVER &&
                                            state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
                                        ) {
                                            calibrationHint = "需导入 V7 模型或开启演示"
                                            activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                        } else if (targetMode == CombatExecMode.DRY_RUN) {
                                            cancelAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                        } else {
                                            saveAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                        }
                                    },
                                    onUpdateCombatOption = saveAndSyncCombat,
                                    onOpenCalibration = {
                                        calibrationHint = null
                                        activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                    },
                                )
                            }
                        }
                    }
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
            onDismissRequest = {
                activeSheet = ActiveSheet.NONE
                calibrationHint = null
            },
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
                ActiveSheet.COMBAT_CALIBRATION -> CombatCalibrationSheetContent(
                    state = state,
                    hint = calibrationHint,
                    importingModel = importingCombatModel,
                    onImportModel = { activity?.launchImportCombatModel() },
                    onEnableDemo = {
                        CombatModelStore.enableDemoMode(context)
                        calibrationHint = null
                        CaptureService.syncCombatMode()
                    },
                    onSwitchToLocalV7 = { activity?.switchToLocalV7Model() },
                    onUpdateOption = saveAndSyncCombat,
                    onFlashOverlayPreview = { stepIdx ->
                        activity?.triggerCalibrationOverlayPreview(stepIdx)
                    },
                    onStartSafeDryRun = {
                        activeSheet = ActiveSheet.NONE
                        calibrationHint = null
                        activity?.startCombatSafeDryRun()
                    },
                    onOpenA11y = {
                        activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    },
                    onClose = {
                        activeSheet = ActiveSheet.NONE
                        calibrationHint = null
                    },
                )
                ActiveSheet.NONE -> Unit
            }
        }
    }
}

@Composable
private fun StatusDot(state: RuntimeState) {
    val failSafe = isFailSafeState(state)
    val running = state.capturing && !state.interactive && !failSafe && state.stopHint == null
    val color = when {
        !state.accessibilityReady -> MaterialTheme.colorScheme.error
        failSafe -> MaterialTheme.colorScheme.error
        state.interactive -> MaterialTheme.colorScheme.tertiary
        running -> MaterialTheme.colorScheme.primary
        // 待机态采用中性 outline，与运行态高亮脉冲 primary 形成清晰区分
        else -> MaterialTheme.colorScheme.outline
    }
    // 仅运行态挂载呼吸动画，待机/暂停态零帧回调以省电
    val dotAlpha = if (running) {
        rememberInfiniteTransition(label = "dot").animateFloat(
            initialValue = 0.35f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(tween(1200), RepeatMode.Reverse),
            label = "dotAlpha",
        ).value
    } else {
        1f
    }
    Box(
        modifier = Modifier
            .size(9.dp)
            .alpha(dotAlpha)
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

/**
 * 日常模式下的极简 AI 作战导航入口卡（~68dp 高）：
 * 使用右侧箭头而非开关，与展开后的「返回日常」形成清晰的一进一出心智模型。
 */
@Composable
private fun CombatAiCompactCard(
    state: RuntimeState,
    onEnterCombatAi: () -> Unit,
) {
    val subtitle = when (state.combatModelStatus) {
        CombatModelStatus.NOT_IMPORTED -> "未导入模型 · 可预演联调"
        CombatModelStatus.DEMO_MOCK -> "演示模式 · Mock 后端"
        CombatModelStatus.V7_INT8_READY -> "V7 INT8 就绪"
    }
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 68.dp)
            .clip(RoundedCornerShape(24.dp))
            .clickable(onClick = onEnterCombatAi),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 18.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        "AI 作战",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    ExperimentalPill()
                }
                Text(
                    subtitle,
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Icon(
                Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = "进入 AI 作战",
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/** AI 作战渐进披露主卡：收敛模型状态、预演/接管双档切换、核心战术开关与离线校准入口。 */
@Composable
private fun CombatAiHeroCard(
    state: RuntimeState,
    onBackToDaily: () -> Unit,
    onSelectExecMode: (CombatExecMode) -> Unit,
    onUpdateCombatOption: ((RuntimeState) -> RuntimeState) -> Unit,
    onOpenCalibration: () -> Unit,
) {
    val (modelTitle, modelDotColor) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> "V7 INT8 就绪" to MaterialTheme.colorScheme.primary
        CombatModelStatus.DEMO_MOCK -> "演示模式 · Mock 后端" to MaterialTheme.colorScheme.secondary
        CombatModelStatus.NOT_IMPORTED -> "未导入模型 · 可预演联调" to MaterialTheme.colorScheme.tertiary
    }
    val modelSub = state.combatModelInfo.ifBlank { "点此导入 ONNX 模型或预览战术坐标系" }
    val isTakeover = state.combatExecMode == CombatExecMode.TAKEOVER &&
        state.combatModelStatus != CombatModelStatus.NOT_IMPORTED

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // 顶栏：模式标题 + 实验标签 | 右侧返回日常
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
                        "AI 作战",
                        style = MaterialTheme.typography.titleLarge,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    ExperimentalPill()
                }
                TextButton(
                    onClick = onBackToDaily,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text("返回日常", fontWeight = FontWeight.SemiBold)
                }
            }

            // 模型包状态行：直达校准与模型管理抽屉
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(16.dp))
                    .clickable(onClick = onOpenCalibration),
                shape = RoundedCornerShape(16.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .clip(CircleShape)
                            .background(modelDotColor),
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            modelTitle,
                            style = MaterialTheme.typography.titleMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Text(
                            modelSub,
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        "管理",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = "模型管理",
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            // 执行档位二选一胶囊分段器：观察预演（零触控）vs 接管作战（自动释放）
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    CombatExecSegment(
                        title = "观察预演",
                        subtitle = "仅画意图不点击",
                        selected = !isTakeover,
                        selectedContainer = MaterialTheme.colorScheme.secondary,
                        selectedContent = MaterialTheme.colorScheme.onSecondary,
                        onClick = { onSelectExecMode(CombatExecMode.DRY_RUN) },
                        modifier = Modifier.weight(1f),
                    )
                    CombatExecSegment(
                        title = "接管作战",
                        subtitle = "自动释放",
                        selected = isTakeover,
                        selectedContainer = MaterialTheme.colorScheme.primary,
                        selectedContent = MaterialTheme.colorScheme.onPrimary,
                        onClick = { onSelectExecMode(CombatExecMode.TAKEOVER) },
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            // 核心紧凑开关组
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
            ) {
                Column {
                    GroupSwitchRow(
                        title = "多轮试打记忆",
                        checked = state.combatRetryMemory,
                        onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatRetryMemory = v) } },
                    )
                    GroupDivider()
                    GroupSwitchRow(
                        title = "战术意图覆盖层",
                        checked = state.combatGhostOverlay,
                        onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatGhostOverlay = v) } },
                    )
                    GroupDivider()
                    GroupSwitchRow(
                        title = "触屏立即暂停",
                        checked = state.combatInterruptOnTouch,
                        onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatInterruptOnTouch = v) } },
                    )
                }
            }

            // 底部离线画布入口，与上方模型管理行职责区分清晰
            FilledTonalButton(
                onClick = onOpenCalibration,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(46.dp),
            ) {
                Text(
                    "离线预演画布",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

@Composable
private fun CombatExecSegment(
    title: String,
    subtitle: String,
    selected: Boolean,
    selectedContainer: Color,
    selectedContent: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val bg = if (selected) selectedContainer else Color.Transparent
    val fg = if (selected) selectedContent else MaterialTheme.colorScheme.onSurfaceVariant
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(14.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(14.dp),
        color = bg,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                title,
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
                color = fg,
                maxLines = 1,
            )
            Text(
                subtitle,
                fontSize = 11.sp,
                color = fg.copy(alpha = if (selected) 0.86f else 0.78f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun ExperimentalPill() {
    Surface(
        shape = CircleShape,
        color = MaterialTheme.colorScheme.tertiaryContainer,
    ) {
        Text(
            "实验",
            fontSize = 11.sp,
            fontWeight = FontWeight.SemiBold,
            color = MaterialTheme.colorScheme.onTertiaryContainer,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
        )
    }
}

/**
 * 作战 AI 运行态主卡：
 * 为什么仅在本组件内订阅 [RuntimeBus.combatHud]：
 * 作战 HUD 随推理帧 4fps 高频刷新，将订阅作用域锁死在这张卡内，避免驱动整个 RunScreen 重组。
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CombatRunningHeroCard(
    state: RuntimeState,
    onDropToDryRun: () -> Unit,
) {
    val hud by RuntimeBus.combatHud.collectAsState()
    val isDryRun = state.combatExecMode == CombatExecMode.DRY_RUN || hud.dryRun
    val pillBg = if (isDryRun) MaterialTheme.colorScheme.secondaryContainer
    else MaterialTheme.colorScheme.primaryContainer
    val pillFg = if (isDryRun) MaterialTheme.colorScheme.onSecondaryContainer
    else MaterialTheme.colorScheme.onPrimaryContainer
    val confPct = (hud.confidence * 100f).toInt().coerceIn(0, 100)
    val telemetry = String.format(Locale.US, "%.1f fps · %d%%", hud.fps, confPct)

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Surface(
                    shape = CircleShape,
                    color = pillBg,
                ) {
                    Text(
                        if (isDryRun) "观察预演 · 不点击" else "接管作战",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        color = pillFg,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
                    )
                }
                Text(
                    telemetry,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            Text(
                hud.badgeText.ifBlank { "观察战场中" },
                style = MaterialTheme.typography.headlineLarge,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (state.combatRetryMemory) {
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.tertiaryContainer,
                    ) {
                        Text(
                            "第 ${hud.trialIdx.coerceAtLeast(1)} 轮试打",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onTertiaryContainer,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                        )
                    }
                }
                if (hud.backendTag.isNotBlank()) {
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            hud.backendTag,
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                        )
                    }
                }
                // 接管态提供一键降级至观察预演，零延迟切断触控注入
                if (!isDryRun) {
                    FilterChip(
                        selected = false,
                        onClick = onDropToDryRun,
                        label = {
                            Text(
                                "一键降为观察预演",
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        },
                        shape = CircleShape,
                        border = null,
                        colors = FilterChipDefaults.filterChipColors(
                            containerColor = MaterialTheme.colorScheme.secondaryContainer,
                            labelColor = MaterialTheme.colorScheme.onSecondaryContainer,
                        ),
                    )
                }
            }

            if (state.lastGestureStatus.isNotBlank() && state.lastGestureStatus != "—") {
                Text(
                    state.lastGestureStatus,
                    fontSize = 12.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            hud.failSafeReason?.takeIf { it.isNotBlank() }?.let { reason ->
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(
                            Icons.Rounded.Warning,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.size(16.dp),
                        )
                        Text(
                            reason,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                        )
                    }
                }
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PausedHeroCard(
    state: RuntimeState,
    onDropToDryRun: () -> Unit,
    onUpgradeToTakeover: () -> Unit,
    onOpenCalibration: () -> Unit,
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.secondaryContainer,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            if (state.workMode == WorkMode.COMBAT_AI) {
                val isTakeover = state.combatExecMode == CombatExecMode.TAKEOVER &&
                    state.combatModelStatus != CombatModelStatus.NOT_IMPORTED
                Surface(
                    shape = CircleShape,
                    color = if (isTakeover) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceContainerLowest.copy(alpha = 0.72f),
                ) {
                    Text(
                        if (isTakeover) "AI 作战 · 接管作战" else "AI 作战 · 观察预演",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = if (isTakeover) MaterialTheme.colorScheme.onPrimaryContainer
                        else MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                }
            }
            Text(
                "已暂停",
                style = MaterialTheme.typography.headlineMedium,
                color = MaterialTheme.colorScheme.onSecondaryContainer,
            )
            if (state.workMode == WorkMode.COMBAT_AI) {
                val reason = state.stopHint ?: state.message.takeIf { it.isNotBlank() }
                if (!reason.isNullOrBlank()) {
                    Text(
                        reason,
                        fontSize = 13.sp,
                        color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.82f),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                // 暂停态支持免中断 MediaProjection 双向切换档位与快速调整参考网格/校准参数
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (state.combatExecMode == CombatExecMode.TAKEOVER) {
                        FilterChip(
                            selected = false,
                            onClick = onDropToDryRun,
                            label = {
                                Text(
                                    "降为观察预演",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold,
                                )
                            },
                            shape = CircleShape,
                            border = null,
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerLowest.copy(alpha = 0.85f),
                                labelColor = MaterialTheme.colorScheme.onSurface,
                            ),
                        )
                    } else {
                        FilterChip(
                            selected = false,
                            onClick = onUpgradeToTakeover,
                            label = {
                                Text(
                                    "切为接管作战",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold,
                                )
                            },
                            shape = CircleShape,
                            border = null,
                            colors = FilterChipDefaults.filterChipColors(
                                containerColor = MaterialTheme.colorScheme.primaryContainer,
                                labelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            ),
                        )
                    }
                    FilterChip(
                        selected = false,
                        onClick = onOpenCalibration,
                        label = {
                            Text(
                                "校准/网格",
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        },
                        shape = CircleShape,
                        border = null,
                        colors = FilterChipDefaults.filterChipColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLowest.copy(alpha = 0.85f),
                            labelColor = MaterialTheme.colorScheme.onSurface,
                        ),
                    )
                }
            } else if (state.activeTaskLabel.isNotEmpty()) {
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
    val failSafe = isFailSafeState(state)
    val bg = if (failSafe) MaterialTheme.colorScheme.errorContainer
    else MaterialTheme.colorScheme.surfaceContainerLow
    val fg = if (failSafe) MaterialTheme.colorScheme.onErrorContainer
    else MaterialTheme.colorScheme.onSurface
    val normalHeader = if (state.workMode == WorkMode.COMBAT_AI) "作战已结束" else "今日已完成"
    val normalBody = if (state.workMode == WorkMode.COMBAT_AI) "本次作战会话已收工" else "全部任务已收工"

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
                if (failSafe) "已安全停机" else normalHeader,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = fg.copy(alpha = 0.78f),
            )
            Text(
                state.stopHint ?: if (failSafe) "需人工查看" else normalBody,
                style = MaterialTheme.typography.titleLarge,
                color = fg,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilledTonalButton(
                    onClick = onOpenRecords,
                    colors = if (failSafe) {
                        // errorContainer 卡片上改用 error 主色按钮，避免绿配红冲突
                        ButtonDefaults.filledTonalButtonColors(
                            containerColor = MaterialTheme.colorScheme.error,
                            contentColor = MaterialTheme.colorScheme.onError,
                        )
                    } else {
                        ButtonDefaults.filledTonalButtonColors()
                    },
                ) {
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
    isFailSafe: Boolean,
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
            // 优先于 paused 匹配：熔断停机后展示「重新开始」，绝不滞留在不可恢复的「继续」按钮
            finished -> {
                Button(
                    onClick = onStart,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(
                        if (isFailSafe) Icons.Rounded.Refresh else Icons.Rounded.PlayArrow,
                        contentDescription = null,
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        if (isFailSafe) "重新开始" else "再来一轮",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold,
                    )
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
                val resumeLabel = when {
                    state.workMode != WorkMode.COMBAT_AI -> "继续除草"
                    state.combatExecMode == CombatExecMode.DRY_RUN ||
                        state.combatModelStatus == CombatModelStatus.NOT_IMPORTED -> "继续预演"
                    else -> "继续接管"
                }
                Button(
                    onClick = onResume,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(resumeLabel, fontSize = 16.sp, fontWeight = FontWeight.Bold)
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
            else -> {
                val startLabel = when {
                    state.workMode == WorkMode.COMBAT_AI -> {
                        if (state.combatExecMode == CombatExecMode.DRY_RUN ||
                            state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
                        ) "开始预演（不点屏）" else "接管作战"
                    }
                    state.farmMode -> "开始除草"
                    else -> "开始捕获"
                }
                Button(
                    onClick = onStart,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f).height(pillHeight),
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(
                        startLabel,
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
            .navigationBarsPadding()
            .imePadding()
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
            .navigationBarsPadding()
            .imePadding()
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
            .navigationBarsPadding()
            .imePadding()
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
            GroupDivider()
            GroupSwitchRow(
                title = "日常操作意图提示",
                subtitle = "点击或滑动前实时画出轻盈目标涟漪",
                checked = state.dailyActionOverlay,
            ) { checked ->
                onUpdate { it.copy(dailyActionOverlay = checked) }
                // 关闭后立即清空当前画布残留涟漪，避免屏幕滞留过期提示
                if (!checked) RuntimeBus.clearCombatHud()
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

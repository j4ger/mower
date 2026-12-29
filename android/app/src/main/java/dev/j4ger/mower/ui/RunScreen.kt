package dev.j4ger.mower.ui

import android.content.Intent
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
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.rounded.List
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.BottomSheetDefaults
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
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
 * 三形态自适应窗口分级：
 * 先判横屏/折叠展开双栏，避免 `2400×1080` 横屏手机因高度 `< 500dp` 被误归类到悬浮小窗。
 */
private enum class WindowFormFactor {
    COMPACT_FLOATING,
    PORTRAIT_STANDARD,
    EXPANDED_TWO_PANE,
}

/**
 * 瑞士编辑志主控台：
 * 支持标准竖屏海报、横屏/折叠屏双栏跨页、以及自由悬浮小窗三套版式，零废话直达核心操作。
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
    val swiss = SwissTokens.current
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

    val onStartAction: () -> Unit = {
        if (state.workMode == WorkMode.COMBAT_AI || state.farmMode) activity?.startFarming()
        else activity?.startProjectionFlow()
    }
    val onPauseAction: () -> Unit = { CaptureService.enterInteractive() }
    val onResumeAction: () -> Unit = {
        CaptureService.resumeFromInteractive()
        activity?.finish()
    }
    val onStopAction: () -> Unit = { activity?.let { CaptureService.stop(it) } }
    val onOpenA11yAction: () -> Unit = {
        activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        val formFactor = when {
            maxWidth >= 600.dp || (maxWidth > maxHeight && maxWidth >= 520.dp) ->
                WindowFormFactor.EXPANDED_TWO_PANE
            maxHeight < 500.dp || maxWidth < 340.dp ->
                WindowFormFactor.COMPACT_FLOATING
            else -> WindowFormFactor.PORTRAIT_STANDARD
        }
        val isCompact = formFactor == WindowFormFactor.COMPACT_FLOATING
        val isExpanded = formFactor == WindowFormFactor.EXPANDED_TWO_PANE
        val isLandscapeShort = isExpanded && maxHeight < 480.dp
        val showBrandStamp = maxWidth >= 300.dp

        Scaffold(
            containerColor = Color.Transparent,
            snackbarHost = {
                SnackbarHost(snackbarHostState) { data ->
                    Snackbar(
                        snackbarData = data,
                        shape = RectangleShape,
                        containerColor = swiss.ink,
                        contentColor = MaterialTheme.colorScheme.background,
                    )
                }
            },
            topBar = {
                SwissMasthead(
                    state = state,
                    formFactor = formFactor,
                    showBrandStamp = showBrandStamp,
                    onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                    onOpenSettings = { activeSheet = ActiveSheet.SETTINGS },
                )
            },
            bottomBar = {
                if (!isExpanded) {
                    val hPad = if (isCompact) 10.dp else 20.dp
                    val vPad = if (isCompact) 8.dp else 14.dp
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(MaterialTheme.colorScheme.background),
                    ) {
                        HorizontalDivider(thickness = swiss.ruleHeavy, color = swiss.rule)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .navigationBarsPadding()
                                .padding(horizontal = hPad, vertical = vPad),
                            contentAlignment = Alignment.Center,
                        ) {
                            BottomPrimaryBar(
                                state = state,
                                isFailSafe = isFailSafe,
                                running = running,
                                paused = paused,
                                finished = finished,
                                compact = isCompact,
                                compactHeight = false,
                                onStart = onStartAction,
                                onPause = onPauseAction,
                                onResume = onResumeAction,
                                onStop = onStopAction,
                                onOpenA11y = onOpenA11yAction,
                                modifier = Modifier.widthIn(max = 520.dp),
                            )
                        }
                    }
                }
            },
        ) { padding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .swissPaperGrid(swiss.paperDot)
                    .padding(padding),
                contentAlignment = Alignment.TopCenter,
            ) {
                if (isExpanded) {
                    // 横屏 & 折叠屏展开：瑞士双栏跨页，中间预留 20dp 折痕安全槽与 2dp 垂直中轴墨线
                    Row(
                        modifier = Modifier
                            .fillMaxSize()
                            .navigationBarsPadding()
                            .padding(
                                horizontal = 20.dp,
                                vertical = if (isLandscapeShort) 10.dp else 16.dp,
                            ),
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1.15f)
                                .fillMaxHeight()
                                .verticalScroll(rememberScrollState())
                                .padding(end = 6.dp, bottom = 8.dp),
                            verticalArrangement = Arrangement.spacedBy(if (isLandscapeShort) 10.dp else 14.dp),
                        ) {
                            if (!state.accessibilityReady) {
                                PermissionBanner(compact = isLandscapeShort, onOpenA11y = onOpenA11yAction)
                            }
                            if (state.clientChoices.isNotEmpty()) {
                                ClientPickerCard(
                                    clients = state.clientChoices,
                                    onSelect = { activity?.selectClient(it) },
                                )
                            }
                            PrimaryStateHeroSlot(
                                state = state,
                                finished = finished,
                                running = running,
                                paused = paused,
                                compact = false,
                                expanded = true,
                                landscapeShort = isLandscapeShort,
                                includeCompactCombatBar = false,
                                onSelectStage = { code -> saveAndUpdate { it.copy(targetStage = code) } },
                                onOpenPlan = { activeSheet = ActiveSheet.PLAN },
                                onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                                onOpenDebug = onOpenDebug,
                                onEnterCombatAi = { saveAndSyncCombat { it.copy(workMode = WorkMode.COMBAT_AI) } },
                                onBackToDaily = { cancelAndSyncCombat { it.copy(workMode = WorkMode.DAILY) } },
                                onSelectExecMode = { targetMode ->
                                    if (targetMode == CombatExecMode.TAKEOVER &&
                                        state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
                                    ) {
                                        calibrationHint = "需先导入模型或开启演示"
                                        activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                    } else if (targetMode == CombatExecMode.DRY_RUN) {
                                        cancelAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                    } else {
                                        saveAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                    }
                                },
                                onDropToDryRun = {
                                    cancelAndSyncCombat { it.copy(combatExecMode = CombatExecMode.DRY_RUN) }
                                },
                                onUpgradeToTakeover = {
                                    if (state.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                                        calibrationHint = "需先导入模型或开启演示"
                                        activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                    } else {
                                        saveAndSyncCombat { it.copy(combatExecMode = CombatExecMode.TAKEOVER) }
                                    }
                                },
                                onUpdateCombatOption = saveAndSyncCombat,
                                onOpenCalibration = {
                                    calibrationHint = null
                                    activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                },
                            )
                        }

                        // 20dp 折叠屏铰链安全中缝（9dp + 2dp 墨线 + 9dp）
                        Spacer(Modifier.width(9.dp))
                        Box(
                            modifier = Modifier
                                .width(swiss.ruleHeavy)
                                .fillMaxHeight()
                                .background(swiss.rule),
                        )
                        Spacer(Modifier.width(9.dp))

                        // 右栏：顶部状态/次要卡片，底部固定主 CTA 贴合右手拇指热区
                        Column(
                            modifier = Modifier
                                .weight(0.85f)
                                .fillMaxHeight()
                                .padding(end = 6.dp, bottom = 8.dp),
                            verticalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Column(
                                modifier = Modifier
                                    .weight(1f)
                                    .verticalScroll(rememberScrollState()),
                                verticalArrangement = Arrangement.spacedBy(if (isLandscapeShort) 10.dp else 12.dp),
                            ) {
                                if (!finished && !running && !paused && state.workMode == WorkMode.DAILY) {
                                    CombatAiCompactCard(
                                        state = state,
                                        compact = isLandscapeShort,
                                        onEnterCombatAi = {
                                            saveAndSyncCombat { it.copy(workMode = WorkMode.COMBAT_AI) }
                                        },
                                    )
                                    PlanSummarySideCard(
                                        state = state,
                                        compact = isLandscapeShort,
                                        onOpenPlan = { activeSheet = ActiveSheet.PLAN },
                                    )
                                } else if (!finished && !running && !paused && state.workMode == WorkMode.COMBAT_AI) {
                                    CombatStatusSideCard(
                                        state = state,
                                        onOpenCalibration = {
                                            calibrationHint = null
                                            activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                        },
                                    )
                                } else {
                                    RecordsQuickSideCard(
                                        state = state,
                                        onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                                    )
                                }

                                if (state.attentions.isNotEmpty()) {
                                    AttentionBanner(
                                        items = state.attentions,
                                        onDismiss = { RuntimeBus.update { it.copy(attentions = emptyList()) } },
                                    )
                                }
                            }

                            Spacer(Modifier.height(10.dp))

                            BottomPrimaryBar(
                                state = state,
                                isFailSafe = isFailSafe,
                                running = running,
                                paused = paused,
                                finished = finished,
                                compact = false,
                                compactHeight = isLandscapeShort,
                                onStart = onStartAction,
                                onPause = onPauseAction,
                                onResume = onResumeAction,
                                onStop = onStopAction,
                                onOpenA11y = onOpenA11yAction,
                            )
                        }
                    }
                } else {
                    val outerH = if (isCompact) 10.dp else 20.dp
                    val outerV = if (isCompact) 8.dp else 16.dp
                    val gap = if (isCompact) 8.dp else 14.dp
                    Column(
                        modifier = Modifier
                            .widthIn(max = 520.dp)
                            .fillMaxWidth()
                            .verticalScroll(rememberScrollState())
                            .padding(horizontal = outerH, vertical = outerV)
                            .padding(bottom = 6.dp),
                        verticalArrangement = Arrangement.spacedBy(gap),
                    ) {
                        if (!state.accessibilityReady) {
                            PermissionBanner(compact = isCompact, onOpenA11y = onOpenA11yAction)
                        }

                        if (state.clientChoices.isNotEmpty()) {
                            ClientPickerCard(
                                clients = state.clientChoices,
                                onSelect = { activity?.selectClient(it) },
                            )
                        }

                        PrimaryStateHeroSlot(
                            state = state,
                            finished = finished,
                            running = running,
                            paused = paused,
                            compact = isCompact,
                            expanded = false,
                            landscapeShort = false,
                            includeCompactCombatBar = true,
                            onSelectStage = { code -> saveAndUpdate { it.copy(targetStage = code) } },
                            onOpenPlan = { activeSheet = ActiveSheet.PLAN },
                            onOpenRecords = { activeSheet = ActiveSheet.RECORDS },
                            onOpenDebug = onOpenDebug,
                            onEnterCombatAi = { saveAndSyncCombat { it.copy(workMode = WorkMode.COMBAT_AI) } },
                            onBackToDaily = { cancelAndSyncCombat { it.copy(workMode = WorkMode.DAILY) } },
                            onSelectExecMode = { targetMode ->
                                if (targetMode == CombatExecMode.TAKEOVER &&
                                    state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
                                ) {
                                    calibrationHint = "需先导入模型或开启演示"
                                    activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                } else if (targetMode == CombatExecMode.DRY_RUN) {
                                    cancelAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                } else {
                                    saveAndSyncCombat { it.copy(combatExecMode = targetMode) }
                                }
                            },
                            onDropToDryRun = {
                                cancelAndSyncCombat { it.copy(combatExecMode = CombatExecMode.DRY_RUN) }
                            },
                            onUpgradeToTakeover = {
                                if (state.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                                    calibrationHint = "需先导入模型或开启演示"
                                    activeSheet = ActiveSheet.COMBAT_CALIBRATION
                                } else {
                                    saveAndSyncCombat { it.copy(combatExecMode = CombatExecMode.TAKEOVER) }
                                }
                            },
                            onUpdateCombatOption = saveAndSyncCombat,
                            onOpenCalibration = {
                                calibrationHint = null
                                activeSheet = ActiveSheet.COMBAT_CALIBRATION
                            },
                        )

                        if (state.attentions.isNotEmpty()) {
                            AttentionBanner(
                                items = state.attentions,
                                onDismiss = { RuntimeBus.update { it.copy(attentions = emptyList()) } },
                            )
                        }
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
                sheetMaxWidth = if (isExpanded) 560.dp else BottomSheetDefaults.SheetMaxWidth,
                containerColor = MaterialTheme.colorScheme.background,
                shape = RectangleShape,
                dragHandle = { SwissSheetTopRule() },
            ) {
                when (activeSheet) {
                    ActiveSheet.PLAN -> PlanSheetContent(
                        state = state,
                        compact = isCompact,
                        onUpdate = saveAndUpdate,
                        onClose = { activeSheet = ActiveSheet.NONE },
                    )
                    ActiveSheet.RECORDS -> RecordsSheetContent(
                        state = state,
                        compact = isCompact,
                        onClearHistory = { MowerPrefs.clearHistory(context) },
                        onClose = { activeSheet = ActiveSheet.NONE },
                    )
                    ActiveSheet.SETTINGS -> SettingsSheetContent(
                        state = state,
                        compact = isCompact,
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
                        compact = isCompact,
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
                        onOpenA11y = onOpenA11yAction,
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
}

/** 统一主状态槽位，复用于单栏竖屏、悬浮小窗与双栏跨页左栏。 */
@Composable
private fun PrimaryStateHeroSlot(
    state: RuntimeState,
    finished: Boolean,
    running: Boolean,
    paused: Boolean,
    compact: Boolean,
    expanded: Boolean,
    landscapeShort: Boolean,
    includeCompactCombatBar: Boolean,
    onSelectStage: (String) -> Unit,
    onOpenPlan: () -> Unit,
    onOpenRecords: () -> Unit,
    onOpenDebug: () -> Unit,
    onEnterCombatAi: () -> Unit,
    onBackToDaily: () -> Unit,
    onSelectExecMode: (CombatExecMode) -> Unit,
    onDropToDryRun: () -> Unit,
    onUpgradeToTakeover: () -> Unit,
    onUpdateCombatOption: ((RuntimeState) -> RuntimeState) -> Unit,
    onOpenCalibration: () -> Unit,
) {
    when {
        finished -> FinishedHeroCard(
            state = state,
            compact = compact,
            onOpenRecords = onOpenRecords,
            onOpenDebug = onOpenDebug,
        )
        running && state.workMode == WorkMode.COMBAT_AI -> CombatRunningHeroCard(
            state = state,
            compact = compact,
            onDropToDryRun = onDropToDryRun,
        )
        running -> RunningHeroCard(state = state, compact = compact)
        paused -> PausedHeroCard(
            state = state,
            onDropToDryRun = onDropToDryRun,
            onUpgradeToTakeover = onUpgradeToTakeover,
            onOpenCalibration = onOpenCalibration,
        )
        else -> {
            AnimatedContent(
                targetState = state.workMode,
                transitionSpec = {
                    (fadeIn(tween(180)) + slideInVertically(tween(200)) { it / 18 })
                        .togetherWith(fadeOut(tween(140)))
                },
                label = "workModeHero",
            ) { mode ->
                when (mode) {
                    WorkMode.DAILY -> Column(
                        verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 14.dp),
                    ) {
                        IdleHeroCard(
                            state = state,
                            compact = compact,
                            expanded = expanded,
                            landscapeShort = landscapeShort,
                            onSelectStage = onSelectStage,
                            onOpenPlan = onOpenPlan,
                        )
                        if (includeCompactCombatBar) {
                            CombatAiCompactCard(
                                state = state,
                                compact = compact,
                                onEnterCombatAi = onEnterCombatAi,
                            )
                        }
                    }
                    WorkMode.COMBAT_AI -> CombatAiHeroCard(
                        state = state,
                        compact = compact,
                        onBackToDaily = onBackToDaily,
                        onSelectExecMode = onSelectExecMode,
                        onUpdateCombatOption = onUpdateCombatOption,
                        onOpenCalibration = onOpenCalibration,
                    )
                }
            }
        }
    }
}

/** 瑞士编辑志报头：按形态自适应高度（44dp 悬浮 / 52dp 横屏折叠 / 60dp 竖屏）+ 倾角印章 + 2dp 满幅底线。 */
@Composable
private fun SwissMasthead(
    state: RuntimeState,
    formFactor: WindowFormFactor,
    showBrandStamp: Boolean,
    onOpenRecords: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    val swiss = SwissTokens.current
    val isCompact = formFactor == WindowFormFactor.COMPACT_FLOATING
    val barHeight = when (formFactor) {
        WindowFormFactor.COMPACT_FLOATING -> 44.dp
        WindowFormFactor.EXPANDED_TWO_PANE -> 52.dp
        WindowFormFactor.PORTRAIT_STANDARD -> 60.dp
    }
    val hPad = if (isCompact) 10.dp else 20.dp

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.background)
            .statusBarsPadding(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(barHeight)
                .padding(horizontal = hPad),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(if (isCompact) 6.dp else 10.dp),
            ) {
                Text(
                    "除草机",
                    style = if (isCompact) swiss.mastheadCompactStyle else swiss.mastheadStyle,
                    color = MaterialTheme.colorScheme.onBackground,
                )
                if (showBrandStamp) {
                    Box(
                        modifier = Modifier
                            .rotate(-3f)
                            .background(swiss.ink)
                            .padding(horizontal = 5.dp, vertical = 2.dp),
                    ) {
                        Text(
                            "MOWER",
                            style = swiss.monoNumStyle.copy(
                                fontSize = if (isCompact) 8.sp else 10.sp,
                                fontWeight = FontWeight.Black,
                                letterSpacing = 0.6.sp,
                            ),
                            color = MaterialTheme.colorScheme.background,
                        )
                    }
                }
                StatusDot(state)
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(if (isCompact) 4.dp else 6.dp),
            ) {
                MastheadIconButton(
                    contentDescription = "历史记录",
                    compact = isCompact,
                    onClick = onOpenRecords,
                ) {
                    Icon(
                        Icons.AutoMirrored.Rounded.List,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onBackground,
                        modifier = Modifier.size(if (isCompact) 16.dp else 19.dp),
                    )
                }
                MastheadIconButton(
                    contentDescription = "设置",
                    compact = isCompact,
                    onClick = onOpenSettings,
                ) {
                    Icon(
                        Icons.Rounded.Settings,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onBackground,
                        modifier = Modifier.size(if (isCompact) 16.dp else 19.dp),
                    )
                }
            }
        }
        HorizontalDivider(thickness = swiss.ruleHeavy, color = swiss.rule)
    }
}

/** 报头方形墨框图标按钮：标准态 48dp 触控热区 + 2dp 硬阴影；悬浮小窗紧凑至 38dp。 */
@Composable
private fun MastheadIconButton(
    contentDescription: String,
    compact: Boolean,
    onClick: () -> Unit,
    content: @Composable () -> Unit,
) {
    val swiss = SwissTokens.current
    val hitSize = if (compact) 38.dp else 48.dp
    val boxSize = if (compact) 32.dp else 36.dp
    Box(
        modifier = Modifier
            .size(hitSize)
            .semantics { this.contentDescription = contentDescription }
            .clickable(role = Role.Button, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Surface(
            modifier = Modifier
                .size(boxSize)
                .then(if (!compact) Modifier.swissHardShadow(2.dp, swiss.shadow) else Modifier),
            shape = RectangleShape,
            color = MaterialTheme.colorScheme.surface,
            border = BorderStroke(if (compact) swiss.ruleBold else swiss.ruleHeavy, swiss.rule),
        ) {
            Box(contentAlignment = Alignment.Center) { content() }
        }
    }
}

/** 抽屉顶部 2dp 粗墨线 + 极简居中横条。 */
@Composable
private fun SwissSheetTopRule() {
    val swiss = SwissTokens.current
    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        HorizontalDivider(thickness = swiss.ruleHeavy, color = swiss.rule)
        Spacer(Modifier.height(10.dp))
        Box(
            modifier = Modifier
                .size(width = 36.dp, height = 3.dp)
                .background(swiss.ruleMuted),
        )
        Spacer(Modifier.height(10.dp))
    }
}

@Composable
private fun StatusDot(state: RuntimeState) {
    val swiss = SwissTokens.current
    val failSafe = isFailSafeState(state)
    val running = state.capturing && !state.interactive && !failSafe && state.stopHint == null
    val fillColor = when {
        !state.accessibilityReady -> MaterialTheme.colorScheme.error
        failSafe -> MaterialTheme.colorScheme.error
        state.interactive -> MaterialTheme.colorScheme.tertiary
        running -> swiss.acid
        else -> MaterialTheme.colorScheme.surfaceContainerHigh
    }
    // 仅运行态挂载呼吸动画，待机/暂停态零帧回调以省电
    val dotAlpha = if (running) {
        rememberInfiniteTransition(label = "dot").animateFloat(
            initialValue = 0.35f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(tween(1100), RepeatMode.Reverse),
            label = "dotAlpha",
        ).value
    } else {
        1f
    }
    Box(
        modifier = Modifier
            .size(10.dp)
            .alpha(dotAlpha)
            .background(fillColor)
            .border(1.5.dp, swiss.rule),
    )
}

@Composable
private fun PermissionBanner(compact: Boolean = false, onOpenA11y: () -> Unit) {
    val swiss = SwissTokens.current
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RectangleShape,
        color = MaterialTheme.colorScheme.errorContainer,
        border = BorderStroke(swiss.ruleHeavy, MaterialTheme.colorScheme.error),
    ) {
        Row(
            modifier = Modifier.padding(
                horizontal = if (compact) 12.dp else 16.dp,
                vertical = if (compact) 8.dp else 12.dp,
            ),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                "需开启无障碍",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.weight(1f),
            )
            Button(
                onClick = onOpenA11y,
                shape = RectangleShape,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.error,
                    contentColor = MaterialTheme.colorScheme.onError,
                ),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
            ) {
                Text("去开启", fontWeight = FontWeight.Black)
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ClientPickerCard(
    clients: List<GameLauncher.Client>,
    onSelect: (GameLauncher.Client) -> Unit,
) {
    val swiss = SwissTokens.current
    TonalGroupCard(borderWidth = swiss.ruleHeavy) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("选择客户端", style = MaterialTheme.typography.titleMedium)
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                clients.forEach { client ->
                    Button(
                        onClick = { onSelect(client) },
                        shape = RectangleShape,
                        border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = swiss.acid,
                            contentColor = swiss.onAcid,
                        ),
                    ) {
                        Text(client.label, fontWeight = FontWeight.Black)
                    }
                }
            }
        }
    }
}

/**
 * 登机牌/黑胶封套风格日常主卡：
 * 2dp 粗墨框 + 5dp 硬阴影；中部 2dp 垂线切分超大印刷主墨关卡号与等宽 `10×` 轮次格，零多余说明文字。
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IdleHeroCard(
    state: RuntimeState,
    compact: Boolean,
    expanded: Boolean,
    landscapeShort: Boolean,
    onSelectStage: (String) -> Unit,
    onOpenPlan: () -> Unit,
) {
    val swiss = SwissTokens.current
    val enabledCount = listOf(
        state.enableCheckinMissions,
        state.enableRecruit,
        state.enableBase,
        state.enableCreditMall,
        state.enableFarmSanity,
    ).count { it }
    val planTagText = when {
        enabledCount == 0 -> "未启用"
        state.enableFarmSanity -> "计划 · ${enabledCount}项"
        else -> "${enabledCount}项"
    }
    val curStage = state.targetStage.trim()
    val displayStage = curStage.ifEmpty { "上次" }
    val isCustomStage = curStage.isNotEmpty() && QUICK_STAGES.none { it.first.equals(curStage, ignoreCase = true) }

    val stageStyle = when {
        compact -> swiss.displayStageCompactStyle
        expanded && !landscapeShort -> swiss.displayStageStyle.copy(fontSize = 68.sp, lineHeight = 70.sp)
        landscapeShort -> swiss.displayStageStyle.copy(fontSize = 52.sp, lineHeight = 54.sp, letterSpacing = (-2.2).sp)
        else -> swiss.displayStageStyle
    }
    val roundStyle = when {
        compact -> swiss.displayRoundStyle.copy(fontSize = 22.sp, lineHeight = 26.sp)
        landscapeShort -> swiss.displayRoundStyle.copy(fontSize = 26.sp, lineHeight = 30.sp)
        else -> swiss.displayRoundStyle
    }

    TonalGroupCard(
        borderWidth = swiss.ruleHeavy,
        hardShadow = true,
        shadowOffset = if (compact) 3.dp else swiss.heroShadowOffset,
    ) {
        // 顶条：左标签 + 右侧直达日常计划
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = if (compact) 38.dp else 48.dp)
                .clickable(onClick = onOpenPlan)
                .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 6.dp else 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                if (state.enableFarmSanity) "目标关卡" else "日常计划",
                fontSize = 12.sp,
                fontWeight = FontWeight.Black,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                SwissTag(
                    text = planTagText,
                    containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                    contentColor = MaterialTheme.colorScheme.onSurface,
                    borderColor = swiss.rule,
                )
                Icon(
                    Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                    contentDescription = "日常计划",
                    tint = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.size(18.dp),
                )
            }
        }

        GroupDivider(color = swiss.rule, thickness = swiss.ruleHeavy)

        if (state.enableFarmSanity) {
            // 登机牌双栏主体：左侧满幅主墨色块 + 超大关卡号 | 2dp 垂线 | 右侧可点 `10×` 轮次格
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(IntrinsicSize.Min),
            ) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .background(swiss.acid)
                        .padding(
                            horizontal = if (compact) 12.dp else 16.dp,
                            vertical = if (compact || landscapeShort) 10.dp else 18.dp,
                        ),
                    contentAlignment = Alignment.CenterStart,
                ) {
                    Text(
                        text = displayStage,
                        style = stageStyle,
                        color = swiss.onAcid,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Box(
                    modifier = Modifier
                        .width(swiss.ruleHeavy)
                        .fillMaxHeight()
                        .background(swiss.rule),
                )
                Box(
                    modifier = Modifier
                        .widthIn(min = if (compact) 68.dp else 96.dp)
                        .fillMaxHeight()
                        .heightIn(min = if (compact) 44.dp else 48.dp)
                        .clickable(role = Role.Button, onClick = onOpenPlan)
                        .padding(horizontal = if (compact) 10.dp else 14.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "${state.maxRounds}×",
                        style = roundStyle,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }

            GroupDivider(color = swiss.rule, thickness = swiss.ruleHeavy)

            // 5 档机械按键式选关：选中态 2dp 粗框 + 2dp 硬阴影 + 反色印刷高亮
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(
                        horizontal = if (compact) 10.dp else 14.dp,
                        vertical = if (compact) 10.dp else 14.dp,
                    ),
                verticalArrangement = Arrangement.spacedBy(if (compact) 6.dp else 10.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(if (compact) 4.dp else 6.dp),
                ) {
                    QUICK_STAGES.forEach { (code, label) ->
                        val selected = curStage.equals(code, ignoreCase = true)
                        val chipBg = when {
                            selected && !swiss.isDark -> swiss.ink
                            selected && swiss.isDark -> swiss.acid
                            else -> MaterialTheme.colorScheme.surfaceContainerLow
                        }
                        val chipFg = when {
                            selected && !swiss.isDark -> swiss.acid
                            selected && swiss.isDark -> swiss.onAcid
                            else -> MaterialTheme.colorScheme.onSurface
                        }
                        Surface(
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = if (compact) 40.dp else 48.dp)
                                .then(
                                    if (selected) Modifier.swissHardShadow(2.dp, swiss.shadow)
                                    else Modifier,
                                )
                                .clickable(role = Role.Button) { onSelectStage(code) },
                            shape = RectangleShape,
                            color = chipBg,
                            border = BorderStroke(
                                if (selected) swiss.ruleHeavy else swiss.ruleBold,
                                if (selected) swiss.rule else swiss.ruleMuted,
                            ),
                        ) {
                            Box(
                                modifier = Modifier.padding(horizontal = 2.dp, vertical = if (compact) 6.dp else 10.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    text = label,
                                    style = swiss.monoNumStyle.copy(
                                        fontSize = if (compact) 12.sp else 13.sp,
                                        fontWeight = FontWeight.Black,
                                    ),
                                    color = chipFg,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            }
                        }
                    }
                }

                if (isCustomStage) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.End,
                    ) {
                        Box(
                            modifier = Modifier
                                .heightIn(min = if (compact) 40.dp else 48.dp)
                                .clickable(role = Role.Button, onClick = onOpenPlan),
                            contentAlignment = Alignment.Center,
                        ) {
                            SwissTag(
                                text = "自定义 $curStage ▸",
                                containerColor = if (swiss.isDark) swiss.acid else swiss.ink,
                                contentColor = if (swiss.isDark) swiss.onAcid else swiss.acid,
                                borderColor = swiss.rule,
                            )
                        }
                    }
                }
            }
        } else {
            val activeTags = buildList {
                if (state.enableCheckinMissions) add("邮件奖励")
                if (state.enableRecruit) add("公招")
                if (state.enableBase) add("基建")
                if (state.enableCreditMall) add("信用")
            }
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onOpenPlan)
                    .padding(if (compact) 12.dp else 16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Box(
                    modifier = Modifier
                        .background(swiss.acid)
                        .border(swiss.ruleHeavy, swiss.rule)
                        .padding(horizontal = 12.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = if (activeTags.isEmpty()) "0 项" else "${activeTags.size} 项日常",
                        style = if (compact) swiss.displayStageCompactStyle else swiss.displayNumStyle,
                        color = swiss.onAcid,
                    )
                }
                if (activeTags.isNotEmpty()) {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        activeTags.forEach { tag -> SwissTag(text = tag) }
                    }
                }
            }
        }
    }
}

/** 双栏跨页右栏：日常启用项极简速览卡，点击直达日常计划。 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PlanSummarySideCard(
    state: RuntimeState,
    compact: Boolean = false,
    onOpenPlan: () -> Unit,
) {
    val swiss = SwissTokens.current
    val tags = buildList {
        if (state.enableCheckinMissions) add("邮件")
        if (state.enableRecruit) add("公招")
        if (state.enableBase) add("基建")
        if (state.enableCreditMall) add("信用")
        if (state.enableFarmSanity) add("刷理智")
    }
    TonalGroupCard {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = if (compact) 34.dp else 44.dp)
                .clickable(onClick = onOpenPlan)
                .padding(horizontal = 14.dp, vertical = if (compact) 6.dp else 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                "日常计划",
                fontSize = 12.sp,
                fontWeight = FontWeight.Black,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Icon(
                Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = "日常计划",
                tint = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(18.dp),
            )
        }
        GroupDivider(color = swiss.ruleMuted)
        FlowRow(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = onOpenPlan)
                .padding(horizontal = 12.dp, vertical = if (compact) 8.dp else 12.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            if (tags.isEmpty()) {
                SwissTag(text = "未启用")
            } else {
                tags.forEach { tag -> SwissTag(text = tag) }
            }
        }
    }
}

/** 双栏跨页右栏：AI 作战模型状态速达卡。 */
@Composable
private fun CombatStatusSideCard(
    state: RuntimeState,
    onOpenCalibration: () -> Unit,
) {
    val swiss = SwissTokens.current
    val (tagText, tagBg, tagFg) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> Triple("就绪", swiss.acid, swiss.onAcid)
        CombatModelStatus.DEMO_MOCK -> Triple("演示", MaterialTheme.colorScheme.surfaceContainerHigh, MaterialTheme.colorScheme.onSurface)
        CombatModelStatus.NOT_IMPORTED -> Triple("未导入", MaterialTheme.colorScheme.surface, MaterialTheme.colorScheme.onSurfaceVariant)
    }
    TonalGroupCard {
        GroupRow(
            title = "模型与校准",
            onClick = onOpenCalibration,
            trailing = {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    SwissTag(text = tagText, containerColor = tagBg, contentColor = tagFg, borderColor = swiss.rule)
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = "模型与校准",
                        tint = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(18.dp),
                    )
                }
            },
        )
    }
}

/** 双栏跨页右栏：运行/暂停/收工态记录速览卡。 */
@Composable
private fun RecordsQuickSideCard(
    state: RuntimeState,
    onOpenRecords: () -> Unit,
) {
    val swiss = SwissTokens.current
    val latest = state.runHistory.firstOrNull()
    TonalGroupCard {
        GroupRow(
            title = "运行记录",
            onClick = onOpenRecords,
            trailing = {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    if (latest != null) {
                        SwissTag(
                            text = if (latest.ok) "完成" else "停机",
                            containerColor = if (latest.ok) swiss.acid else MaterialTheme.colorScheme.errorContainer,
                            contentColor = if (latest.ok) swiss.onAcid else MaterialTheme.colorScheme.onErrorContainer,
                            borderColor = if (latest.ok) swiss.rule else MaterialTheme.colorScheme.error,
                        )
                    }
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = "历史记录",
                        tint = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(18.dp),
                    )
                }
            },
        )
    }
}

/** 日常态下的单行 AI 作战切换条：悬浮小窗压至 40dp，标准态 56dp。 */
@Composable
private fun CombatAiCompactCard(
    state: RuntimeState,
    compact: Boolean = false,
    onEnterCombatAi: () -> Unit,
) {
    val swiss = SwissTokens.current
    val (tagText, tagBg, tagFg) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> Triple("就绪", swiss.acid, swiss.onAcid)
        CombatModelStatus.DEMO_MOCK -> Triple("演示", MaterialTheme.colorScheme.surfaceContainerHigh, MaterialTheme.colorScheme.onSurface)
        CombatModelStatus.NOT_IMPORTED -> Triple("未导入", MaterialTheme.colorScheme.surface, MaterialTheme.colorScheme.onSurfaceVariant)
    }

    TonalGroupCard(borderWidth = if (compact) swiss.ruleBold else swiss.ruleHeavy) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = if (compact) 40.dp else 56.dp)
                .clickable(onClick = onEnterCombatAi)
                .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 8.dp else 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                "AI 作战",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.weight(1f),
            )
            SwissTag(
                text = tagText,
                containerColor = tagBg,
                contentColor = tagFg,
                borderColor = swiss.rule,
            )
            Icon(
                Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                contentDescription = "进入 AI 作战",
                tint = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(18.dp),
            )
        }
    }
}

/** AI 作战主卡：仅预演/接管双格切换 + 模型与校准入口 + 核心开关。 */
@Composable
private fun CombatAiHeroCard(
    state: RuntimeState,
    compact: Boolean = false,
    onBackToDaily: () -> Unit,
    onSelectExecMode: (CombatExecMode) -> Unit,
    onUpdateCombatOption: ((RuntimeState) -> RuntimeState) -> Unit,
    onOpenCalibration: () -> Unit,
) {
    val swiss = SwissTokens.current
    val (modelTag, tagBg, tagFg) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> Triple("就绪", swiss.acid, swiss.onAcid)
        CombatModelStatus.DEMO_MOCK -> Triple("演示", MaterialTheme.colorScheme.surfaceContainerHigh, MaterialTheme.colorScheme.onSurface)
        CombatModelStatus.NOT_IMPORTED -> Triple("未导入", MaterialTheme.colorScheme.surface, MaterialTheme.colorScheme.onSurfaceVariant)
    }
    val isTakeover = state.combatExecMode == CombatExecMode.TAKEOVER &&
        state.combatModelStatus != CombatModelStatus.NOT_IMPORTED

    TonalGroupCard(
        borderWidth = swiss.ruleHeavy,
        hardShadow = true,
        shadowOffset = if (compact) 3.dp else swiss.heroShadowOffset,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = if (compact) 40.dp else 48.dp)
                .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 6.dp else 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                "AI 作战",
                style = MaterialTheme.typography.titleLarge,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Box(
                modifier = Modifier
                    .heightIn(min = if (compact) 40.dp else 48.dp)
                    .clickable(role = Role.Button, onClick = onBackToDaily),
                contentAlignment = Alignment.Center,
            ) {
                Surface(
                    shape = RectangleShape,
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                ) {
                    Box(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            "← 日常",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Black,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                }
            }
        }

        GroupDivider(color = swiss.rule, thickness = swiss.ruleHeavy)

        Box(modifier = Modifier.padding(if (compact) 10.dp else 16.dp)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(IntrinsicSize.Min)
                    .border(swiss.ruleHeavy, swiss.rule),
            ) {
                CombatExecSegment(
                    title = "仅预演",
                    selected = !isTakeover,
                    compact = compact,
                    onClick = { onSelectExecMode(CombatExecMode.DRY_RUN) },
                    modifier = Modifier.weight(1f),
                )
                Box(
                    modifier = Modifier
                        .width(swiss.ruleHeavy)
                        .fillMaxHeight()
                        .background(swiss.rule),
                )
                CombatExecSegment(
                    title = "接管",
                    selected = isTakeover,
                    compact = compact,
                    onClick = { onSelectExecMode(CombatExecMode.TAKEOVER) },
                    modifier = Modifier.weight(1f),
                )
            }
        }

        GroupDivider(color = swiss.ruleMuted)

        GroupRow(
            title = "模型与校准",
            onClick = onOpenCalibration,
            trailing = {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    SwissTag(
                        text = modelTag,
                        containerColor = tagBg,
                        contentColor = tagFg,
                        borderColor = swiss.rule,
                    )
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = "模型与校准",
                        tint = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(18.dp),
                    )
                }
            },
        )
        GroupDivider()
        GroupSwitchRow(
            title = "幽灵覆层",
            checked = state.combatGhostOverlay,
            onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatGhostOverlay = v) } },
        )
        GroupDivider()
        GroupSwitchRow(
            title = "跨局记忆",
            checked = state.combatRetryMemory,
            onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatRetryMemory = v) } },
        )
        GroupDivider()
        GroupSwitchRow(
            title = "触屏暂停",
            checked = state.combatInterruptOnTouch,
            onCheckedChange = { v -> onUpdateCombatOption { it.copy(combatInterruptOnTouch = v) } },
        )
    }
}

@Composable
private fun CombatExecSegment(
    title: String,
    selected: Boolean,
    compact: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val swiss = SwissTokens.current
    val bg = if (selected) swiss.acid else MaterialTheme.colorScheme.surface
    val fg = if (selected) swiss.onAcid else MaterialTheme.colorScheme.onSurfaceVariant
    Box(
        modifier = modifier
            .heightIn(min = if (compact) 40.dp else 48.dp)
            .background(bg)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(vertical = if (compact) 8.dp else 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            title,
            fontSize = if (compact) 14.sp else 15.sp,
            fontWeight = FontWeight.Black,
            color = fg,
            maxLines = 1,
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
    compact: Boolean = false,
    onDropToDryRun: () -> Unit,
) {
    val swiss = SwissTokens.current
    val hud by RuntimeBus.combatHud.collectAsState()
    val isDryRun = state.combatExecMode == CombatExecMode.DRY_RUN || hud.dryRun
    val confPct = (hud.confidence * 100f).toInt().coerceIn(0, 100)
    val telemetry = String.format(Locale.US, "%.1f FPS · %d%%", hud.fps, confPct)

    TonalGroupCard(
        borderWidth = swiss.ruleHeavy,
        hardShadow = true,
        shadowOffset = if (compact) 3.dp else swiss.heroShadowOffset,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 8.dp else 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            SwissTag(
                text = if (isDryRun) "仅预演" else "接管",
                containerColor = if (isDryRun) MaterialTheme.colorScheme.surfaceContainerHigh else swiss.acid,
                contentColor = if (isDryRun) MaterialTheme.colorScheme.onSurface else swiss.onAcid,
                borderColor = swiss.rule,
            )
            Text(
                telemetry,
                style = swiss.monoNumStyle.copy(fontSize = 13.sp),
                color = MaterialTheme.colorScheme.onSurface,
            )
        }

        GroupDivider(color = swiss.rule, thickness = swiss.ruleHeavy)

        Column(
            modifier = Modifier.padding(if (compact) 12.dp else 16.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 12.dp),
        ) {
            Text(
                hud.badgeText.ifBlank { "观察中" },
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
                    SwissTag(text = "试打 #${hud.trialIdx.coerceAtLeast(1)}")
                }
                if (hud.backendTag.isNotBlank()) {
                    SwissTag(text = hud.backendTag)
                }
                if (!isDryRun) {
                    OutlinedButton(
                        onClick = onDropToDryRun,
                        shape = RectangleShape,
                        border = BorderStroke(swiss.ruleHeavy, MaterialTheme.colorScheme.error),
                        colors = ButtonDefaults.outlinedButtonColors(
                            containerColor = MaterialTheme.colorScheme.errorContainer,
                            contentColor = MaterialTheme.colorScheme.onErrorContainer,
                        ),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    ) {
                        Text("降为预演", fontSize = 12.sp, fontWeight = FontWeight.Black)
                    }
                }
            }

            if (state.lastGestureStatus.isNotBlank() && state.lastGestureStatus != "—") {
                Text(
                    state.lastGestureStatus,
                    style = swiss.monoNumStyle.copy(fontSize = 12.sp, fontWeight = FontWeight.Normal),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            hud.failSafeReason?.takeIf { it.isNotBlank() }?.let { reason ->
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RectangleShape,
                    color = MaterialTheme.colorScheme.errorContainer,
                    border = BorderStroke(swiss.ruleThin, MaterialTheme.colorScheme.error),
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
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun RunningHeroCard(state: RuntimeState, compact: Boolean = false) {
    val swiss = SwissTokens.current
    val totalSteps = state.taskTotal.coerceAtLeast(1)
    val currentStep = (state.taskIndex + 1).coerceIn(1, totalSteps)
    val stage = state.targetStage.trim().ifEmpty { "上次" }
    val isFarming = state.activeTaskLabel.contains("刷理智") && state.maxRounds > 0
    val bigNumber = if (isFarming) {
        "${state.farmRound.coerceAtLeast(1)}/${state.maxRounds}"
    } else {
        "$currentStep/$totalSteps"
    }
    val progress = if (isFarming) {
        (state.farmRound.coerceAtLeast(1).toFloat() / state.maxRounds.toFloat()).coerceIn(0f, 1f)
    } else {
        (currentStep.toFloat() / totalSteps.toFloat()).coerceIn(0f, 1f)
    }

    TonalGroupCard(
        borderWidth = swiss.ruleHeavy,
        hardShadow = true,
        shadowOffset = if (compact) 3.dp else swiss.heroShadowOffset,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 8.dp else 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(
                modifier = Modifier.weight(1f),
                contentAlignment = Alignment.CenterStart,
            ) {
                SwissTag(
                    text = "${state.activeTaskLabel.ifEmpty { "日常" }} · $stage",
                    containerColor = swiss.acid,
                    contentColor = swiss.onAcid,
                    borderColor = swiss.rule,
                )
            }
            if (state.farmSanity >= 0) {
                Text(
                    "理智 ${state.farmSanity}",
                    style = swiss.monoNumStyle.copy(fontSize = 14.sp),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    softWrap = false,
                )
            }
        }

        GroupDivider(color = swiss.rule, thickness = swiss.ruleHeavy)

        Column(
            modifier = Modifier.padding(if (compact) 12.dp else 16.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 14.dp),
        ) {
            Text(
                text = bigNumber,
                style = if (compact) swiss.displayStageCompactStyle else swiss.displayStageStyle,
                color = MaterialTheme.colorScheme.onSurface,
            )
            // 瑞士硬框进度条：深炭底轨配印刷主墨填充，浅/深色及三款主墨下均保持高对比度
            val trackColor = if (swiss.isDark) swiss.onAcid else swiss.ink
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(if (compact) 10.dp else 14.dp)
                    .background(trackColor)
                    .border(swiss.ruleHeavy, swiss.rule),
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(progress)
                        .fillMaxHeight()
                        .background(swiss.acid),
                )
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
    val swiss = SwissTokens.current
    TonalGroupCard(
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        borderWidth = swiss.ruleHeavy,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            SwissTag(
                text = "已暂停",
                containerColor = MaterialTheme.colorScheme.tertiaryContainer,
                contentColor = MaterialTheme.colorScheme.onTertiaryContainer,
                borderColor = swiss.rule,
            )
            if (state.workMode == WorkMode.COMBAT_AI) {
                val isTakeover = state.combatExecMode == CombatExecMode.TAKEOVER &&
                    state.combatModelStatus != CombatModelStatus.NOT_IMPORTED
                SwissTag(
                    text = if (isTakeover) "接管" else "仅预演",
                    containerColor = if (isTakeover) swiss.acid else MaterialTheme.colorScheme.surface,
                    contentColor = if (isTakeover) swiss.onAcid else MaterialTheme.colorScheme.onSurface,
                    borderColor = swiss.rule,
                )
            }
        }

        GroupDivider(color = swiss.ruleMuted)

        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (state.workMode == WorkMode.COMBAT_AI) {
                val reason = state.stopHint ?: state.message.takeIf { it.isNotBlank() }
                if (!reason.isNullOrBlank()) {
                    Text(
                        reason,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (state.combatExecMode == CombatExecMode.TAKEOVER) {
                        OutlinedButton(
                            onClick = onDropToDryRun,
                            shape = RectangleShape,
                            border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        ) {
                            Text("降为预演", fontSize = 12.sp, fontWeight = FontWeight.Black)
                        }
                    } else {
                        Button(
                            onClick = onUpgradeToTakeover,
                            shape = RectangleShape,
                            border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = swiss.acid,
                                contentColor = swiss.onAcid,
                            ),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        ) {
                            Text("切为接管", fontSize = 12.sp, fontWeight = FontWeight.Black)
                        }
                    }
                    OutlinedButton(
                        onClick = onOpenCalibration,
                        shape = RectangleShape,
                        border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    ) {
                        Text("校准", fontSize = 12.sp, fontWeight = FontWeight.Black)
                    }
                }
            } else if (state.activeTaskLabel.isNotEmpty()) {
                Text(
                    state.activeTaskLabel,
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
        }
    }
}

@Composable
private fun FinishedHeroCard(
    state: RuntimeState,
    compact: Boolean = false,
    onOpenRecords: () -> Unit,
    onOpenDebug: () -> Unit,
) {
    val swiss = SwissTokens.current
    val failSafe = isFailSafeState(state)
    val borderColor = if (failSafe) MaterialTheme.colorScheme.error else swiss.rule
    val headerBg = if (failSafe) MaterialTheme.colorScheme.error else swiss.acid
    val headerFg = if (failSafe) MaterialTheme.colorScheme.onError else swiss.onAcid
    val bodyBg = if (failSafe) MaterialTheme.colorScheme.errorContainer else MaterialTheme.colorScheme.surface
    val bodyFg = if (failSafe) MaterialTheme.colorScheme.onErrorContainer else MaterialTheme.colorScheme.onSurface

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .swissHardShadow(
                offset = if (compact) 3.dp else swiss.heroShadowOffset,
                color = if (failSafe) MaterialTheme.colorScheme.error else swiss.shadow,
            ),
        shape = RectangleShape,
        color = bodyBg,
        border = BorderStroke(swiss.ruleHeavy, borderColor),
    ) {
        Column {
            if (failSafe) {
                // 红黑斜纹安全熔断警示带，第一时间强化安全停机视觉辨识
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .swissHazardStripes(
                            stripeColor = MaterialTheme.colorScheme.error,
                            backgroundColor = Color(0xFF101010),
                        ),
                )
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(headerBg)
                    .padding(horizontal = if (compact) 12.dp else 16.dp, vertical = if (compact) 8.dp else 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (failSafe) {
                    Icon(
                        Icons.Rounded.Warning,
                        contentDescription = null,
                        tint = headerFg,
                        modifier = Modifier.size(16.dp),
                    )
                }
                Text(
                    if (failSafe) "已安全停机" else "已完成",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Black,
                    color = headerFg,
                )
            }
            Column(
                modifier = Modifier.padding(if (compact) 12.dp else 16.dp),
                verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 12.dp),
            ) {
                Text(
                    state.stopHint ?: if (failSafe) "需人工查看" else "全部收工",
                    style = MaterialTheme.typography.titleLarge,
                    color = bodyFg,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = onOpenRecords,
                        shape = RectangleShape,
                        border = BorderStroke(swiss.ruleHeavy, borderColor),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (failSafe) MaterialTheme.colorScheme.error
                            else MaterialTheme.colorScheme.surfaceContainerLow,
                            contentColor = if (failSafe) MaterialTheme.colorScheme.onError
                            else MaterialTheme.colorScheme.onSurface,
                        ),
                    ) {
                        Text("明细", fontWeight = FontWeight.Black)
                    }
                    if (failSafe) {
                        OutlinedButton(
                            onClick = onOpenDebug,
                            shape = RectangleShape,
                            border = BorderStroke(swiss.ruleHeavy, MaterialTheme.colorScheme.error),
                        ) {
                            Text("日志", color = bodyFg, fontWeight = FontWeight.Black)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun AttentionBanner(items: List<AttentionUi>, onDismiss: () -> Unit) {
    val swiss = SwissTokens.current
    val lead = items.first()
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RectangleShape,
        color = MaterialTheme.colorScheme.tertiaryContainer,
        border = BorderStroke(swiss.ruleHeavy, swiss.rule),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Icon(
                Icons.Rounded.Star,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onTertiaryContainer,
                modifier = Modifier.size(18.dp),
            )
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    lead.title,
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                )
                val sub = if (items.size > 1) "${lead.detail} · ${items.size}项" else lead.detail
                if (sub.isNotBlank()) {
                    Text(
                        sub,
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.85f),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
            TextButton(onClick = onDismiss) {
                Text(
                    "知道了",
                    fontWeight = FontWeight.Black,
                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                )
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
    compact: Boolean,
    compactHeight: Boolean,
    onStart: () -> Unit,
    onPause: () -> Unit,
    onResume: () -> Unit,
    onStop: () -> Unit,
    onOpenA11y: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val swiss = SwissTokens.current
    val ctaHeight = when {
        compact -> 48.dp
        compactHeight -> 54.dp
        else -> 60.dp
    }
    val shadowDp = if (compact) 3.dp else swiss.heroShadowOffset
    val ctaTextSize = if (compact) 15.sp else 19.sp

    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        when {
            !state.accessibilityReady -> {
                Button(
                    onClick = onOpenA11y,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.error,
                        contentColor = MaterialTheme.colorScheme.onError,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(ctaHeight)
                        .swissHardShadow(shadowDp, swiss.shadow),
                ) {
                    Text("开启无障碍", fontSize = ctaTextSize, fontWeight = FontWeight.Black)
                }
            }
            // 优先于 paused 匹配：熔断停机后展示「重新开始」，绝不滞留在不可恢复的「继续」按钮
            finished -> {
                Button(
                    onClick = onStart,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = swiss.acid,
                        contentColor = swiss.onAcid,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(ctaHeight)
                        .swissHardShadow(shadowDp, swiss.shadow),
                ) {
                    if (isFailSafe) {
                        Icon(Icons.Rounded.Refresh, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                    } else {
                        Text("▶", fontSize = if (compact) 13.sp else 15.sp, fontWeight = FontWeight.Black)
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(
                        if (isFailSafe) "重新开始" else "再来一轮",
                        fontSize = ctaTextSize,
                        fontWeight = FontWeight.Black,
                    )
                }
            }
            running -> {
                Button(
                    onClick = onPause,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = swiss.ink,
                        contentColor = MaterialTheme.colorScheme.background,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(ctaHeight)
                        .swissHardShadow(shadowDp, swiss.shadow),
                ) {
                    Text("暂停", fontSize = ctaTextSize, fontWeight = FontWeight.Black)
                }
                OutlinedButton(
                    onClick = onStop,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, MaterialTheme.colorScheme.error),
                    colors = ButtonDefaults.outlinedButtonColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                        contentColor = MaterialTheme.colorScheme.onErrorContainer,
                    ),
                    modifier = Modifier.height(ctaHeight),
                    contentPadding = PaddingValues(horizontal = if (compact) 16.dp else 24.dp),
                ) {
                    Text("停止", fontSize = if (compact) 14.sp else 16.sp, fontWeight = FontWeight.Black)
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
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = swiss.acid,
                        contentColor = swiss.onAcid,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(ctaHeight)
                        .swissHardShadow(shadowDp, swiss.shadow),
                ) {
                    Text("▶", fontSize = if (compact) 13.sp else 15.sp, fontWeight = FontWeight.Black)
                    Spacer(Modifier.width(8.dp))
                    Text(resumeLabel, fontSize = ctaTextSize, fontWeight = FontWeight.Black)
                }
                OutlinedButton(
                    onClick = onStop,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.outlinedButtonColors(
                        containerColor = MaterialTheme.colorScheme.surface,
                        contentColor = MaterialTheme.colorScheme.onSurface,
                    ),
                    modifier = Modifier.height(ctaHeight),
                    contentPadding = PaddingValues(horizontal = if (compact) 16.dp else 22.dp),
                ) {
                    Text("停止", fontSize = if (compact) 14.sp else 16.sp, fontWeight = FontWeight.Black)
                }
            }
            else -> {
                val startLabel = when {
                    state.workMode == WorkMode.COMBAT_AI -> {
                        if (state.combatExecMode == CombatExecMode.DRY_RUN ||
                            state.combatModelStatus == CombatModelStatus.NOT_IMPORTED
                        ) "启动预演" else "启动接管"
                    }
                    state.farmMode -> "开始除草"
                    else -> "开始捕获"
                }
                Button(
                    onClick = onStart,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleHeavy, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = swiss.acid,
                        contentColor = swiss.onAcid,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(ctaHeight)
                        .swissHardShadow(shadowDp, swiss.shadow),
                ) {
                    Text("▶", fontSize = if (compact) 13.sp else 15.sp, fontWeight = FontWeight.Black)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        startLabel,
                        fontSize = ctaTextSize,
                        fontWeight = FontWeight.Black,
                    )
                }
            }
        }
    }
}

@Composable
private fun PlanSheetContent(
    state: RuntimeState,
    compact: Boolean = false,
    onUpdate: ((RuntimeState) -> RuntimeState) -> Unit,
    onClose: () -> Unit,
) {
    val swiss = SwissTokens.current
    val editable = !state.capturing
    var customStage by remember(state.targetStage) { mutableStateOf(state.targetStage) }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .imePadding()
            .padding(horizontal = if (compact) 12.dp else 20.dp)
            .padding(bottom = if (compact) 16.dp else 28.dp),
        verticalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("日常计划", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) {
                Text("完成", fontWeight = FontWeight.Black, color = MaterialTheme.colorScheme.onBackground)
            }
        }

        TonalGroupCard {
            GroupSwitchRow("邮件奖励", state.enableCheckinMissions, editable) { v ->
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
                GroupSwitchRow("理智顶液", state.allowRefill, editable) { v ->
                    onUpdate { it.copy(allowRefill = v) }
                }
                GroupDivider()
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedTextField(
                        value = customStage,
                        onValueChange = {
                            customStage = it.uppercase(Locale.US).take(12)
                            onUpdate { s -> s.copy(targetStage = customStage.trim()) }
                        },
                        enabled = editable,
                        singleLine = true,
                        label = { Text("自定义关卡") },
                        placeholder = { Text("留空续刷") },
                        textStyle = swiss.monoNumStyle.copy(fontSize = 15.sp),
                        shape = RectangleShape,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = swiss.rule,
                            unfocusedBorderColor = swiss.ruleMuted,
                        ),
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }

        if (state.enableRecruit) {
            TonalGroupCard {
                GroupSwitchRow("刷新 3★ 词条", state.allowRecruitRefresh, editable) { v ->
                    onUpdate { it.copy(allowRecruitRefresh = v) }
                }
            }
        }
    }
}

@Composable
private fun RecordsSheetContent(
    state: RuntimeState,
    compact: Boolean = false,
    onClearHistory: () -> Unit,
    onClose: () -> Unit,
) {
    val swiss = SwissTokens.current
    val fmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.US) }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .imePadding()
            .padding(horizontal = if (compact) 12.dp else 20.dp)
            .padding(bottom = if (compact) 16.dp else 28.dp),
        verticalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("记录", style = MaterialTheme.typography.titleLarge)
            Row {
                if (state.runHistory.isNotEmpty()) {
                    TextButton(onClick = onClearHistory) {
                        Text("清空", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                TextButton(onClick = onClose) {
                    Text("关闭", fontWeight = FontWeight.Black, color = MaterialTheme.colorScheme.onBackground)
                }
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
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                "${fmt.format(Date(item.finishedAtMs))} · ${item.title}",
                                style = swiss.monoNumStyle.copy(fontSize = 14.sp),
                                color = MaterialTheme.colorScheme.onSurface,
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
                        SwissTag(
                            text = if (item.ok) "完成" else "停机",
                            containerColor = if (item.ok) swiss.acid else MaterialTheme.colorScheme.errorContainer,
                            contentColor = if (item.ok) swiss.onAcid else MaterialTheme.colorScheme.onErrorContainer,
                            borderColor = if (item.ok) swiss.rule else MaterialTheme.colorScheme.error,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TaskReportRow(r: TaskReportUi) {
    val swiss = SwissTokens.current
    val (glyph, tint) = when (r.status) {
        "done" -> "✓" to MaterialTheme.colorScheme.onSurface
        "running" -> "▶" to MaterialTheme.colorScheme.onSurface
        "failed" -> "✗" to MaterialTheme.colorScheme.error
        "skipped" -> "–" to MaterialTheme.colorScheme.onSurfaceVariant
        else -> "○" to swiss.ruleMuted
    }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(glyph, style = swiss.monoNumStyle, color = tint)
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
    compact: Boolean = false,
    onUpdate: ((RuntimeState) -> RuntimeState) -> Unit,
    onOpenDebug: () -> Unit,
    onClose: () -> Unit,
) {
    val swiss = SwissTokens.current
    val themeOptions = listOf("light" to "浅色", "dark" to "深色", "system" to "跟随系统")

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .imePadding()
            .padding(horizontal = if (compact) 12.dp else 20.dp)
            .padding(bottom = if (compact) 16.dp else 28.dp),
        verticalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("设置", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) {
                Text("完成", fontWeight = FontWeight.Black, color = MaterialTheme.colorScheme.onBackground)
            }
        }

        // 外观三选一墨框条
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Min)
                .border(swiss.ruleHeavy, swiss.rule),
        ) {
            themeOptions.forEachIndexed { idx, (key, label) ->
                if (idx > 0) {
                    Box(
                        modifier = Modifier
                            .width(swiss.ruleHeavy)
                            .fillMaxHeight()
                            .background(swiss.rule),
                    )
                }
                val selected = state.themeMode == key || (key == "system" && state.themeMode !in setOf("light", "dark"))
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .background(if (selected) swiss.acid else MaterialTheme.colorScheme.surface)
                        .clickable(role = Role.Button) {
                            onUpdate { it.copy(themeMode = key) }
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        label,
                        fontSize = 14.sp,
                        fontWeight = if (selected) FontWeight.Black else FontWeight.Bold,
                        color = if (selected) swiss.onAcid else MaterialTheme.colorScheme.onSurface,
                    )
                }
            }
        }

        // 三款标志性印刷主墨色块条：酸柠 | 信号橙 | 电光青
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Min)
                .border(swiss.ruleHeavy, swiss.rule),
        ) {
            SWISS_ACCENTS.forEachIndexed { idx, spec ->
                if (idx > 0) {
                    Box(
                        modifier = Modifier
                            .width(swiss.ruleHeavy)
                            .fillMaxHeight()
                            .background(swiss.rule),
                    )
                }
                val selected = swiss.accentKey == spec.key
                val swatchColor = if (swiss.isDark) spec.darkAccent else spec.lightAccent
                val cellBg = when {
                    selected && !swiss.isDark -> swiss.ink
                    selected && swiss.isDark -> swatchColor
                    else -> MaterialTheme.colorScheme.surface
                }
                val cellFg = when {
                    selected && !swiss.isDark -> swatchColor
                    selected && swiss.isDark -> spec.darkOnAccent
                    else -> MaterialTheme.colorScheme.onSurface
                }
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .background(cellBg)
                        .clickable(role = Role.Button) {
                            onUpdate { it.copy(uiAccent = spec.key) }
                        }
                        .padding(horizontal = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                ) {
                    Box(
                        modifier = Modifier
                            .size(14.dp)
                            .background(swatchColor)
                            .border(1.5.dp, if (selected && swiss.isDark) spec.darkOnAccent else swiss.rule),
                    )
                    Text(
                        spec.label,
                        fontSize = 13.sp,
                        fontWeight = if (selected) FontWeight.Black else FontWeight.Bold,
                        color = cellFg,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }
        }

        TonalGroupCard {
            GroupSwitchRow(
                title = "操作提示",
                checked = state.dailyActionOverlay,
            ) { checked ->
                onUpdate { it.copy(dailyActionOverlay = checked) }
                // 关闭后立即清空当前画布残留涟漪，避免屏幕滞留过期提示
                if (!checked) RuntimeBus.clearCombatHud()
            }
            GroupDivider()
            GroupSwitchRow("影子模式", state.uiShadowMode) { checked ->
                RuntimeBus.update { it.copy(uiShadowMode = checked) }
                CaptureService.reloadFarm()
            }
            GroupDivider()
            GroupRow(
                title = "调试工具",
                onClick = onOpenDebug,
                trailing = {
                    Icon(
                        Icons.AutoMirrored.Rounded.KeyboardArrowRight,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurface,
                    )
                },
            )
        }
    }
}

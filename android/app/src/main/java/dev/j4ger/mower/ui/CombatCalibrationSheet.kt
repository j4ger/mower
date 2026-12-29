package dev.j4ger.mower.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.CombatHudState
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.NormArrowUi
import dev.j4ger.mower.NormRectUi
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.core.CombatDriver
import dev.j4ger.mower.core.CombatModelStore
import java.util.Locale
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

// 战术画布语义色：固定高对比深色战术面板，确保浅色/深色主题下覆盖层意图均清晰可辨
private val CanvasBg = Color(0xFF0E1519)
private val GridSoft = Color(0xFF8AA4B5)
private val DockAmber = Color(0xFFF5B841)
private val TileEmerald = Color(0xFF3EE8A5)
private val DragCyan = Color(0xFF5CE1E6)
private val DirSky = Color(0xFF7CC6FF)
private val RadialCoral = Color(0xFFFF9E64)

/**
 * 作战 AI 离线预演校准与模型管理抽屉。
 *
 * 为什么在未开游戏时就提供交互式 16:9 画布与 3 秒悬浮闪现：
 * 让用户在真正接管触控之前，离线确认 ONNX 模型状态、归一化坐标映射与覆盖层渲染链路，
 * 贯彻「先预演校验、后接管点击」的安全铁律。
 */
@Composable
fun CombatCalibrationSheetContent(
    state: RuntimeState,
    hint: String?,
    importingModel: Boolean,
    onImportModel: () -> Unit,
    onEnableDemo: () -> Unit,
    onSwitchToLocalV7: () -> Unit,
    onUpdateOption: ((RuntimeState) -> RuntimeState) -> Unit,
    onFlashOverlayPreview: (Int) -> Unit,
    onStartSafeDryRun: () -> Unit,
    onOpenA11y: () -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val dm = context.resources.displayMetrics
    // 优先使用捕获到的横屏基准尺寸；未捕获时按设备物理宽高推算横屏参考系
    val refW = if (state.screenW > 0) state.screenW else maxOf(dm.widthPixels, dm.heightPixels)
    val refH = if (state.screenH > 0) state.screenH else minOf(dm.widthPixels, dm.heightPixels)

    var previewStepIdx by rememberSaveable { mutableIntStateOf(0) }
    // 保留上一帧预览避免切换时闪烁，后台 Default 线程计算新帧以消除首次 dlopen 主线程卡顿
    var previewHud by remember { mutableStateOf(CombatHudState(badgeText = "战术预演")) }
    LaunchedEffect(previewStepIdx, refW, refH) {
        val next = withContext(Dispatchers.Default) {
            CombatDriver.previewDemoStep(refW, refH, previewStepIdx)
        }
        previewHud = next
    }

    // 演示态下探测磁盘是否已有本地 ONNX，允许一键切回而不必重新走文件选择器
    var hasLocalOnnx by remember { mutableStateOf(false) }
    LaunchedEffect(state.combatModelStatus, importingModel) {
        hasLocalOnnx = withContext(Dispatchers.IO) {
            CombatModelStore.probe(context).modelPath != null
        }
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
            Text("预演校准与模型管理", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) { Text("完成") }
        }

        if (!hint.isNullOrBlank()) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.tertiaryContainer,
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        Icons.Rounded.Info,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onTertiaryContainer,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        hint,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        color = MaterialTheme.colorScheme.onTertiaryContainer,
                    )
                }
            }
        }

        ModelPackStatusCard(
            state = state,
            importingModel = importingModel,
            hasLocalOnnx = hasLocalOnnx,
            onImportModel = onImportModel,
            onEnableDemo = onEnableDemo,
            onSwitchToLocalV7 = onSwitchToLocalV7,
        )

        PipelineVerifyStrip(state = state)

        CombatIntentPreviewCanvas(
            preview = previewHud,
            stepIdx = previewStepIdx,
            showGrid = state.combatShowGrid,
            onNextStep = { previewStepIdx += 1 },
        )

        CalibrationOptionsGroup(
            refW = refW,
            refH = refH,
            state = state,
            onUpdateOption = onUpdateOption,
        )

        if (!state.accessibilityReady) {
            // 无障碍服务未就绪时悬浮覆盖层不会挂载，提前禁用按钮并给出直达入口，避免静默无反应
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.errorContainer,
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "请先开启无障碍服务以显示战术覆盖层",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    TextButton(
                        onClick = onOpenA11y,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                    ) {
                        Text(
                            "去开启",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            FilledTonalButton(
                onClick = { onFlashOverlayPreview(previewStepIdx) },
                enabled = state.accessibilityReady,
                shape = CircleShape,
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp),
                contentPadding = PaddingValues(horizontal = 12.dp),
            ) {
                Text(
                    "闪现预演 3s",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Button(
                onClick = onStartSafeDryRun,
                enabled = state.accessibilityReady,
                shape = CircleShape,
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp),
                contentPadding = PaddingValues(horizontal = 12.dp),
            ) {
                Icon(
                    Icons.Rounded.PlayArrow,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
                Spacer(Modifier.width(4.dp))
                Text(
                    "开始预演",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

/** 作战模型包状态卡：展示导入状态、友好说明以及导入/演示/切回本地入口。 */
@Composable
private fun ModelPackStatusCard(
    state: RuntimeState,
    importingModel: Boolean,
    hasLocalOnnx: Boolean,
    onImportModel: () -> Unit,
    onEnableDemo: () -> Unit,
    onSwitchToLocalV7: () -> Unit,
) {
    val (statusTitle, badgeText, badgeBg, badgeFg) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> Quad(
            "V7 INT8 模型就绪",
            "已就绪",
            MaterialTheme.colorScheme.primaryContainer,
            MaterialTheme.colorScheme.onPrimaryContainer,
        )
        CombatModelStatus.DEMO_MOCK -> Quad(
            "演示模式（Mock 后端）",
            "演示中",
            MaterialTheme.colorScheme.secondaryContainer,
            MaterialTheme.colorScheme.onSecondaryContainer,
        )
        CombatModelStatus.NOT_IMPORTED -> Quad(
            "未导入作战模型",
            "待导入",
            MaterialTheme.colorScheme.tertiaryContainer,
            MaterialTheme.colorScheme.onTertiaryContainer,
        )
    }
    val modelSummary = when {
        state.combatModelInfo.isNotBlank() && state.combatModelStatus != CombatModelStatus.NOT_IMPORTED ->
            state.combatModelInfo
        else -> "支持导入本地 .onnx 模型（≤256 MB）"
    }
    val showSwitchBackLocal = state.combatModelStatus == CombatModelStatus.DEMO_MOCK && hasLocalOnnx

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        statusTitle,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        modelSummary,
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Surface(
                    shape = CircleShape,
                    color = badgeBg,
                ) {
                    Text(
                        badgeText,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = badgeFg,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                FilledTonalButton(
                    onClick = onImportModel,
                    enabled = !importingModel,
                    shape = CircleShape,
                    modifier = Modifier.weight(1f),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                ) {
                    if (importingModel) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(15.dp),
                            strokeWidth = 2.dp,
                        )
                        Spacer(Modifier.width(6.dp))
                    }
                    Text(
                        if (importingModel) "导入中…" else "导入 ONNX",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                if (showSwitchBackLocal) {
                    OutlinedButton(
                        onClick = onSwitchToLocalV7,
                        enabled = !importingModel,
                        shape = CircleShape,
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    ) {
                        Text(
                            "切回本地 V7",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                } else {
                    OutlinedButton(
                        onClick = onEnableDemo,
                        enabled = !importingModel && state.combatModelStatus != CombatModelStatus.DEMO_MOCK,
                        shape = CircleShape,
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    ) {
                        Text(
                            "演示模式",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
    }
}

/** 3 节点诚实就绪条：仅展示可静态核验的真实前置条件，单行紧凑适配 360dp 窄屏。 */
@Composable
private fun PipelineVerifyStrip(state: RuntimeState) {
    val hasModelOrDemo = state.combatModelStatus != CombatModelStatus.NOT_IMPORTED
    val nodes = listOf(
        "无障碍" to state.accessibilityReady,
        "模型/演示" to hasModelOrDemo,
        "战术覆层" to (state.combatGhostOverlay && state.accessibilityReady),
    )

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                nodes.forEachIndexed { idx, (label, ready) ->
                    Surface(
                        modifier = Modifier.weight(1f),
                        shape = CircleShape,
                        color = if (ready) MaterialTheme.colorScheme.secondaryContainer
                        else MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Box(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                label,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = if (ready) MaterialTheme.colorScheme.onSecondaryContainer
                                else MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    if (idx < nodes.lastIndex) {
                        Text(
                            "→",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f),
                        )
                    }
                }
            }
            Text(
                "真机建议选择「共享单个应用 → 明日方舟」避免覆盖层入帧",
                fontSize = 12.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/**
 * 16:9 离线战术意图预演画布：
 * 直接消费 [CombatDriver.previewDemoStep] 的归一化几何投影，验证选位框、编队槽、拖拽弧线、朝向与技能目标环。
 */
@Composable
private fun CombatIntentPreviewCanvas(
    preview: CombatHudState,
    stepIdx: Int,
    showGrid: Boolean,
    onNextStep: () -> Unit,
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column {
                    Text(
                        "战术意图离线预演",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        "模拟帧 #${stepIdx + 1} · 归一化坐标系",
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                FilledTonalButton(
                    onClick = onNextStep,
                    shape = CircleShape,
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                ) {
                    Icon(
                        Icons.Rounded.Refresh,
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                    Spacer(Modifier.width(4.dp))
                    Text("切换预演帧", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(16f / 9f)
                    .clip(RoundedCornerShape(18.dp))
                    .background(CanvasBg),
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    drawTacticalGrid(showGrid = showGrid)
                    preview.dockBox?.let { drawTacticalBox(it, DockAmber, withCorners = false) }
                    preview.tileBox?.let { drawTacticalBox(it, TileEmerald, withCorners = true) }
                    preview.dragArrow?.let { drawCurvedDragArrow(it, DragCyan) }
                    preview.dirVector?.let { drawDirectionChevron(it, DirSky) }
                    preview.radialTarget?.let { drawRadialTargetRing(it, RadialCoral) }
                }

                // 顶栏状态角标用 Compose 文本渲染，避免原生 Canvas 中文字体回落发虚
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Box(modifier = Modifier.weight(1f)) {
                        Surface(
                            shape = CircleShape,
                            color = Color(0xCC13222B),
                        ) {
                            val safeConf = if (preview.confidence.isFinite()) preview.confidence else 0f
                            val confPct = (safeConf * 100f).toInt().coerceIn(0, 100)
                            Text(
                                "${preview.badgeText.ifBlank { "战术预演" }} · $confPct%",
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFFE7F6EE),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }
                    Surface(
                        shape = CircleShape,
                        color = Color(0xB3192630),
                    ) {
                        Text(
                            preview.backendTag.ifBlank { "离线预演" },
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium,
                            color = Color(0xFFAEC7D4),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        )
                    }
                }

                preview.failSafeReason?.takeIf { it.isNotBlank() }?.let { reason ->
                    Surface(
                        modifier = Modifier
                            .align(Alignment.BottomStart)
                            .padding(10.dp),
                        shape = CircleShape,
                        color = Color(0xDD7B1D1D),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Icon(
                                Icons.Rounded.Warning,
                                contentDescription = null,
                                tint = Color(0xFFFFDAD6),
                                modifier = Modifier.size(13.dp),
                            )
                            Text(
                                reason,
                                fontSize = 11.sp,
                                color = Color(0xFFFFDAD6),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }
        }
    }
}

/** 校准选项组：展示横屏画面基准比例与覆层/手势日志开关。 */
@Composable
private fun CalibrationOptionsGroup(
    refW: Int,
    refH: Int,
    state: RuntimeState,
    onUpdateOption: ((RuntimeState) -> RuntimeState) -> Unit,
) {
    val ratio = if (refH > 0) refW.toFloat() / refH.toFloat() else 16f / 9f
    val ratioLabel = when {
        ratio in 1.74f..1.81f -> "16:9"
        ratio in 2.15f..2.26f -> "20:9"
        ratio in 2.08f..2.14f -> "19.5:9"
        else -> String.format(Locale.US, "%.2f:1", ratio)
    }
    val resValue = if (refW > 0 && refH > 0) "${refW}×${refH} ($ratioLabel)" else "待捕获校准"

    TonalGroupCard {
        GroupRow(title = "画面基准与宽高比", value = resValue)
        GroupDivider()
        GroupSwitchRow(
            title = "覆盖层显示参考网格",
            checked = state.combatShowGrid,
            onCheckedChange = { checked ->
                onUpdateOption { it.copy(combatShowGrid = checked) }
            },
        )
        GroupDivider()
        GroupSwitchRow(
            title = "记录预演手势日志",
            checked = state.combatLogDryRunGestures,
            onCheckedChange = { checked ->
                onUpdateOption { it.copy(combatLogDryRunGestures = checked) }
            },
        )
    }
}

private fun DrawScope.drawTacticalGrid(showGrid: Boolean) {
    val cols = if (showGrid) 12 else 6
    val rows = if (showGrid) 8 else 4
    val alpha = if (showGrid) 0.24f else 0.09f
    val strokePx = if (showGrid) 1.dp.toPx() else 0.75.dp.toPx()
    for (c in 1 until cols) {
        val x = size.width * c / cols
        drawLine(
            color = GridSoft.copy(alpha = alpha),
            start = Offset(x, 0f),
            end = Offset(x, size.height),
            strokeWidth = strokePx,
        )
    }
    for (r in 1 until rows) {
        val y = size.height * r / rows
        drawLine(
            color = GridSoft.copy(alpha = alpha),
            start = Offset(0f, y),
            end = Offset(size.width, y),
            strokeWidth = strokePx,
        )
    }
}

private fun NormRectUi.isFiniteRect(): Boolean =
    x0.isFinite() && y0.isFinite() && x1.isFinite() && y1.isFinite()

private fun NormArrowUi.isFiniteArrow(): Boolean =
    x1.isFinite() && y1.isFinite() && x2.isFinite() && y2.isFinite()

private fun DrawScope.drawTacticalBox(
    rect: NormRectUi,
    color: Color,
    withCorners: Boolean,
) {
    // 防御 NaN/Infinity 污染画布路径，保持与 TacticalGhostView 一致的几何健壮性
    if (!rect.isFiniteRect() || !size.width.isFinite() || !size.height.isFinite()) return
    val left = rect.x0.coerceIn(0f, 1f) * size.width
    val top = rect.y0.coerceIn(0f, 1f) * size.height
    val right = rect.x1.coerceIn(0f, 1f) * size.width
    val bottom = rect.y1.coerceIn(0f, 1f) * size.height
    val w = (right - left).coerceAtLeast(4f)
    val h = (bottom - top).coerceAtLeast(4f)
    if (!left.isFinite() || !top.isFinite() || !w.isFinite() || !h.isFinite()) return
    val corner = CornerRadius(6.dp.toPx(), 6.dp.toPx())

    drawRoundRect(
        color = color.copy(alpha = 0.16f),
        topLeft = Offset(left, top),
        size = Size(w, h),
        cornerRadius = corner,
    )
    drawRoundRect(
        color = color.copy(alpha = 0.92f),
        topLeft = Offset(left, top),
        size = Size(w, h),
        cornerRadius = corner,
        style = Stroke(width = 1.8.dp.toPx()),
    )

    if (withCorners) {
        val tick = min(w, h) * 0.28f
        val stroke = 2.6.dp.toPx()
        // 四角战术角标强化选位框聚焦感
        drawLine(color, Offset(left, top), Offset(left + tick, top), stroke, StrokeCap.Round)
        drawLine(color, Offset(left, top), Offset(left, top + tick), stroke, StrokeCap.Round)
        drawLine(color, Offset(right, top), Offset(right - tick, top), stroke, StrokeCap.Round)
        drawLine(color, Offset(right, top), Offset(right, top + tick), stroke, StrokeCap.Round)
        drawLine(color, Offset(left, bottom), Offset(left + tick, bottom), stroke, StrokeCap.Round)
        drawLine(color, Offset(left, bottom), Offset(left, bottom - tick), stroke, StrokeCap.Round)
        drawLine(color, Offset(right, bottom), Offset(right - tick, bottom), stroke, StrokeCap.Round)
        drawLine(color, Offset(right, bottom), Offset(right, bottom - tick), stroke, StrokeCap.Round)
    }
}

private fun DrawScope.drawCurvedDragArrow(arrow: NormArrowUi, color: Color) {
    if (!arrow.isFiniteArrow() || !size.width.isFinite() || !size.height.isFinite()) return
    val p0 = Offset(arrow.x1.coerceIn(0f, 1f) * size.width, arrow.y1.coerceIn(0f, 1f) * size.height)
    val p2 = Offset(arrow.x2.coerceIn(0f, 1f) * size.width, arrow.y2.coerceIn(0f, 1f) * size.height)
    val dx = p2.x - p0.x
    val dy = p2.y - p0.y
    val dist = hypot(dx, dy)
    if (!dist.isFinite() || dist < 4f) return

    // 向屏幕上方微微抬起贝塞尔控制点，还原干员从底栏拖入战场的弧线感
    val mid = Offset((p0.x + p2.x) * 0.5f, (p0.y + p2.y) * 0.5f)
    val lift = (dist * 0.16f).coerceIn(10f, 42f)
    val nx = -dy / dist
    val ny = dx / dist
    val ctrl = if (ny < 0f) {
        Offset(mid.x + nx * lift, mid.y + ny * lift)
    } else {
        Offset(mid.x - nx * lift, mid.y - ny * lift)
    }
    if (!ctrl.x.isFinite() || !ctrl.y.isFinite()) return

    val curve = Path().apply {
        moveTo(p0.x, p0.y)
        quadraticTo(ctrl.x, ctrl.y, p2.x, p2.y)
    }
    // 柔光底描边 + 实线核心，避免与底层网格混淆
    drawPath(
        path = curve,
        color = color.copy(alpha = 0.28f),
        style = Stroke(width = 6.dp.toPx(), cap = StrokeCap.Round),
    )
    drawPath(
        path = curve,
        color = color,
        style = Stroke(width = 2.4.dp.toPx(), cap = StrokeCap.Round),
    )
    drawCircle(color = color, radius = 3.5.dp.toPx(), center = p0)

    // 箭头切线取控制点指向终点方向
    val angle = atan2(p2.y - ctrl.y, p2.x - ctrl.x)
    if (!angle.isFinite()) return
    val headLen = 10.dp.toPx()
    val spread = Math.toRadians(28.0)
    val wing1 = Offset(
        p2.x - headLen * cos(angle - spread).toFloat(),
        p2.y - headLen * sin(angle - spread).toFloat(),
    )
    val wing2 = Offset(
        p2.x - headLen * cos(angle + spread).toFloat(),
        p2.y - headLen * sin(angle + spread).toFloat(),
    )
    if (!wing1.x.isFinite() || !wing1.y.isFinite() || !wing2.x.isFinite() || !wing2.y.isFinite()) return
    val head = Path().apply {
        moveTo(p2.x, p2.y)
        lineTo(wing1.x, wing1.y)
        lineTo(wing2.x, wing2.y)
        close()
    }
    drawPath(path = head, color = color)
}

private fun DrawScope.drawDirectionChevron(arrow: NormArrowUi, color: Color) {
    if (!arrow.isFiniteArrow() || !size.width.isFinite() || !size.height.isFinite()) return
    val p0 = Offset(arrow.x1.coerceIn(0f, 1f) * size.width, arrow.y1.coerceIn(0f, 1f) * size.height)
    val p1 = Offset(arrow.x2.coerceIn(0f, 1f) * size.width, arrow.y2.coerceIn(0f, 1f) * size.height)
    val dist = hypot(p1.x - p0.x, p1.y - p0.y)
    if (!dist.isFinite() || dist < 4f) return

    drawLine(
        color = color,
        start = p0,
        end = p1,
        strokeWidth = 2.6.dp.toPx(),
        cap = StrokeCap.Round,
    )
    val angle = atan2(p1.y - p0.y, p1.x - p0.x)
    if (!angle.isFinite()) return
    val arm = 9.dp.toPx()
    val spread = Math.toRadians(36.0)
    val left = Offset(
        p1.x - arm * cos(angle - spread).toFloat(),
        p1.y - arm * sin(angle - spread).toFloat(),
    )
    val right = Offset(
        p1.x - arm * cos(angle + spread).toFloat(),
        p1.y - arm * sin(angle + spread).toFloat(),
    )
    if (!left.x.isFinite() || !left.y.isFinite() || !right.x.isFinite() || !right.y.isFinite()) return
    val chevron = Path().apply {
        moveTo(left.x, left.y)
        lineTo(p1.x, p1.y)
        lineTo(right.x, right.y)
    }
    drawPath(
        path = chevron,
        color = color,
        style = Stroke(width = 2.8.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round),
    )
}

private fun DrawScope.drawRadialTargetRing(rect: NormRectUi, color: Color) {
    if (!rect.isFiniteRect() || !size.width.isFinite() || !size.height.isFinite()) return
    val cx = ((rect.x0 + rect.x1) * 0.5f).coerceIn(0f, 1f) * size.width
    val cy = ((rect.y0 + rect.y1) * 0.5f).coerceIn(0f, 1f) * size.height
    val rx = ((rect.x1 - rect.x0) * 0.5f * size.width).coerceAtLeast(10.dp.toPx())
    val ry = ((rect.y1 - rect.y0) * 0.5f * size.height).coerceAtLeast(10.dp.toPx())
    val r = min(rx, ry).coerceIn(12.dp.toPx(), 40.dp.toPx())
    if (!cx.isFinite() || !cy.isFinite() || !r.isFinite()) return

    drawCircle(
        color = color.copy(alpha = 0.16f),
        radius = r,
        center = Offset(cx, cy),
    )
    drawCircle(
        color = color,
        radius = r,
        center = Offset(cx, cy),
        style = Stroke(
            width = 2.dp.toPx(),
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 6f), 0f),
        ),
    )
    drawCircle(
        color = color.copy(alpha = 0.85f),
        radius = r * 0.45f,
        center = Offset(cx, cy),
        style = Stroke(width = 1.4.dp.toPx()),
    )
    val cross = 5.dp.toPx()
    drawLine(color, Offset(cx - cross, cy), Offset(cx + cross, cy), 1.4.dp.toPx(), StrokeCap.Round)
    drawLine(color, Offset(cx, cy - cross), Offset(cx, cy + cross), 1.4.dp.toPx(), StrokeCap.Round)
}

private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)

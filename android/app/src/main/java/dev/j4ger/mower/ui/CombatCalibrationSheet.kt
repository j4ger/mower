package dev.j4ger.mower.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.RectangleShape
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

// 战术画布固定深碳底色，确保浅/深色主题下青柠选位框与拖拽弧线均高对比可读
private val CanvasBg = Color(0xFF0E1110)
private val GridSoft = Color(0xFF8AA4B5)
private val DockAmber = Color(0xFFF5B841)
private val DragCyan = Color(0xFF5CE1E6)
private val DirSky = Color(0xFF7CC6FF)
private val RadialCoral = Color(0xFFFF9E64)

/**
 * 作战 AI 模型与离线校准抽屉（瑞士编辑志风格）：
 * 在真正接管触控之前离线确认 ONNX 模型状态、归一化坐标映射与覆盖层渲染链路。
 */
@Composable
fun CombatCalibrationSheetContent(
    state: RuntimeState,
    hint: String?,
    importingModel: Boolean,
    compact: Boolean = false,
    onImportModel: () -> Unit,
    onEnableDemo: () -> Unit,
    onSwitchToLocalV7: () -> Unit,
    onUpdateOption: ((RuntimeState) -> RuntimeState) -> Unit,
    onFlashOverlayPreview: (Int) -> Unit,
    onStartSafeDryRun: () -> Unit,
    onOpenA11y: () -> Unit,
    onClose: () -> Unit,
) {
    val swiss = SwissTokens.current
    val context = LocalContext.current
    val dm = context.resources.displayMetrics
    // 优先使用捕获到的横屏基准尺寸；未捕获时按设备物理宽高推算横屏参考系
    val refW = if (state.screenW > 0) state.screenW else maxOf(dm.widthPixels, dm.heightPixels)
    val refH = if (state.screenH > 0) state.screenH else minOf(dm.widthPixels, dm.heightPixels)

    var previewStepIdx by rememberSaveable { mutableIntStateOf(0) }
    // 保留上一帧预览避免切换时闪烁，后台 Default 线程计算新帧以消除首次 dlopen 主线程卡顿
    var previewHud by remember { mutableStateOf(CombatHudState(badgeText = "预演")) }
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
            .padding(horizontal = if (compact) 12.dp else 20.dp)
            .padding(bottom = if (compact) 16.dp else 28.dp),
        verticalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("模型与校准", style = MaterialTheme.typography.titleLarge)
            TextButton(onClick = onClose) {
                Text("完成", fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onBackground)
            }
        }

        if (!hint.isNullOrBlank()) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RectangleShape,
                color = MaterialTheme.colorScheme.tertiaryContainer,
                border = BorderStroke(swiss.ruleBold, swiss.rule),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        Icons.Rounded.Info,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onTertiaryContainer,
                        modifier = Modifier.size(16.dp),
                    )
                    Text(
                        hint,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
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
            // 无障碍服务未就绪时悬浮覆盖层不会挂载，提前禁用按钮并给出直达入口
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RectangleShape,
                color = MaterialTheme.colorScheme.errorContainer,
                border = BorderStroke(swiss.ruleBold, MaterialTheme.colorScheme.error),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "需开启无障碍",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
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
                        Text("去开启", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            OutlinedButton(
                onClick = { onFlashOverlayPreview(previewStepIdx) },
                enabled = state.accessibilityReady,
                shape = RectangleShape,
                border = BorderStroke(
                    swiss.ruleBold,
                    if (state.accessibilityReady) swiss.rule else swiss.ruleMuted,
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp),
                contentPadding = PaddingValues(horizontal = 12.dp),
            ) {
                Text(
                    "闪现 3s",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.ExtraBold,
                    maxLines = 1,
                    softWrap = false,
                )
            }
            Button(
                onClick = onStartSafeDryRun,
                enabled = state.accessibilityReady,
                shape = RectangleShape,
                border = BorderStroke(
                    swiss.ruleBold,
                    if (state.accessibilityReady) swiss.rule else swiss.ruleMuted,
                ),
                colors = ButtonDefaults.buttonColors(
                    containerColor = swiss.acid,
                    contentColor = swiss.onAcid,
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp)
                    .then(
                        if (state.accessibilityReady) Modifier.swissHardShadow(2.dp, swiss.shadow)
                        else Modifier,
                    ),
                contentPadding = PaddingValues(horizontal = 12.dp),
            ) {
                Icon(
                    Icons.Rounded.PlayArrow,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
                Spacer(Modifier.width(4.dp))
                Text(
                    "启动预演",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Black,
                    maxLines = 1,
                    softWrap = false,
                )
            }
        }
    }
}

/** 作战模型包状态卡：展示模型状态与导入/演示/切回入口。 */
@Composable
private fun ModelPackStatusCard(
    state: RuntimeState,
    importingModel: Boolean,
    hasLocalOnnx: Boolean,
    onImportModel: () -> Unit,
    onEnableDemo: () -> Unit,
    onSwitchToLocalV7: () -> Unit,
) {
    val swiss = SwissTokens.current
    val (statusTitle, badgeText, badgeBg, badgeFg) = when (state.combatModelStatus) {
        CombatModelStatus.V7_INT8_READY -> Quad("ONNX INT8", "就绪", swiss.acid, swiss.onAcid)
        CombatModelStatus.DEMO_MOCK -> Quad(
            "演示模式",
            "演示",
            MaterialTheme.colorScheme.surfaceContainerHigh,
            MaterialTheme.colorScheme.onSurface,
        )
        CombatModelStatus.NOT_IMPORTED -> Quad(
            "未导入",
            "待导入",
            MaterialTheme.colorScheme.surface,
            MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
    val modelSummary = state.combatModelInfo
        .takeIf { it.isNotBlank() && state.combatModelStatus != CombatModelStatus.NOT_IMPORTED }
    val showSwitchBackLocal = state.combatModelStatus == CombatModelStatus.DEMO_MOCK && hasLocalOnnx

    TonalGroupCard {
        Column(
            modifier = Modifier.padding(16.dp),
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
                    if (modelSummary != null) {
                        Text(
                            modelSummary,
                            style = swiss.monoNumStyle.copy(fontSize = 11.sp, fontWeight = FontWeight.Normal),
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                SwissTag(
                    text = badgeText,
                    containerColor = badgeBg,
                    contentColor = badgeFg,
                    borderColor = swiss.rule,
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Button(
                    onClick = onImportModel,
                    enabled = !importingModel,
                    shape = RectangleShape,
                    border = BorderStroke(swiss.ruleBold, swiss.rule),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = swiss.ink,
                        contentColor = MaterialTheme.colorScheme.background,
                    ),
                    modifier = Modifier.weight(1f),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                ) {
                    if (importingModel) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            strokeWidth = 2.dp,
                            color = MaterialTheme.colorScheme.background,
                        )
                        Spacer(Modifier.width(6.dp))
                    }
                    Text(
                        if (importingModel) "导入中…" else "导入 ONNX",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
                if (showSwitchBackLocal) {
                    OutlinedButton(
                        onClick = onSwitchToLocalV7,
                        enabled = !importingModel,
                        shape = RectangleShape,
                        border = BorderStroke(swiss.ruleBold, swiss.rule),
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    ) {
                        Text(
                            "切回 V7",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                } else {
                    val demoEnabled = !importingModel && state.combatModelStatus != CombatModelStatus.DEMO_MOCK
                    OutlinedButton(
                        onClick = onEnableDemo,
                        enabled = demoEnabled,
                        shape = RectangleShape,
                        border = BorderStroke(
                            swiss.ruleBold,
                            if (demoEnabled) swiss.rule else swiss.ruleMuted,
                        ),
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    ) {
                        Text(
                            "演示模式",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
            }
        }
    }
}

/** 3 节点就绪条：无障碍 → 模型 → 覆层，就绪态填充酸性青柠。 */
@Composable
private fun PipelineVerifyStrip(state: RuntimeState) {
    val swiss = SwissTokens.current
    val hasModelOrDemo = state.combatModelStatus != CombatModelStatus.NOT_IMPORTED
    val nodes = listOf(
        "无障碍" to state.accessibilityReady,
        "模型" to hasModelOrDemo,
        "覆层" to (state.combatGhostOverlay && state.accessibilityReady),
    )

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        nodes.forEachIndexed { idx, (label, ready) ->
            Surface(
                modifier = Modifier.weight(1f),
                shape = RectangleShape,
                color = if (ready) swiss.acid else MaterialTheme.colorScheme.surface,
                border = BorderStroke(swiss.ruleBold, if (ready) swiss.rule else swiss.ruleMuted),
            ) {
                Box(
                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 8.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        label,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.ExtraBold,
                        color = if (ready) swiss.onAcid else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }
            if (idx < nodes.lastIndex) {
                Text(
                    "→",
                    style = swiss.monoNumStyle.copy(fontSize = 12.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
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
    val swiss = SwissTokens.current
    TonalGroupCard {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    "预演画布",
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    "#${stepIdx + 1}",
                    style = swiss.monoNumStyle.copy(fontSize = 12.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            OutlinedButton(
                onClick = onNextStep,
                shape = RectangleShape,
                border = BorderStroke(swiss.ruleThin, swiss.rule),
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Icon(
                    Icons.Rounded.Refresh,
                    contentDescription = null,
                    modifier = Modifier.size(14.dp),
                )
                Spacer(Modifier.width(4.dp))
                Text("下一帧", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
        }

        GroupDivider(color = swiss.rule)

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp)
                .aspectRatio(16f / 9f)
                .background(CanvasBg)
                .border(swiss.ruleThin, swiss.rule),
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                drawTacticalGrid(showGrid = showGrid)
                preview.dockBox?.let { drawTacticalBox(it, DockAmber, withCorners = false) }
                preview.tileBox?.let { drawTacticalBox(it, swiss.acid, withCorners = true) }
                preview.dragArrow?.let { drawCurvedDragArrow(it, DragCyan) }
                preview.dirVector?.let { drawDirectionChevron(it, DirSky) }
                preview.radialTarget?.let { drawRadialTargetRing(it, RadialCoral) }
            }

            // 顶栏状态角标用 Compose 文本渲染，避免原生 Canvas 中文字体回落发虚
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Box(modifier = Modifier.weight(1f)) {
                    Surface(
                        shape = RectangleShape,
                        color = Color(0xDD10100F),
                        border = BorderStroke(1.dp, swiss.acid),
                    ) {
                        val safeConf = if (preview.confidence.isFinite()) preview.confidence else 0f
                        val confPct = (safeConf * 100f).toInt().coerceIn(0, 100)
                        Text(
                            "${preview.badgeText.ifBlank { "预演" }} · $confPct%",
                            style = swiss.monoNumStyle.copy(fontSize = 11.sp),
                            color = swiss.acid,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                    }
                }
                Surface(
                    shape = RectangleShape,
                    color = Color(0xCC181816),
                    border = BorderStroke(1.dp, Color(0xFF555550)),
                ) {
                    Text(
                        preview.backendTag.ifBlank { "DEMO" },
                        style = swiss.monoNumStyle.copy(fontSize = 10.sp),
                        color = Color(0xFFE5E4DC),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 3.dp),
                    )
                }
            }

            preview.failSafeReason?.takeIf { it.isNotBlank() }?.let { reason ->
                Surface(
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(8.dp),
                    shape = RectangleShape,
                    color = Color(0xE67B1D1D),
                    border = BorderStroke(1.dp, Color(0xFFFF5A52)),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Icon(
                            Icons.Rounded.Warning,
                            contentDescription = null,
                            tint = Color(0xFFFFDAD6),
                            modifier = Modifier.size(12.dp),
                        )
                        Text(
                            reason,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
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

/** 校准选项组：横屏基准比例与参考网格/手势日志开关。 */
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
    val resValue = if (refW > 0 && refH > 0) "${refW}×${refH} ($ratioLabel)" else "待校准"

    TonalGroupCard {
        GroupRow(title = "基准比例", value = resValue)
        GroupDivider()
        GroupSwitchRow(
            title = "参考网格",
            checked = state.combatShowGrid,
            onCheckedChange = { checked ->
                onUpdateOption { it.copy(combatShowGrid = checked) }
            },
        )
        GroupDivider()
        GroupSwitchRow(
            title = "手势日志",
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

    drawRect(
        color = color.copy(alpha = 0.14f),
        topLeft = Offset(left, top),
        size = Size(w, h),
    )
    drawRect(
        color = color.copy(alpha = 0.94f),
        topLeft = Offset(left, top),
        size = Size(w, h),
        style = Stroke(width = 1.6.dp.toPx()),
    )

    if (withCorners) {
        val tick = min(w, h) * 0.28f
        val stroke = 2.6.dp.toPx()
        // 四角直角标尺强化选位框聚焦感
        drawLine(color, Offset(left, top), Offset(left + tick, top), stroke, StrokeCap.Square)
        drawLine(color, Offset(left, top), Offset(left, top + tick), stroke, StrokeCap.Square)
        drawLine(color, Offset(right, top), Offset(right - tick, top), stroke, StrokeCap.Square)
        drawLine(color, Offset(right, top), Offset(right, top + tick), stroke, StrokeCap.Square)
        drawLine(color, Offset(left, bottom), Offset(left + tick, bottom), stroke, StrokeCap.Square)
        drawLine(color, Offset(left, bottom), Offset(left, bottom - tick), stroke, StrokeCap.Square)
        drawLine(color, Offset(right, bottom), Offset(right - tick, bottom), stroke, StrokeCap.Square)
        drawLine(color, Offset(right, bottom), Offset(right, bottom - tick), stroke, StrokeCap.Square)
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
        cap = StrokeCap.Square,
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
        style = Stroke(width = 2.8.dp.toPx(), cap = StrokeCap.Square, join = StrokeJoin.Miter),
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
    drawLine(color, Offset(cx - cross, cy), Offset(cx + cross, cy), 1.4.dp.toPx(), StrokeCap.Square)
    drawLine(color, Offset(cx, cy - cross), Offset(cx, cy + cross), 1.4.dp.toPx(), StrokeCap.Square)
}

private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)

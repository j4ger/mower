package dev.j4ger.mower.core

import android.content.Context
import android.util.Log
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatHudState
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.NormArrowUi
import dev.j4ger.mower.NormRectUi
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import uniffi.mower_core.CombatConfig
import uniffi.mower_core.CombatDecision
import uniffi.mower_core.CombatException
import uniffi.mower_core.CombatMode
import uniffi.mower_core.CombatSession
import uniffi.mower_core.GestureStep
import uniffi.mower_core.NormArrow
import uniffi.mower_core.NormRect
import uniffi.mower_core.defaultCombatConfig
import java.io.File

/**
 * 实时作战 AI 驱动桥（包装单一 UniFFI 门面 [CombatSession]）。
 *
 * 为什么在 Kotlin 侧额外保留锁保护与 Dry-Run 双重锁：
 * - 所有跨 FFI 会话访问（`start` / `syncMode` / `setForeground` / `resync` / `onFrame` / `close`）
 *   统一串行于 `lock` 内，杜绝销毁与推理并发导致的 native UAF；
 * - Rust `IntentToGesturePlanner` 已经在 `DryRunPreview` 出口结构性清零 `steps`，
 *   Kotlin 桥接层再复核一次 `RuntimeState.combatExecMode == CombatExecMode.TAKEOVER` 与会话缓存态，
 *   确保即便模式切换发生于帧间竞态窗口，预演模式下也绝不会有任何手势越过无障碍边界。
 */
class CombatDriver(
    private val context: Context,
    private val onGestureSteps: (List<GestureStep>, Boolean) -> Unit,
    private val onCancelPending: (String) -> Unit,
) {
    private val lock = Any()

    @Volatile
    private var closed = false

    @Volatile
    private var session: CombatSession? = null

    @Volatile
    private var currentConfig: CombatConfig? = null

    @Volatile
    private var currentExecMode: CombatExecMode = CombatExecMode.DRY_RUN

    @Volatile
    private var backendTag: String = "演示模式"

    @Volatile
    private var usingOrtBackend: Boolean = false

    /** 当前已加载或加载失败的 ORT 文件指纹（路径 + mtime + 字节数），防止对损坏模型死循环重试。 */
    private var activeOrtKey: String? = null
    private var lastFailedOrtKey: String? = null

    val available: Boolean
        get() = !closed && session != null

    /** 启动或重建作战会话：优先按模型探测结果挂载 v7 INT8 ORT，失败或演示模式自动切至 Rust DemoHeuristic。 */
    fun start(state: RuntimeState) {
        synchronized(lock) {
            if (closed) return
            closeSessionLocked()
            val probe = CombatModelStore.probe(context)
            val ortModelPath = if (state.combatModelStatus == CombatModelStatus.V7_INT8_READY) {
                probe.modelPath
            } else {
                null
            }
            val ortFileKey = ortModelPath?.let { modelFingerprint(it) }
            val canTryOrt = ortModelPath != null && ortFileKey != lastFailedOrtKey

            // 若未导入真实模型且用户未切至演示，兜底启用 DemoHeuristic 并强制锁回预演态
            val effectiveExec = if (ortModelPath == null && state.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                CombatExecMode.DRY_RUN
            } else {
                state.combatExecMode
            }
            currentExecMode = effectiveExec

            val baseCfg = defaultCombatConfig()
            val targetCfg = baseCfg.copy(
                mode = toRustMode(effectiveExec),
                multiTrialMemory = state.combatRetryMemory,
            )

            var created: CombatSession? = null
            var label = "演示模式"
            if (canTryOrt && ortModelPath != null) {
                // Android 15 extractNativeLibs=false：先通过 System.loadLibrary 挂入 linker 命名空间
                runCatching { System.loadLibrary("onnxruntime") }
                    .onFailure { Log.w(TAG, "System.loadLibrary(onnxruntime) failed: ${it.message}") }
                created = try {
                    label = "v7 INT8"
                    CombatSession.newOrt(
                        ortLibPath = "libonnxruntime.so",
                        modelPath = ortModelPath,
                        config = targetCfg,
                    )
                } catch (e: Throwable) {
                    // 记住该损坏文件指纹，避免 syncMode() 反复重装陷入失败循环
                    lastFailedOrtKey = ortFileKey
                    Log.e(TAG, "CombatSession.newOrt 失败，降级为 Demo 预演: ${e.message}")
                    RuntimeBus.log("v7 ORT 初始化失败（${e.message}），已安全降级为演示预演")
                    currentExecMode = CombatExecMode.DRY_RUN
                    RuntimeBus.update {
                        it.copy(
                            combatExecMode = CombatExecMode.DRY_RUN,
                            message = "作战模型加载失败，已降级为演示预演",
                        )
                    }
                    null
                }
            }

            if (created == null) {
                val demoCfg = targetCfg.copy(mode = toRustMode(currentExecMode))
                created = try {
                    label = "演示模式"
                    CombatSession.newDemo(demoCfg)
                } catch (e: Throwable) {
                    Log.e(TAG, "CombatSession.newDemo 初始化失败: ${e.message}")
                    RuntimeBus.log("作战引擎启动失败：${e.message}")
                    null
                }
                currentConfig = demoCfg
                usingOrtBackend = false
                activeOrtKey = null
            } else {
                currentConfig = targetCfg
                usingOrtBackend = true
                activeOrtKey = ortFileKey
                lastFailedOrtKey = null
            }

            session = created
            backendTag = label

            if (created != null) {
                val isDry = currentExecMode != CombatExecMode.TAKEOVER
                RuntimeBus.updateCombatHud {
                    CombatHudState(
                        active = true,
                        dryRun = isDry,
                        backendTag = label,
                        badgeText = "观察就绪",
                        trialIdx = 1,
                        timestampMs = System.currentTimeMillis(),
                    )
                }
                RuntimeBus.log("作战引擎就绪：$label（${if (isDry) "只读预演" else "主动接管"}）")
                Log.i(TAG, "CombatDriver started: backend=$label exec=$currentExecMode")
            }
        }
    }

    /** 热同步执行档位（预演/接管）、多试次记忆开关；若运行中导入了新 ONNX 模型则热切换至 ORT 后端。 */
    fun syncMode(state: RuntimeState) {
        var cancelReason: String? = null
        synchronized(lock) {
            if (closed) return
            val probe = CombatModelStore.probe(context)
            val ortPath = if (state.combatModelStatus == CombatModelStatus.V7_INT8_READY) probe.modelPath else null
            val ortKey = ortPath?.let { modelFingerprint(it) }
            val wantOrt = ortPath != null && ortKey != lastFailedOrtKey
            val needRestartBackend = session == null ||
                (wantOrt && (!usingOrtBackend || ortKey != activeOrtKey)) ||
                (!wantOrt && usingOrtBackend && state.combatModelStatus != CombatModelStatus.V7_INT8_READY)

            if (needRestartBackend) {
                start(state)
                return
            }

            val s = session ?: return
            val prevMode = currentExecMode
            val nextExec = if (state.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                CombatExecMode.DRY_RUN
            } else {
                state.combatExecMode
            }
            currentExecMode = nextExec
            val rustMode = toRustMode(nextExec)
            val updatedCfg = (currentConfig ?: defaultCombatConfig()).copy(
                mode = rustMode,
                multiTrialMemory = state.combatRetryMemory,
            )
            runCatching {
                s.updateConfig(updatedCfg)
                currentConfig = updatedCfg
            }.onFailure {
                // 若热更配置被拒绝，退回纯模式切换确保安全生效
                s.setMode(rustMode)
                Log.w(TAG, "CombatDriver.updateConfig fallback to setMode: ${it.message}")
            }

            if (nextExec == CombatExecMode.DRY_RUN && prevMode == CombatExecMode.TAKEOVER) {
                cancelReason = "switch_to_dry_run"
            }
            RuntimeBus.updateCombatHud {
                it.copy(
                    active = true,
                    dryRun = nextExec != CombatExecMode.TAKEOVER,
                    backendTag = backendTag,
                    timestampMs = System.currentTimeMillis(),
                )
            }
            Log.i(TAG, "CombatDriver synced: exec=$nextExec retryMem=${state.combatRetryMemory}")
        }
        cancelReason?.let { onCancelPending(it) }
    }

    /** 通知目标游戏前后台状态；切后台瞬间同步清空幽灵覆层避免残留。 */
    fun setForeground(inForeground: Boolean) {
        synchronized(lock) {
            if (closed) return
            session?.setForeground(inForeground)
        }
        if (!inForeground) {
            RuntimeBus.clearCombatHud()
        }
    }

    /**
     * 恢复重同步（锁屏、切后台、暂停恢复或无障碍重连后必须调用）。
     *
     * @param nowMs 当前单调/墙钟时间戳（供日志追溯；Rust 侧内部清零 FPS 与冷却基线）。
     * @param resetMemory 是否强制清空多试次递归记忆 `h_mem`。
     */
    fun resync(nowMs: Long, resetMemory: Boolean = false) {
        synchronized(lock) {
            if (closed) return
            session?.resync(resetMemory)
        }
        RuntimeBus.log("作战引擎已重同步（t=${nowMs}ms, resetMem=$resetMemory）")
    }

    /** 处理单帧紧排 RGBA 图像，投影幽灵覆层并在双重接管锁通过时派发手势序列。 */
    fun onFrame(
        rgba: ByteArray,
        width: Int,
        height: Int,
        nowMs: Long,
        externalDanger: Boolean,
    ) {
        var decision: CombatDecision? = null
        var fatalReason: String? = null
        var snapshotBackend = "演示模式"
        var snapshotSessionExec = CombatExecMode.DRY_RUN

        synchronized(lock) {
            if (closed) return
            val s = session ?: return
            snapshotBackend = backendTag
            snapshotSessionExec = currentExecMode
            try {
                decision = s.onFrame(
                    rgba = rgba,
                    width = width.toUInt(),
                    height = height.toUInt(),
                    strideBytes = 0u,
                    timestampMs = nowMs.toULong(),
                    externalDanger = externalDanger,
                )
            } catch (e: CombatException) {
                Log.e(TAG, "CombatSession.onFrame failed: ${e.message}")
                fatalReason = e.message ?: "作战推理异常"
            } catch (e: Throwable) {
                Log.e(TAG, "CombatSession.onFrame unexpected error: ${e.message}")
                fatalReason = "作战推理未预期异常"
            }
        }

        if (fatalReason != null) {
            onCancelPending(fatalReason)
            return
        }

        val d = decision ?: return

        // P0 安全硬信号：1 帧零延迟熔断，先触发取消与锁停，绝不派发任何手势或残留幽灵框
        if (externalDanger || d.cancelPending || d.telemetry.failSafeReason != null) {
            val reason = d.telemetry.failSafeReason
                ?: if (externalDanger) "检测到高危/付费页面，1 帧熔断" else "作战安全门控触发熔断"
            onCancelPending(reason)
            return
        }

        val stateSnapshot = RuntimeBus.state.value
        val hud = projectDecisionToHud(d, snapshotBackend, stateSnapshot.combatExecMode)
        RuntimeBus.updateCombatHud { hud }

        // 双重预演硬锁：只有 Rust 输出非空步骤且当前状态严格为 TAKEOVER 时才派发真实手势
        val allowTakeover = stateSnapshot.combatExecMode == CombatExecMode.TAKEOVER &&
            snapshotSessionExec == CombatExecMode.TAKEOVER
        if (d.steps.isNotEmpty()) {
            if (allowTakeover) {
                onGestureSteps(d.steps, false)
            } else if (stateSnapshot.combatLogDryRunGestures) {
                // 纵深防御兜底：即使未来后端漏放步骤，此处仍强制以 dryRun=true 拦截
                onGestureSteps(d.steps, true)
            }
        }
    }

    fun close() {
        synchronized(lock) {
            closed = true
            closeSessionLocked()
        }
        RuntimeBus.clearCombatHud()
    }

    private fun closeSessionLocked() {
        runCatching { session?.close() }
        session = null
        currentConfig = null
        usingOrtBackend = false
        activeOrtKey = null
    }

    private fun modelFingerprint(path: String): String {
        val f = File(path)
        return "$path@${f.lastModified()}:${f.length()}"
    }

    companion object {
        private const val TAG = "Mower"

        private fun toRustMode(exec: CombatExecMode): CombatMode = when (exec) {
            CombatExecMode.DRY_RUN -> CombatMode.DRY_RUN_PREVIEW
            CombatExecMode.TAKEOVER -> CombatMode.ACTIVE_CONTROL
        }

        private fun projectDecisionToHud(
            decision: CombatDecision,
            fallbackBackendTag: String,
            execMode: CombatExecMode,
            calibrationPreview: Boolean = false,
        ): CombatHudState {
            val ghost = decision.ghost
            val tel = decision.telemetry
            val displayBackend = when {
                tel.backendName.contains("ort", ignoreCase = true) -> "v7 INT8"
                tel.backendName.contains("demo", ignoreCase = true) -> "演示模式"
                tel.backendName.isNotBlank() -> tel.backendName
                else -> fallbackBackendTag
            }
            val isDry = ghost?.dryRun ?: (execMode != CombatExecMode.TAKEOVER)
            return CombatHudState(
                active = true,
                dryRun = isDry,
                backendTag = displayBackend,
                fps = tel.fps,
                latencyMs = tel.latencyMs,
                trialIdx = tel.trialIdx.toInt() + 1,
                badgeText = ghost?.badgeText?.takeIf { it.isNotBlank() } ?: tel.lastIntentLabel.ifBlank { "待机" },
                confidence = ghost?.confidence ?: tel.confidence,
                tileBox = ghost?.tileBox?.toUi(),
                dockBox = ghost?.dockBox?.toUi(),
                dragArrow = ghost?.dragArrow?.toUi(),
                dirVector = ghost?.dirVector?.toUi(),
                radialTarget = ghost?.radialTarget?.toUi(),
                failSafeReason = tel.failSafeReason,
                calibrationPreviewActive = calibrationPreview,
                timestampMs = System.currentTimeMillis(),
            )
        }

        private fun NormRect.toUi() = NormRectUi(x0 = x0, y0 = y0, x1 = x1, y1 = y1)
        private fun NormArrow.toUi() = NormArrowUi(x1 = x1, y1 = y1, x2 = x2, y2 = y2)

        /**
         * 为校准抽屉生成单步幽灵预览（走真实 Rust `CombatSession.newDemo` 计算 Unity 跨宽高比几何）。
         *
         * 为什么生成合成非暗屏 RGBA 帧再过 Rust：
         * - 保证校准预览展示的棋盘格、部署卡槽、拖拽弧线与轮盘完全来自 Rust 单一真相源几何公式；
         * - 若运行在 Compose Design Preview 等未加载 `.so` 的环境，安全回落到静态 16:9 示例投影。
         */
        fun previewDemoStep(width: Int, height: Int, stepIdx: Int = 0): CombatHudState {
            val safeW = if (width > 0 && height > 0) width else 1920
            val safeH = if (width > 0 && height > 0) height else 1080
            // 保持目标宽高比缩放到 160px 宽的轻量合成帧，单次调用耗时 <2ms
            val simW = 160
            val simH = ((simW.toFloat() * safeH / safeW).toInt()).coerceIn(64, 240)
            val synthetic = buildSyntheticBattleFrame(simW, simH, stepIdx)

            return runCatching {
                val cfg = defaultCombatConfig().copy(mode = CombatMode.DRY_RUN_PREVIEW)
                val demo = CombatSession.newDemo(cfg)
                try {
                    val stepsToRun = (stepIdx.coerceAtLeast(0) % 4) + 1
                    var lastDecision: CombatDecision? = null
                    for (i in 0 until stepsToRun) {
                        lastDecision = demo.onFrame(
                            rgba = synthetic,
                            width = simW.toUInt(),
                            height = simH.toUInt(),
                            strideBytes = 0u,
                            timestampMs = (1_000L + i * 250L).toULong(),
                            externalDanger = false,
                        )
                    }
                    val d = lastDecision ?: throw IllegalStateException("empty demo decision")
                    projectDecisionToHud(
                        decision = d,
                        fallbackBackendTag = "演示校准",
                        execMode = CombatExecMode.DRY_RUN,
                        calibrationPreview = true,
                    )
                } finally {
                    runCatching { demo.close() }
                }
            }.getOrElse {
                // Compose Preview 等无 native 库环境的静态回落
                CombatHudState(
                    active = true,
                    dryRun = true,
                    backendTag = "预览回落",
                    fps = 4.0f,
                    latencyMs = 1.2f,
                    trialIdx = 1,
                    badgeText = "部署 #1 (3,5) →",
                    confidence = 0.88f,
                    tileBox = NormRectUi(0.45f, 0.42f, 0.52f, 0.52f),
                    dockBox = NormRectUi(0.76f, 0.82f, 0.85f, 0.98f),
                    dragArrow = NormArrowUi(0.805f, 0.90f, 0.485f, 0.47f),
                    dirVector = NormArrowUi(0.485f, 0.47f, 0.585f, 0.47f),
                    radialTarget = null,
                    failSafeReason = null,
                    calibrationPreviewActive = true,
                    timestampMs = System.currentTimeMillis(),
                )
            }
        }

        /** 构造带亮色卡槽与战场高光块的合成 RGBA 帧，避免命中 DemoHeuristic 的暗屏保护阈值。 */
        private fun buildSyntheticBattleFrame(w: Int, h: Int, seed: Int): ByteArray {
            val out = ByteArray(w * h * 4)
            val hotX = ((0.35f + 0.08f * (seed % 4)) * w).toInt().coerceIn(8, w - 9)
            val hotY = ((0.42f + 0.06f * ((seed / 2) % 3)) * h).toInt().coerceIn(8, h - 9)
            var idx = 0
            for (y in 0 until h) {
                val isDockBand = y > (h * 0.78f).toInt()
                for (x in 0 until w) {
                    val nearHot = kotlin.math.abs(x - hotX) <= 10 && kotlin.math.abs(y - hotY) <= 8
                    val r: Int
                    val g: Int
                    val b: Int
                    when {
                        nearHot -> {
                            r = 240; g = 180; b = 80
                        }
                        isDockBand && x > (w * 0.55f).toInt() -> {
                            r = 210; g = 225; b = 245
                        }
                        else -> {
                            r = 64 + (x * 40 / w)
                            g = 72 + (y * 40 / h)
                            b = 88
                        }
                    }
                    out[idx++] = r.toByte()
                    out[idx++] = g.toByte()
                    out[idx++] = b.toByte()
                    out[idx++] = 0xFF.toByte()
                }
            }
            return out
        }
    }
}

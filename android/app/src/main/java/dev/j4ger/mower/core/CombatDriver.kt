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
import uniffi.mower_core.CombatIntent
import uniffi.mower_core.CombatMode
import uniffi.mower_core.CombatSession
import uniffi.mower_core.GestureStep
import uniffi.mower_core.NormArrow
import uniffi.mower_core.NormRect
import uniffi.mower_core.defaultCombatConfig
import java.io.File
import java.util.Locale
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock

/**
 * 实时作战 AI 驱动桥（包装单一 UniFFI 门面 [CombatSession]）。
 *
 * 为什么采用 `ReentrantReadWriteLock` 而非粗粒度互斥锁：
 * - `onFrame` / `setForeground` / `resync` / 非重建 `syncMode` 共持 `readLock`，
 *   使 `setForeground(false)` 在切后台或锁屏瞬间无需等待在途 ORT 推理结束即可直接抢占 Rust 内部原子前后台锁；
 * - 仅在创建、替换或销毁 `CombatSession` 时获取 `writeLock`，彻底杜绝销毁与推理并发导致的 native UAF；
 * - 拆分 [onFatalFailSafe] 与 [onCancelGesturesOnly]：普通 `TAKEOVER -> DRY_RUN` 退场只取消在途手势，
 *   绝不误触发停机锁存；真正的外部高危/推理失败才触发 1 帧零延迟 `COMBAT_FAIL_SAFE` 熔断。
 */
class CombatDriver(
    private val context: Context,
    private val onGestureSteps: (List<GestureStep>, Boolean) -> Unit,
    private val onFatalFailSafe: (String) -> Unit,
    private val onCancelGesturesOnly: (String) -> Unit,
) {
    private val rwLock = ReentrantReadWriteLock()
    private val configLock = Any()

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

    @Volatile
    private var wasInBattle: Boolean = false

    @Volatile
    private var wasBattlePaused: Boolean = false

    @Volatile
    private var hasEnteredBattleOnce: Boolean = false

    @Volatile
    private var needTrialResync: Boolean = false

    @Volatile
    private var trialExitResultRecorded: Boolean = false

    @Volatile
    private var stageChangedSinceLastBattle: Boolean = false

    @Volatile
    private var lastBattleStageCode: String = ""

    @Volatile
    private var loadedStageCode: String = ""

    @Volatile
    private var lastBattleHudPresent: Boolean = false

    @Volatile
    private var lastDetectedSpeedX: Int = 1

    @Volatile
    private var lastSquadSummary: String = ""

    @Volatile
    private var lastSquadPresetsJson: String? = null

    @Volatile
    private var lastSquadDisplayNames: List<String> = emptyList()

    @Volatile
    private var activeMaxSquadSlots: Int = 8

    @Volatile
    private var awaitingRadialProbe: Boolean = false

    fun isLastBattleHudPresent(): Boolean = lastBattleHudPresent

    fun isInActiveBattle(): Boolean = wasInBattle

    fun isAwaitingRadialProbe(): Boolean = awaitingRadialProbe

    fun currentLoadedStageCode(): String = loadedStageCode

    /** 当前活跃后端支持的策略槽位数：V12/V13 为 12 槽，V11/V7/Demo 为 8 槽。 */
    fun maxSquadSlots(): Int = activeMaxSquadSlots

    /** 输出一行结构化作战诊断快照（供 Debug 广播 `cmd=combat_diag` 即时查询）。 */
    fun diagnosticsSnapshot(): String {
        val diag = rwLock.readLock().withLock {
            if (closed) "closed" else runCatching { session?.diagnosticsSummary() }.getOrNull().orEmpty()
        }.ifBlank { "-" }
        val stage = loadedStageCode.ifBlank { "-" }
        val squad = lastSquadSummary.ifBlank { "-" }
        return "stage=$stage hud=$lastBattleHudPresent spd=${lastDetectedSpeedX}x backend=$backendTag squad=$squad | $diag"
    }

    /** 注入编队页实时 OCR 扫描出的干员静态先验 JSON（跨关卡切换保留，t=0 自动二分图匹配底栏）。 */
    fun setSquadPresets(presetsJson: String, displayNames: List<String>): Int {
        lastSquadPresetsJson = presetsJson
        lastSquadDisplayNames = displayNames
        val count = rwLock.readLock().withLock {
            if (closed) return 0
            val s = session ?: return 0
            runCatching { s.setSquadPresets(presetsJson).toInt() }
                .onFailure { Log.w(TAG, "CombatDriver.setSquadPresets failed: ${it.message}") }
                .getOrDefault(0)
        }
        if (count > 0) {
            lastSquadSummary = displayNames.joinToString("·")
            Log.i(TAG, "CombatDriver squad presets applied ($count ops): $lastSquadSummary")
            RuntimeBus.log("已识别真实编队($count 人): $lastSquadSummary")
        }
        return count
    }

    /** 回填带抓帧时间戳的实时战斗 DP OCR 读数（Rust 侧自动丢弃早于部署扣费的过期读数）。 */
    fun setOcrDpAt(dp: Float, capturedAtMs: Long) {
        rwLock.readLock().withLock {
            if (closed) return
            session?.setOcrDpAt(dp, capturedAtMs.coerceAtLeast(0L).toULong())
        }
    }

    /** 回填同帧打包 OCR 读到的实时战斗 HUD（DP、击杀/总数、目标生命点）。 */
    fun setOcrHudAt(
        dp: Float?,
        kills: Int?,
        totalEnemies: Int?,
        life: Int?,
        capturedAtMs: Long,
    ) {
        rwLock.readLock().withLock {
            if (closed) return
            session?.setOcrHudAt(
                dp = dp,
                kills = kills?.coerceAtLeast(0)?.toUInt(),
                totalEnemies = totalEnemies?.coerceAtLeast(0)?.toUInt(),
                life = life?.coerceAtLeast(0)?.toUInt(),
                capturedAtMs = capturedAtMs.coerceAtLeast(0L).toULong(),
            )
        }
    }

    /** 手势被执行器拒绝或取消时立即解除 Rust 侧子弹时间与相机回正尾保护，防感知/时钟空等 700ms。 */
    fun onGestureCancelled() {
        awaitingRadialProbe = false
        rwLock.readLock().withLock {
            if (closed) return
            session?.onGestureCancelled()
        }
    }

    /** 战斗暂停保态冻结：仅重置帧间时钟锚点与差分前置帧，完整保留已部署站位、耗时与空地基线。 */
    fun onBattlePause() {
        awaitingRadialProbe = false
        rwLock.readLock().withLock {
            if (closed) return
            session?.onBattlePause()
        }
    }

    /** 注入开局 `t=0` 底栏 12 张物理卡槽实测 DP 数字（`-1` 表示未识别），触发 Rust 侧高精度二分图绑定。 */
    fun setDockCostsAt(physCosts: List<Int>, capturedAtMs: Long) {
        rwLock.readLock().withLock {
            if (closed) return
            session?.setDockCostsAt(physCosts, capturedAtMs.coerceAtLeast(0L).toULong())
        }
    }

    /** 当前已加载或明确损坏（`ModelLoadFailed`）的 ORT / CombatVision 文件指纹，防止损坏文件死循环重试。 */
    private var activeOrtKey: String? = null
    private var lastFailedOrtKey: String? = null
    private var activeVisionKey: String? = null
    private var lastFailedVisionKey: String? = null

    val available: Boolean
        get() = !closed && session != null

    val currentStageCode: String
        get() = loadedStageCode

    /** 启动或重建作战会话：优先挂载 v7 INT8 ORT，失败或演示模式自动切至 Rust DemoHeuristic。 */
    fun start(state: RuntimeState) {
        var cancelReason: String? = null
        rwLock.writeLock().withLock {
            if (closed) return
            val prevExec = currentExecMode
            closeSessionWriteLocked()
            wasInBattle = false
            wasBattlePaused = false
            hasEnteredBattleOnce = false
            needTrialResync = false
            trialExitResultRecorded = false
            stageChangedSinceLastBattle = false
            lastBattleStageCode = ""
            awaitingRadialProbe = false

            val probe = CombatModelStore.probe(context)
            val ortModelPath = if (state.combatModelStatus == CombatModelStatus.V7_INT8_READY) {
                probe.modelPath
            } else {
                null
            }
            val ortFileKey = ortModelPath?.let { modelFingerprint(it) }
            val canTryOrt = ortModelPath != null && ortFileKey != lastFailedOrtKey
            val visionModelPath = probe.visionModelPath
            val visionFileKey = visionModelPath?.let { modelFingerprint(it) }
            val canTryVision = visionModelPath != null && visionFileKey != lastFailedVisionKey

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
            var loadedVisionKey: String? = null
            if (canTryOrt && ortModelPath != null) {
                val ortLibPath = OrtRuntimeLoader.resolveLibPath(context)
                val targetVisionPath = if (canTryVision) visionModelPath else null
                created = try {
                    val s = CombatSession.newOrtWithVision(
                        ortLibPath = ortLibPath,
                        modelPath = ortModelPath,
                        visionModelPath = targetVisionPath,
                        config = targetCfg,
                    )
                    val bname = s.telemetry().backendName
                    activeMaxSquadSlots = if (
                        bname.contains("ort-v12", ignoreCase = true) ||
                        bname.contains("ort-v13", ignoreCase = true)
                    ) 12 else 8
                    if (targetVisionPath != null && bname.contains("+cv2", ignoreCase = true)) {
                        loadedVisionKey = visionFileKey
                        lastFailedVisionKey = null
                    } else if (targetVisionPath != null) {
                        // Rust 侧优雅回落启发式：记入视觉模型黑名单，但绝不降级 V12 策略模型
                        lastFailedVisionKey = visionFileKey
                        Log.w(TAG, "CombatVision V2 加载失败已安全回落启发式（策略模型继续运行）")
                        RuntimeBus.log("战场视觉模型格式异常，已安全回落启发式感知")
                    }
                    label = formatBackendLabel(bname, "ORT INT8")
                    s
                } catch (e: CombatException.ModelLoadFailed) {
                    // 仅对明确模型加载损坏记入黑名单，InitFailed 等环境瞬态异常允许后续重试
                    lastFailedOrtKey = ortFileKey
                    Log.e(TAG, "CombatSession.newOrt 模型文件加载失败，降级为 Demo 预演: ${e.message}")
                    RuntimeBus.log("作战模型损坏或格式不兼容（${e.v1}），已降级为演示预演")
                    currentExecMode = CombatExecMode.DRY_RUN
                    if (prevExec == CombatExecMode.TAKEOVER) cancelReason = "ort_fallback_to_demo"
                    RuntimeBus.update {
                        it.copy(
                            combatExecMode = CombatExecMode.DRY_RUN,
                            message = "作战模型加载失败，已降级为演示预演",
                        )
                    }
                    null
                } catch (e: Throwable) {
                    Log.e(TAG, "CombatSession.newOrt 初始化失败，降级为 Demo 预演: ${e.message}")
                    RuntimeBus.log("作战 ORT 初始化失败（${e.message}），已安全降级为演示预演")
                    currentExecMode = CombatExecMode.DRY_RUN
                    if (prevExec == CombatExecMode.TAKEOVER) cancelReason = "ort_fallback_to_demo"
                    RuntimeBus.update {
                        it.copy(
                            combatExecMode = CombatExecMode.DRY_RUN,
                            message = "作战模型初始化失败，已降级为演示预演",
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
                activeVisionKey = null
                activeMaxSquadSlots = 8
            } else {
                currentConfig = targetCfg
                usingOrtBackend = true
                activeOrtKey = ortFileKey
                activeVisionKey = loadedVisionKey
                lastFailedOrtKey = null
            }

            session = created
            backendTag = label

            if (created != null) {
                // 会话刚建立即加载当前关卡预设，确保第 1 帧就激活 BattleStateEstimator 与精确 3D 投影
                val activeStage = state.targetStage.ifBlank { RuntimeBus.state.value.targetStage }.ifBlank { "1-7" }
                applyStagePresetLocked(created, context, activeStage)
                // 热重建后端后自动回填最近一次编队 OCR 扫描结果，避免热替换模型丢弃编队先验
                val cachedPresets = lastSquadPresetsJson
                if (!cachedPresets.isNullOrBlank()) {
                    val applied = runCatching { created.setSquadPresets(cachedPresets).toInt() }.getOrDefault(0)
                    if (applied > 0) {
                        lastSquadSummary = lastSquadDisplayNames.joinToString("·")
                        Log.i(TAG, "CombatDriver re-applied cached squad presets ($applied ops) after session restart")
                    } else {
                        lastSquadSummary = ""
                    }
                } else {
                    lastSquadSummary = ""
                }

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
        cancelReason?.let { onCancelGesturesOnly(it) }
    }

    /** 热同步执行档位（预演/接管）、多试次记忆开关；若导入了新 ONNX 模型则热重建后端并取消在途手势。 */
    fun syncMode(state: RuntimeState) {
        val probe = CombatModelStore.probe(context)
        val ortPath = if (state.combatModelStatus == CombatModelStatus.V7_INT8_READY) probe.modelPath else null
        val ortKey = ortPath?.let { modelFingerprint(it) }
        val wantOrt = ortPath != null && ortKey != lastFailedOrtKey
        val visionPath = probe.visionModelPath
        val visionKey = visionPath?.let { modelFingerprint(it) }
        val wantVisionKey = if (visionPath != null && visionKey != lastFailedVisionKey) visionKey else null

        var needRestartBackend = false
        var cancelReason: String? = null

        rwLock.readLock().withLock {
            if (closed) return
            val s = session
            needRestartBackend = s == null ||
                (wantOrt && (!usingOrtBackend || ortKey != activeOrtKey || wantVisionKey != activeVisionKey)) ||
                (!wantOrt && usingOrtBackend && state.combatModelStatus != CombatModelStatus.V7_INT8_READY)

            if (!needRestartBackend && s != null) {
                synchronized(configLock) {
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
            }
        }

        if (needRestartBackend) {
            onCancelGesturesOnly("backend_restart")
            start(state)
            return
        }
        cancelReason?.let { onCancelGesturesOnly(it) }
    }

    /** 通知目标游戏前后台状态（仅取 readLock，可即时抢占在途 ORT 推理而不阻塞等待）。 */
    fun setForeground(inForeground: Boolean) {
        if (!inForeground) {
            awaitingRadialProbe = false
        }
        rwLock.readLock().withLock {
            if (closed) return
            session?.setForeground(inForeground)
        }
        if (!inForeground) {
            RuntimeBus.clearCombatHud()
        }
    }

    /** 加载并热切换 MIT 关卡地形预设 JSON，激活/更新 Rust 侧视觉状态估计器与精确 3D 投影。 */
    fun setStage(context: Context, stageCode: String): String? {
        val normalized = normalizeStageCode(stageCode)
        val json = CombatModelStore.loadStagePresetJson(context, normalized)
        if (json == null) {
            // 未知关卡必须清空已加载代号，防止 TAKEOVER 复用旧图相机矩阵错位操作
            loadedStageCode = ""
            hasEnteredBattleOnce = false
            needTrialResync = false
            trialExitResultRecorded = false
            stageChangedSinceLastBattle = true
            RuntimeBus.log("未找到关卡 $normalized 预设，已锁定为只读观察防错图")
            return null
        }
        return rwLock.readLock().withLock {
            if (closed) return null
            val s = session ?: return null
            synchronized(configLock) {
                applyStageJsonLocked(s, normalized, json)
            }
        }
    }

    /** 开启新一轮试次：重置视觉状态估计器时序基线与事件银行（是否保留 `h_mem` 遵循多试次记忆配置）。 */
    fun resetTrial() {
        rwLock.readLock().withLock {
            if (closed) return
            session?.resetTrial()
        }
    }

    /**
     * 恢复重同步（锁屏、切后台、暂停恢复或无障碍重连后必须调用）。
     *
     * @param nowMs 当前单调/墙钟时间戳（供日志追溯；Rust 侧内部清零 FPS 与冷却基线）。
     * @param resetMemory 是否强制清空多试次递归记忆 `h_mem`。
     */
    fun resync(nowMs: Long, resetMemory: Boolean = false) {
        awaitingRadialProbe = false
        rwLock.readLock().withLock {
            if (closed) return
            if (resetMemory) {
                wasInBattle = false
                wasBattlePaused = false
                hasEnteredBattleOnce = false
                needTrialResync = false
                trialExitResultRecorded = false
                stageChangedSinceLastBattle = false
            }
            session?.resync(resetMemory)
        }
        RuntimeBus.log("作战引擎已重同步（t=${nowMs}ms, resetMem=$resetMemory）")
    }

    /**
     * 处理单帧紧排 RGBA 图像：
     * - 外部高危信号直接 1 帧致命熔断；
     * - `DRY_RUN` 与 `TAKEOVER` 均严格门控于 `inBattle == true`（`battle_running`）：
     *   非战斗界面（编队/关卡详情/结算）不步进 GRU、不画幽灵覆层、绝不盲点；
     *   首次入战边沿 `resync(resetMemory = true)` 清零干净开局，后续重入 `resync(false)` 保留多试次记忆。
     */
    fun onFrame(
        rgba: ByteArray,
        width: Int,
        height: Int,
        nowMs: Long,
        externalDanger: Boolean,
        inBattle: Boolean = true,
        detectedScreen: String? = null,
        gestureBusy: Boolean = false,
        allowGestures: Boolean = inBattle,
        battlePaused: Boolean = false,
        definitiveExit: Boolean = false,
        exitScreen: String? = null,
    ) {
        if (externalDanger) {
            lastBattleHudPresent = false
            wasBattlePaused = false
            wasInBattle = false
            hasEnteredBattleOnce = false
            needTrialResync = false
            trialExitResultRecorded = false
            awaitingRadialProbe = false
            onFatalFailSafe("检测到高危/付费页面，1 帧熔断")
            return
        }

        val stateSnapshot = RuntimeBus.state.value
        val isDryRunUi = stateSnapshot.combatExecMode != CombatExecMode.TAKEOVER

        // 战斗暂停保态冻结：不推进游戏时钟、不跑推理、不发手势、不调用 resync，完整保留站位与基线
        if (battlePaused) {
            awaitingRadialProbe = false
            if (!wasBattlePaused) {
                wasBattlePaused = true
                onCancelGesturesOnly("battle_paused")
                onBattlePause()
                Log.i(TAG, "CombatDriver battle paused (state preserved, clock & inference frozen)")
            }
            RuntimeBus.updateCombatHud { cur ->
                CombatHudState(
                    active = true,
                    dryRun = isDryRunUi,
                    backendTag = backendTag,
                    fps = cur.fps,
                    latencyMs = 0f,
                    trialIdx = cur.trialIdx.coerceAtLeast(1),
                    badgeText = "战斗暂停中（状态已冻结）",
                    confidence = 0f,
                    timestampMs = System.currentTimeMillis(),
                )
            }
            return
        }

        // 无论 DRY_RUN 还是 TAKEOVER，非 battle_running 界面均不步进 GRU、不画菜单幽灵框
        if (!inBattle) {
            lastBattleHudPresent = false
            wasBattlePaused = false
            awaitingRadialProbe = false
            val leftBattleEdge = wasInBattle
            wasInBattle = false
            val effectiveExitScreen = exitScreen ?: detectedScreen
            val battleWon = effectiveExitScreen == "battle_result_win"
            val battleFailed = effectiveExitScreen == "battle_result_fail" ||
                effectiveExitScreen == "battle_failed"
            val stageChanged = stageChangedSinceLastBattle ||
                (lastBattleStageCode.isNotEmpty() && loadedStageCode.isNotEmpty() && loadedStageCode != lastBattleStageCode)

            if (leftBattleEdge && definitiveExit) {
                val confirmed3s = rwLock.readLock().withLock {
                    if (closed) true else runCatching {
                        session?.finishTrial(battleWon = battleWon, battleFailed = battleFailed)
                    }.getOrNull() == true
                }
                if (battleWon || battleFailed) {
                    trialExitResultRecorded = true
                }
                if (!stateSnapshot.combatRetryMemory || confirmed3s || stageChanged) {
                    hasEnteredBattleOnce = false
                    needTrialResync = false
                } else {
                    // 保留 Try-1 -> Try-2 空间失败快照与 glob[13..15]，下次入战走 resync(false) 晋升 prev_*
                    hasEnteredBattleOnce = true
                    needTrialResync = true
                }
                Log.i(
                    TAG,
                    "CombatDriver trial exit: screen=${effectiveExitScreen ?: "none"} won=$battleWon fail=$battleFailed 3s=$confirmed3s keepRetry=$needTrialResync stageChanged=$stageChanged",
                )
            } else if (!leftBattleEdge && hasEnteredBattleOnce) {
                // 处理「黑屏过渡后才出现结算页」的实机时序：仅首次看到结算页时补做一次 finishTrial 判定
                if (!trialExitResultRecorded && (battleWon || battleFailed)) {
                    val confirmed3s = rwLock.readLock().withLock {
                        if (closed) true else runCatching {
                            session?.finishTrial(battleWon = battleWon, battleFailed = battleFailed)
                        }.getOrNull() == true
                    }
                    trialExitResultRecorded = true
                    if (!stateSnapshot.combatRetryMemory || confirmed3s || stageChanged) {
                        hasEnteredBattleOnce = false
                        needTrialResync = false
                    } else {
                        needTrialResync = true
                    }
                    Log.i(
                        TAG,
                        "CombatDriver deferred result screen=${effectiveExitScreen ?: "none"} won=$battleWon fail=$battleFailed 3s=$confirmed3s keepRetry=$needTrialResync",
                    )
                } else if (!stateSnapshot.combatRetryMemory || stageChanged) {
                    hasEnteredBattleOnce = false
                    needTrialResync = false
                }
            }
            if (leftBattleEdge) {
                onCancelGesturesOnly("left_battle")
                val diag = rwLock.readLock().withLock {
                    runCatching { session?.diagnosticsSummary() }.getOrNull()
                }
                if (!diag.isNullOrBlank()) {
                    Log.i(TAG, "CombatDriver battle-end diag: $diag")
                }
            }
            val screenTag = detectedScreen ?: "非战斗"
            val squadTag = if (lastSquadSummary.isNotEmpty()) " · 已扫编队" else ""
            RuntimeBus.updateCombatHud { cur ->
                CombatHudState(
                    active = true,
                    dryRun = isDryRunUi,
                    backendTag = backendTag,
                    fps = cur.fps,
                    latencyMs = 0f,
                    trialIdx = cur.trialIdx.coerceAtLeast(1),
                    badgeText = "等待入战 ($screenTag)$squadTag",
                    confidence = 0f,
                    timestampMs = System.currentTimeMillis(),
                )
            }
            return
        }

        wasBattlePaused = false

        var decision: CombatDecision? = null
        var fatalReason: String? = null
        var snapshotBackend = "演示模式"
        var snapshotSessionExec = CombatExecMode.DRY_RUN
        var enteredWithoutSquad = false

        rwLock.readLock().withLock {
            if (closed) return
            val s = session ?: return
            // 进入 battle_running 边沿：
            // - needTrialResync == true（Try-N 败/非三星重开）：显式调用 beginNextTrial() 晋升 cur_* -> prev_* 并递增 trial_idx；
            // - 首次入战/换关/三星通关/关闭多试次记忆：调用 resync(true) 全量清零；
            // - 其余保留态重入（如面板/短中断）：调用试次内 resync(false) 保留 prev_* 与 trial_idx。
            if (inBattle && !wasInBattle) {
                wasInBattle = true
                trialExitResultRecorded = false
                if (hasEnteredBattleOnce && needTrialResync) {
                    needTrialResync = false
                    s.beginNextTrial()
                } else if (hasEnteredBattleOnce && stateSnapshot.combatRetryMemory) {
                    s.resync(false)
                } else {
                    hasEnteredBattleOnce = true
                    needTrialResync = false
                    s.resync(true)
                }
                lastBattleStageCode = loadedStageCode
                stageChangedSinceLastBattle = false
                enteredWithoutSquad = lastSquadSummary.isEmpty()
            }
            s.setGestureBusy(gestureBusy, nowMs.coerceAtLeast(0L).toULong())
            snapshotBackend = backendTag
            snapshotSessionExec = currentExecMode
            try {
                decision = s.onFrame(
                    rgba = rgba,
                    width = width.toUInt(),
                    height = height.toUInt(),
                    strideBytes = 0u,
                    timestampMs = nowMs.toULong(),
                    externalDanger = false,
                )
                decision?.telemetry?.let { tel ->
                    lastBattleHudPresent = tel.battleHudPresent
                    lastDetectedSpeedX = tel.detectedSpeedX.toInt().coerceIn(1, 2)
                    awaitingRadialProbe = tel.awaitingRadialProbe
                }
                val stepNo = decision?.telemetry?.stepCount ?: 0uL
                if (stepNo > 0uL && stepNo % 16uL == 0uL) {
                    val diag = runCatching { s.diagnosticsSummary() }.getOrNull()
                    if (!diag.isNullOrBlank()) {
                        Log.i(TAG, "CombatDriver diag[step=$stepNo]: $diag")
                    }
                }
            } catch (e: CombatException) {
                Log.e(TAG, "CombatSession.onFrame failed: ${e.message}")
                fatalReason = e.message ?: "作战推理异常"
            } catch (e: Throwable) {
                Log.e(TAG, "CombatSession.onFrame unexpected error: ${e.message}")
                fatalReason = "作战推理未预期异常"
            }
        }

        if (fatalReason != null) {
            awaitingRadialProbe = false
            onFatalFailSafe(fatalReason)
            return
        }

        val d = decision ?: return

        // 严格区分致命熔断（外部高危 / FailSafe 意图 / 故障原因）与模式退场一次性取消信号
        val isFatal = d.intent is CombatIntent.FailSafe || d.telemetry.failSafeReason != null
        if (isFatal) {
            awaitingRadialProbe = false
            val reason = (d.intent as? CombatIntent.FailSafe)?.reason
                ?: d.telemetry.failSafeReason
                ?: "作战安全门控触发熔断"
            onFatalFailSafe(reason)
            return
        }

        if (enteredWithoutSquad) {
            RuntimeBus.log("未扫描编队页，本局使用默认 8 槽先验")
        }

        val latestState = RuntimeBus.state.value
        val hud = projectDecisionToHud(
            decision = d,
            fallbackBackendTag = snapshotBackend,
            execMode = latestState.combatExecMode,
            noScannedSquad = lastSquadSummary.isEmpty(),
        )
        RuntimeBus.updateCombatHud { hud }

        if (d.cancelPending) {
            awaitingRadialProbe = false
            // 非致命一次性取消锁存（例如刚从 TAKEOVER 切回 DRY_RUN）：仅取消在途手势，不触发停机锁存
            onCancelGesturesOnly("mode_transition")
            return
        }

        // 双重预演硬锁 + 战斗界面 0 帧门控 + 关卡预设校验：使用 ORT 后端时必须匹配当前关卡预设才允许 TAKEOVER
        val requestedStage = normalizeStageCode(latestState.targetStage)
        val stageMatched = !usingOrtBackend ||
            (loadedStageCode.isNotEmpty() && loadedStageCode == requestedStage)
        val allowTakeover = inBattle &&
            allowGestures &&
            !gestureBusy &&
            stageMatched &&
            latestState.combatExecMode == CombatExecMode.TAKEOVER &&
            snapshotSessionExec == CombatExecMode.TAKEOVER
        if (d.steps.isNotEmpty()) {
            if (allowTakeover) {
                onGestureSteps(d.steps, false)
            } else {
                if (snapshotSessionExec == CombatExecMode.TAKEOVER || d.telemetry.awaitingRadialProbe) {
                    // TAKEOVER 下手势被 Kotlin 接管门控丢弃时立即通知 Rust 无损回滚未落地的 pending_deploy / pending_radial 与运动保护
                    onGestureCancelled()
                }
                if (latestState.combatLogDryRunGestures) {
                    onGestureSteps(d.steps, true)
                }
            }
        }
    }

    fun close() {
        rwLock.writeLock().withLock {
            closed = true
            closeSessionWriteLocked()
        }
        RuntimeBus.clearCombatHud()
    }

    private fun closeSessionWriteLocked() {
        runCatching { session?.close() }
        session = null
        currentConfig = null
        usingOrtBackend = false
        activeOrtKey = null
        activeVisionKey = null
        loadedStageCode = ""
        hasEnteredBattleOnce = false
        needTrialResync = false
        trialExitResultRecorded = false
        stageChangedSinceLastBattle = false
        lastBattleStageCode = ""
        awaitingRadialProbe = false
    }

    private fun applyStagePresetLocked(targetSession: CombatSession, ctx: Context, stageCode: String): String? {
        val normalized = normalizeStageCode(stageCode)
        val json = CombatModelStore.loadStagePresetJson(ctx, normalized)
        if (json == null) {
            loadedStageCode = ""
            RuntimeBus.log("未找到关卡 $normalized 预设，ORT 主动接管已自动锁定")
            return null
        }
        return applyStageJsonLocked(targetSession, normalized, json)
    }

    private fun applyStageJsonLocked(
        targetSession: CombatSession,
        normalizedStage: String,
        presetJson: String,
    ): String? = runCatching {
        val summary = targetSession.loadStagePreset(presetJson)
        val stageChanged = loadedStageCode.isNotEmpty() && loadedStageCode != normalizedStage
        loadedStageCode = normalizedStage
        // loadStagePreset 已重置 Rust 侧估计器与 trial_idx，同步复位 Kotlin 首入与重同步标志
        hasEnteredBattleOnce = false
        needTrialResync = false
        trialExitResultRecorded = false
        if (stageChanged) {
            stageChangedSinceLastBattle = true
        }
        Log.i(TAG, "作战关卡预设已加载: $summary")
        RuntimeBus.log("作战关卡预设已加载: $summary")
        summary
    }.onFailure { e ->
        Log.e(TAG, "加载作战关卡预设失败($normalizedStage): ${e.message}")
        RuntimeBus.log("作战关卡预设加载失败($normalizedStage)：${e.message}")
    }.getOrNull()

    private fun normalizeStageCode(stageCode: String): String =
        stageCode.trim().uppercase(Locale.US).ifBlank { "1-7" }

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

        private fun formatBackendLabel(backendName: String, fallback: String): String {
            val hasCv2 = backendName.contains("+cv2", ignoreCase = true)
            val base = when {
                backendName.contains("ort-v13", ignoreCase = true) ->
                    if (backendName.contains("vobs", ignoreCase = true)) "V13 INT8·LCB" else "V13 INT8"
                backendName.contains("ort-v12", ignoreCase = true) ->
                    if (backendName.contains("vobs", ignoreCase = true)) "V12 INT8·LCB" else "V12 INT8"
                backendName.contains("ort-v11", ignoreCase = true) ->
                    if (backendName.contains("vobs", ignoreCase = true)) "V11 INT8·LCB" else "V11 INT8"
                backendName.contains("ort-v7", ignoreCase = true) -> "V7 INT8"
                backendName.contains("ort", ignoreCase = true) -> "ORT INT8"
                backendName.contains("demo", ignoreCase = true) -> "演示模式"
                backendName.isNotBlank() -> backendName
                else -> fallback
            }
            return if (hasCv2 && !base.contains("CV2")) "$base + CV2" else base
        }

        private fun projectDecisionToHud(
            decision: CombatDecision,
            fallbackBackendTag: String,
            execMode: CombatExecMode,
            calibrationPreview: Boolean = false,
            noScannedSquad: Boolean = false,
        ): CombatHudState {
            val ghost = decision.ghost
            val tel = decision.telemetry
            val displayBackend = formatBackendLabel(tel.backendName, fallbackBackendTag)
            val isDry = ghost?.dryRun ?: (execMode != CombatExecMode.TAKEOVER)
            val baseBadge = ghost?.badgeText?.takeIf { it.isNotBlank() } ?: tel.lastIntentLabel.ifBlank { "待机" }
            val badgeText = if (noScannedSquad) "$baseBadge · 未扫编队·默认8槽" else baseBadge
            return CombatHudState(
                active = true,
                dryRun = isDry,
                backendTag = displayBackend,
                fps = tel.fps,
                latencyMs = tel.latencyMs,
                trialIdx = tel.trialIdx.toInt() + 1,
                badgeText = badgeText,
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

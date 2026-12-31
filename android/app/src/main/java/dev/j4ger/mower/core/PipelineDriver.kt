package dev.j4ger.mower.core

import android.util.Log
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import org.json.JSONArray
import org.json.JSONObject
import uniffi.mower_core.Action
import uniffi.mower_core.EngineException
import uniffi.mower_core.EngineTick
import uniffi.mower_core.MowerEngine
import uniffi.mower_core.NamedOcrRoi
import uniffi.mower_core.OcrBatchResult

/**
 * 除草机 v2 全日常流水线驱动（包装单一 UniFFI 门面 [MowerEngine]，ADR-0006）。
 *
 * 为什么取代旧版 FarmDriver 作为主线默认驱动：
 * - 单一进程级模型装载（UiEncoder v1.1 + 独立后台线程 PP-OCRv4），热更新计划免重初始化；
 * - 消费 Rust 侧单一真相源 [EngineTick]（`cancelPending`、`statusGlyph`、`notifyChanged`、
 *   `reports` 与非阻塞 `attentions`），Kotlin 层零业务逻辑与状态映射重复。
 */
class PipelineDriver(
    ortLibPath: String,
    uiModelDir: String,
    ocrModelDir: String?,
    planJson: String,
    private val dispatch: (Action) -> Unit,
    private val onProgress: (EngineTick) -> Unit,
) {
    @Volatile
    private var engine: MowerEngine? = try {
        MowerEngine(
            ortLibPath = ortLibPath,
            uiModelDir = uiModelDir,
            ocrModelDir = ocrModelDir,
            planJson = planJson,
            nowMs = System.currentTimeMillis().toULong(),
        )
    } catch (e: EngineException) {
        Log.e(TAG, "MowerEngine 初始化失败: ${e.message}")
        null
    }

    private var lastTick: EngineTick? = null

    @Volatile
    private var paused = false

    @Volatile
    private var terminal = false

    init {
        Log.i(TAG, "PipelineDriver init: ${engine?.summary() ?: "不可用"}")
    }

    val available: Boolean get() = engine != null

    fun summary(): String = engine?.summary() ?: "none"

    fun isTerminal(): Boolean = terminal

    fun pause() {
        paused = true
    }

    fun resume() {
        if (!terminal) paused = false
    }

    fun setForeground(inForeground: Boolean) {
        engine?.setForeground(inForeground)
    }

    fun resync() {
        engine?.resync(System.currentTimeMillis().toULong())
        RuntimeBus.log("v2 引擎已重同步（screen_epoch 递增 + 计时平移）")
    }

    /** 导出 Rust 环形决策事件日志（JSONL，无像素），供 FAIL_SAFE 落盘与离线复现。 */
    fun exportEventLogJsonl(): String = engine?.exportEventLogJsonl().orEmpty()

    /** 热更新日常计划（不重新加载 ONNX 模型，重置终态标记）。 */
    fun updatePlan(planJson: String): Boolean {
        val eng = engine ?: return false
        return try {
            eng.updatePlan(planJson, System.currentTimeMillis().toULong())
            lastTick = null
            terminal = false
            paused = false
            RuntimeBus.log("日常计划已热更新（免重加载 ONNX）")
            true
        } catch (e: EngineException) {
            Log.e(TAG, "updatePlan 失败: ${e.message}")
            false
        }
    }

    fun close() {
        paused = true
        runCatching { engine?.close() }
        engine = null
    }

    fun onFrame(frame: ByteArray, width: Int, height: Int): String? {
        if (paused) return null
        val eng = engine ?: return null
        val tick = eng.onFrame(frame, width.toUInt(), height.toUInt(), System.currentTimeMillis().toULong())
        handle(tick)
        return tick.screen?.takeIf { it.isNotEmpty() }
    }

    /**
     * 仅复用 `MowerUIEncoder` 高危红线探查（供作战 AI 模式借用 1 帧零延迟付费/账户页熔断，不触发日常任务）。
     * 调用方需配合 [buildDangerWatchPlanJson] 构造的影子引擎使用。
     */
    fun probeDangerShadow(frame: ByteArray, width: Int, height: Int): Pair<Boolean, String?> {
        val eng = engine ?: return false to null
        val tick = eng.onFrame(frame, width.toUInt(), height.toUInt(), System.currentTimeMillis().toULong())
        val screen = tick.screen?.takeIf { it.isNotEmpty() }
        val isDanger = tick.cancelPending || screen?.startsWith("danger_") == true
        return isDanger to screen
    }

    /** 当前感知屏代数（用于作战 AI 异步 OCR 防过期）。 */
    fun currentScreenEpoch(): Long = engine?.currentScreenEpoch()?.toLong() ?: 0L

    /** 提交单个后台批处理 OCR 作业（影子模式下同样可用，零阻塞 4 FPS 主循环）。 */
    fun submitOcrBatch(
        rgba: ByteArray,
        width: Int,
        height: Int,
        key: String,
        rois: List<NamedOcrRoi>,
        capturedAtMs: Long,
    ): Boolean {
        val eng = engine ?: return false
        return runCatching {
            eng.submitOcrBatch(
                rgba = rgba,
                width = width.toUInt(),
                height = height.toUInt(),
                key = key,
                rois = rois,
                capturedAtMs = capturedAtMs.coerceAtLeast(0L).toULong(),
            )
        }.getOrDefault(false)
    }

    /** 非阻塞拉取当前 screen_epoch 内已完成的全部批处理 OCR 结果。 */
    fun pollOcrBatches(): List<OcrBatchResult> {
        val eng = engine ?: return emptyList()
        return runCatching { eng.pollOcrBatches() }.getOrDefault(emptyList())
    }

    private fun handle(tick: EngineTick) {
        val prev = lastTick
        lastTick = tick
        // 剥离每帧都会微变的 `[sim=... ms]` 性能尾巴，避免同一等待阶段把事件流水刷满
        val coreNote = tick.note.substringBefore(" [sim=")
        val prevCoreNote = prev?.note?.substringBefore(" [sim=")
        val actionChanged = prev?.action != tick.action
        if (prevCoreNote != coreNote || prev?.taskIndex != tick.taskIndex || prev?.done != tick.done || actionChanged) {
            Log.i(
                TAG,
                "[v2] task=${tick.taskId}(${tick.taskIndex + 1u}/${tick.taskTotal}) " +
                    "sanity=${tick.sanity} ${tick.note} → ${describe(tick.action)}",
            )
            RuntimeBus.log("[${tick.taskLabel.ifEmpty { tick.taskId }}] $coreNote")
        }
        // P0 安全防线：任何高危/熔断瞬间立即取消无障碍延迟队列中全部在途手势
        if (tick.cancelPending || tick.action == Action.PauseCapture || tick.stop != null) {
            MowerAccessibilityService.instance?.cancelPendingGestures()
        }
        if (tick.done || tick.stop != null) {
            terminal = true
            paused = true
        }
        onProgress(tick)
        when (tick.action) {
            is Action.Tap, is Action.Swipe, Action.Back -> dispatch(tick.action)
            is Action.Wait -> Unit
            Action.DoNothing -> Unit
            Action.PauseCapture -> {
                Log.w(TAG, "[v2] FAIL_SAFE: ${tick.note}")
                RuntimeBus.log("FAIL_SAFE：${tick.note}")
                terminal = true
                paused = true
            }
            else -> Unit
        }
    }

    private fun describe(a: Action): String = when (a) {
        is Action.Tap -> "Tap(%.3f,%.3f)".format(a.x, a.y)
        is Action.Swipe -> "Swipe(%.3f,%.3f→%.3f,%.3f)".format(a.x0, a.y0, a.x1, a.y1)
        is Action.Wait -> "Wait(${a.ms}ms)"
        Action.Back -> "Back"
        Action.DoNothing -> "DoNothing"
        Action.PauseCapture -> "PauseCapture"
        else -> a.toString()
    }

    companion object {
        private const val TAG = "Mower"

        /** Rust 核心版本号（由 UniFFI 顶层函数导出，供面板顶栏展示）。 */
        val coreVersion: String by lazy { uniffi.mower_core.coreVersion() }

        /** 构造仅做高危页红线检测的零任务影子计划（供作战 AI 模式安全门控复用）。 */
        fun buildDangerWatchPlanJson(): String = JSONObject()
            .put("tasks", JSONArray())
            .put("shadow_mode", true)
            .toString()

        /** 根据当前 [RuntimeState] 组装供 Rust `DailyPlan` 反序列化的 JSON。 */
        fun buildPlanJson(s: RuntimeState): String {
            val tasks = JSONArray()
            if (s.enableCheckinMissions) {
                tasks.put(
                    JSONObject()
                        .put("type", "checkin_mail_missions")
                        .put("enabled", true)
                        .put("claim_mail", true)
                        .put("claim_missions", false),
                )
            }
            if (s.enableRecruit) {
                tasks.put(
                    JSONObject()
                        .put("type", "recruit")
                        .put("enabled", true)
                        .put("max_slots", 4)
                        .put("allow_refresh", s.allowRecruitRefresh),
                )
            }
            if (s.enableBase) {
                tasks.put(
                    JSONObject()
                        .put("type", "base")
                        .put("enabled", true)
                        .put("collect_notifications", true)
                        .put("shift_tired_operators", true)
                        .put("visit_clues", true)
                        .put("use_drones", false),
                )
            }
            if (s.enableCreditMall) {
                tasks.put(
                    JSONObject()
                        .put("type", "credit_mall")
                        .put("enabled", true)
                        .put("visit_friends", true),
                )
            }
            if (s.enableFarmSanity) {
                val farmObj = JSONObject()
                    .put("type", "farm_sanity")
                    .put("enabled", true)
                    .put("max_rounds", s.maxRounds.coerceAtLeast(1))
                    .put("cost_per_round", 6)
                    .put("initial_sanity", s.sanityInput.coerceIn(0, 999))
                    .put("allow_refill", s.allowRefill)
                val stage = s.targetStage.trim()
                if (stage.isNotEmpty()) {
                    farmObj.put("target_stage", stage)
                }
                tasks.put(farmObj)
            }
            if (s.enableCheckinMissions) {
                // 刷完理智后统一领每日/周常任务（理智不足收工也会继续执行本步，ADR-0006）
                tasks.put(
                    JSONObject()
                        .put("type", "checkin_mail_missions")
                        .put("enabled", true)
                        .put("claim_mail", false)
                        .put("claim_missions", true),
                )
            }
            return JSONObject()
                .put("tasks", tasks)
                .put("shadow_mode", s.uiShadowMode)
                .toString()
        }
    }
}

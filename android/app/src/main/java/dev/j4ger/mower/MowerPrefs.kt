package dev.j4ger.mower

import android.content.Context
import dev.j4ger.mower.core.CombatModelStore
import org.json.JSONArray
import org.json.JSONObject

/**
 * 本地轻量化持久化：保存用户的日常任务配置、外观偏好与最近 20 条运行记录。
 *
 * 为什么直接用 SharedPreferences 而非引入 DataStore/Room：
 * 配置项不足 15 个，冷启动同步读取 <1ms、零额外依赖，避免引入协程初始化竞态。
 */
object MowerPrefs {
    private const val FILE = "mower_prefs"
    private const val MAX_HISTORY = 20

    private const val K_CHECKIN = "enable_checkin"
    private const val K_RECRUIT = "enable_recruit"
    private const val K_RECRUIT_REFRESH = "allow_recruit_refresh"
    private const val K_BASE = "enable_base"
    private const val K_MALL = "enable_credit_mall"
    private const val K_FARM = "enable_farm"
    private const val K_STAGE = "target_stage"
    private const val K_ROUNDS = "max_rounds"
    private const val K_REFILL = "allow_refill"
    private const val K_THEME = "theme_mode"
    private const val K_UI_ACCENT = "ui_accent"
    private const val K_DYNAMIC = "dynamic_color"
    private const val K_HISTORY = "run_history_json"
    private const val K_WORK_MODE = "work_mode"
    private const val K_COMBAT_EXEC = "combat_exec_mode"
    private const val K_COMBAT_RETRY_MEM = "combat_retry_memory"
    private const val K_COMBAT_GHOST = "combat_ghost_overlay"
    private const val K_COMBAT_GRID = "combat_show_grid"
    private const val K_COMBAT_LOG_DRY = "combat_log_dry_run_gestures"
    private const val K_COMBAT_TOUCH_INT = "combat_interrupt_on_touch"
    private const val K_DAILY_ACTION_OVERLAY = "daily_action_overlay"

    @Volatile
    private var loaded = false

    /** 冷启动时从磁盘恢复配置与历史记录到 [RuntimeBus]（仅首次生效，避免覆盖运行中状态）。 */
    fun ensureLoaded(context: Context) {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            val p = context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            val history = parseHistory(p.getString(K_HISTORY, null))
            val probe = CombatModelStore.probe(context)
            val savedWorkMode = runCatching {
                WorkMode.valueOf(p.getString(K_WORK_MODE, WorkMode.DAILY.name) ?: WorkMode.DAILY.name)
            }.getOrDefault(WorkMode.DAILY)
            val rawExecMode = runCatching {
                CombatExecMode.valueOf(p.getString(K_COMBAT_EXEC, CombatExecMode.DRY_RUN.name) ?: CombatExecMode.DRY_RUN.name)
            }.getOrDefault(CombatExecMode.DRY_RUN)
            // 安全冷启动防线：若本地无已导入的作战模型，强制从 TAKEOVER 自动降级为 DRY_RUN，避免无模型误接管
            val safeExecMode = if (probe.status == CombatModelStatus.NOT_IMPORTED && rawExecMode == CombatExecMode.TAKEOVER) {
                CombatExecMode.DRY_RUN
            } else {
                rawExecMode
            }
            RuntimeBus.update { cur ->
                cur.copy(
                    enableCheckinMissions = p.getBoolean(K_CHECKIN, cur.enableCheckinMissions),
                    enableRecruit = p.getBoolean(K_RECRUIT, cur.enableRecruit),
                    allowRecruitRefresh = p.getBoolean(K_RECRUIT_REFRESH, cur.allowRecruitRefresh),
                    enableBase = p.getBoolean(K_BASE, cur.enableBase),
                    enableCreditMall = p.getBoolean(K_MALL, cur.enableCreditMall),
                    enableFarmSanity = p.getBoolean(K_FARM, cur.enableFarmSanity),
                    targetStage = p.getString(K_STAGE, cur.targetStage) ?: cur.targetStage,
                    maxRounds = p.getInt(K_ROUNDS, cur.maxRounds).coerceIn(1, 99),
                    allowRefill = p.getBoolean(K_REFILL, cur.allowRefill),
                    themeMode = p.getString(K_THEME, cur.themeMode) ?: "system",
                    uiAccent = p.getString(K_UI_ACCENT, cur.uiAccent) ?: "lime",
                    dynamicColor = p.getBoolean(K_DYNAMIC, cur.dynamicColor),
                    runHistory = history,
                    workMode = savedWorkMode,
                    combatModelStatus = probe.status,
                    combatModelInfo = probe.summary,
                    combatExecMode = safeExecMode,
                    combatRetryMemory = p.getBoolean(K_COMBAT_RETRY_MEM, cur.combatRetryMemory),
                    combatGhostOverlay = p.getBoolean(K_COMBAT_GHOST, cur.combatGhostOverlay),
                    combatShowGrid = p.getBoolean(K_COMBAT_GRID, cur.combatShowGrid),
                    combatLogDryRunGestures = p.getBoolean(K_COMBAT_LOG_DRY, cur.combatLogDryRunGestures),
                    combatInterruptOnTouch = p.getBoolean(K_COMBAT_TOUCH_INT, cur.combatInterruptOnTouch),
                    dailyActionOverlay = p.getBoolean(K_DAILY_ACTION_OVERLAY, cur.dailyActionOverlay),
                )
            }
            loaded = true
        }
    }

    /** 将当前 [RuntimeState] 中的用户配置写盘。 */
    fun saveConfig(context: Context, s: RuntimeState = RuntimeBus.state.value) {
        context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            .edit()
            .putBoolean(K_CHECKIN, s.enableCheckinMissions)
            .putBoolean(K_RECRUIT, s.enableRecruit)
            .putBoolean(K_RECRUIT_REFRESH, s.allowRecruitRefresh)
            .putBoolean(K_BASE, s.enableBase)
            .putBoolean(K_MALL, s.enableCreditMall)
            .putBoolean(K_FARM, s.enableFarmSanity)
            .putString(K_STAGE, s.targetStage)
            .putInt(K_ROUNDS, s.maxRounds)
            .putBoolean(K_REFILL, s.allowRefill)
            .putString(K_THEME, s.themeMode)
            .putString(K_UI_ACCENT, s.uiAccent)
            .putBoolean(K_DYNAMIC, s.dynamicColor)
            .putString(K_WORK_MODE, s.workMode.name)
            .putString(K_COMBAT_EXEC, s.combatExecMode.name)
            .putBoolean(K_COMBAT_RETRY_MEM, s.combatRetryMemory)
            .putBoolean(K_COMBAT_GHOST, s.combatGhostOverlay)
            .putBoolean(K_COMBAT_GRID, s.combatShowGrid)
            .putBoolean(K_COMBAT_LOG_DRY, s.combatLogDryRunGestures)
            .putBoolean(K_COMBAT_TOUCH_INT, s.combatInterruptOnTouch)
            .putBoolean(K_DAILY_ACTION_OVERLAY, s.dailyActionOverlay)
            .apply()
    }

    /** 追加一条收工/停机记录并持久化，同时更新内存中的 [RuntimeState.runHistory]。 */
    fun appendHistory(context: Context, record: RunRecordUi) {
        val next = (listOf(record) + RuntimeBus.state.value.runHistory).take(MAX_HISTORY)
        RuntimeBus.update { it.copy(runHistory = next) }
        val arr = JSONArray()
        next.forEach { r ->
            arr.put(
                JSONObject()
                    .put("at", r.finishedAtMs)
                    .put("title", r.title)
                    .put("detail", r.detail)
                    .put("ok", r.ok)
                    .put("attentions", r.attentionCount),
            )
        }
        context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            .edit()
            .putString(K_HISTORY, arr.toString())
            .apply()
    }

    fun clearHistory(context: Context) {
        RuntimeBus.update { it.copy(runHistory = emptyList()) }
        context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE)
            .edit()
            .remove(K_HISTORY)
            .apply()
    }

    private fun parseHistory(raw: String?): List<RunRecordUi> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            buildList {
                for (i in 0 until arr.length()) {
                    val o = arr.optJSONObject(i) ?: continue
                    add(
                        RunRecordUi(
                            finishedAtMs = o.optLong("at", 0L),
                            title = o.optString("title", ""),
                            detail = o.optString("detail", ""),
                            ok = o.optBoolean("ok", true),
                            attentionCount = o.optInt("attentions", 0),
                        ),
                    )
                }
            }
        }.getOrDefault(emptyList())
    }
}

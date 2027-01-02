package dev.j4ger.mower.core

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.util.Locale
import java.util.zip.GZIPInputStream

/**
 * 端侧离线全量干员与关卡精简字典（`ops_catalog.json.gz` + `stages_catalog.json.gz`）。
 *
 * 为什么采用「外部热覆盖优先 -> APK 内置 assets 回退」+ JVM 原生 GZIPInputStream：
 * - 新干员或新活动关上线时只需热更 `<100 KB` 的 `.json.gz` 到 `combat/gamedata/`，无需重训 ONNX 或重装 APK；
 * - Rust `core/Cargo.toml` 无需引入额外解压依赖，由 Kotlin 侧懒加载一次（<15ms）并按需投影单关/单编队 JSON 给 Rust。
 */
object CombatGameDataCatalog {
    private const val TAG = "Mower"
    private const val ASSET_DIR = "combat/gamedata"
    private const val OPS_FILE = "ops_catalog.json"
    private const val STAGES_FILE = "stages_catalog.json"

    data class OpPhase(
        val cost: Int,
        val maxHp: Int,
        val atk: Int,
        val def: Int,
        val res: Int,
        val blockCnt: Int,
        val bat: Double,
        val respawn: Int,
        val rangeId: String,
    )

    data class OpSkill(
        val sid: String,
        val spCost: Double,
        val initSp: Double,
        val dur: Double,
        val isManual: Boolean,
        val isAuto: Boolean,
        val canStop: Boolean,
        val isForever: Boolean,
        val isAmmo: Boolean,
        val spType: Int, // 0=time, 1=attack, 2=hurt, 3=none
        val dpsMult: Double,
        val uptime: Double,
        val isArts: Boolean,
        val isAoe: Boolean,
        val canHitAir: Boolean,
        val dropsBlock: Boolean,
        val addsDefOrBlock: Boolean,
        val isDpGen: Boolean,
        val hasHeal: Boolean,
        val selfSustain: Boolean,
        val strictlyUnhealable: Boolean,
        val baseTaunt: Double,
        val hasShield: Boolean,
        val rangeExpand: Boolean,
        val rangeAll: Boolean,
        val skillRangeId: String?,
        val skillRangeOffsets: List<Pair<Int, Int>>?,
        val v12Bits: Int = 0,
        val targetCount: Int = 1,
    )

    data class OpEntry(
        val id: String,
        val name: String,
        val cleanName: String,
        val rarity: Int,
        val prof: String,
        val subProf: String,
        val pos: String,
        val defaultSkill: Int,
        val phases: List<OpPhase>,
        val skills: List<OpSkill>,
    )

    data class StageEntry(
        val code: String,
        val stageId: String,
        val name: String,
        val rows: Int,
        val cols: Int,
        val view: DoubleArray,
        val viewSide: DoubleArray,
        val hasCamera: Boolean,
        val initDp: Double,
        val dpRate: Double,
        val deployLimit: Int,
        val lifePoints: Int,
        val packedGrid: String,
        val preview: DoubleArray?,
        val avgDef: Double?,
        val avgRes: Double?,
        val routeIntel: List<IntArray>? = null,
    )

    data class ScannedSquadCard(
        val cardIndex: Int,
        val op: OpEntry,
        val eliteTier: Int,
        val portraitDhash: Long?,
        val portraitRgb: Triple<Int, Int, Int>? = null,
        val classRgb: Triple<Int, Int, Int>? = null,
        val ocrScore: Float,
    )

    data class SquadSelectionResult(
        val presetsJson: String,
        val selectedNames: List<String>,
        val totalScanned: Int,
    )

    private class LoadedOps(
        val ranges: Map<String, List<Pair<Int, Int>>>,
        val ops: List<OpEntry>,
        val byExactClean: Map<String, List<OpEntry>>,
    )

    private class LoadedStages(
        val tileLegend: Map<Char, Triple<Int, String, String>>,
        val byCode: Map<String, StageEntry>,
    )

    @Volatile
    private var cachedOps: LoadedOps? = null

    @Volatile
    private var cachedStages: LoadedStages? = null

    private val loadLock = Any()

    /** 清空内存缓存（当用户外部热更字典后调用）。 */
    fun invalidateCache() {
        synchronized(loadLock) {
            cachedOps = null
            cachedStages = null
        }
    }

    /** 检查某关卡代号在全量字典中是否存在且具备 3D 透视相机校准。 */
    fun hasCalibratedStage(context: Context, rawCode: String): Boolean {
        val code = normalizeStageCode(rawCode)
        if (code.isEmpty()) return false
        val stg = ensureStages(context)?.byCode?.get(code) ?: return false
        return stg.hasCamera
    }

    /** 在全量关卡字典中按代号查表，并展开为 Rust `StagePreset` 标准 JSON（缺 3D 相机时返回 null）。 */
    fun buildStagePresetJson(context: Context, rawCode: String): String? {
        val code = normalizeStageCode(rawCode)
        if (code.isEmpty()) return null
        val loaded = ensureStages(context) ?: return null
        val stg = loaded.byCode[code] ?: return null
        if (!stg.hasCamera || stg.packedGrid.length != stg.rows * stg.cols) {
            Log.w(TAG, "CombatGameDataCatalog: stage $code 缺少相机校准或地形尺寸异常，拒绝加载")
            return null
        }

        val tiles = JSONArray()
        for (r in 0 until stg.rows) {
            for (c in 0 until stg.cols) {
                val ch = stg.packedGrid[r * stg.cols + c]
                val leg = loaded.tileLegend[ch] ?: Triple(1, "none", "tile_forbidden")
                tiles.put(
                    JSONObject().apply {
                        put("row", r)
                        put("col", c)
                        put("height", leg.first)
                        put("buildable", leg.second)
                        put("tile_key", leg.third)
                    },
                )
            }
        }

        val root = JSONObject().apply {
            put("schema_version", 1)
            put("stage_code", stg.code)
            put("rows", stg.rows)
            put("cols", stg.cols)
            put("row_origin", "bottom_up")
            put("view", JSONArray().apply { stg.view.forEach { put(it) } })
            put("view_side", JSONArray().apply { stg.viewSide.forEach { put(it) } })
            put("initial_dp", stg.initDp)
            put("dp_rate_per_sec", stg.dpRate)
            put("deploy_limit", stg.deployLimit)
            put("life_points", stg.lifePoints)
            put("tiles", tiles)
            stg.preview?.let { prv ->
                if (prv.size == 8 || prv.size == 16) {
                    put("stage_preview", JSONArray().apply { prv.forEach { put(it) } })
                }
            }
            stg.avgDef?.let { put("avg_def_norm", it) }
            stg.avgRes?.let { put("avg_res_norm", it) }
            stg.routeIntel?.let { riList ->
                if (riList.isNotEmpty()) {
                    put(
                        "ri",
                        JSONArray().apply {
                            for (rec in riList) {
                                put(JSONArray().apply { rec.forEach { put(it) } })
                            }
                        },
                    )
                }
            }
        }
        return root.toString()
    }

    /** 读取关卡元信息（用于 12 选 8 编队偏好判断）。 */
    fun getStageMeta(context: Context, rawCode: String): StageEntry? {
        val code = normalizeStageCode(rawCode)
        if (code.isEmpty()) return null
        return ensureStages(context)?.byCode?.get(code)
    }

    /** 从 OCR 识别文本中提取并验证关卡代号（仅返回字典中存在且有相机的合法关卡）。 */
    fun matchStageCodeFromOcr(context: Context, ocrText: String): String? {
        val loaded = ensureStages(context) ?: return null
        val upper = ocrText.trim().uppercase(Locale.US)
            .replace('—', '-')
            .replace('－', '-')
            .replace('_', '-')
        if (upper.isEmpty()) return null

        // 直接匹配标准代号（如 0-1, 1-7, CE-6, LS-6, S4-1, H8-4, EX-8, TR-12, IW-9）
        val regex = Regex("""([A-Z]{0,3}\d{1,2}-\d{1,2})""")
        for (m in regex.findAll(upper)) {
            val cand = m.groupValues[1]
            val entry = loaded.byCode[cand]
            if (entry != null && entry.hasCamera) {
                return entry.code
            }
        }
        // 回退：去掉空白直接查
        val compact = upper.replace(Regex("""[^A-Z0-9\-]"""), "")
        val direct = loaded.byCode[compact]
        return if (direct != null && direct.hasCamera) direct.code else null
    }

    /**
     * 模糊匹配编队卡片 OCR 文本到全量干员表：
     * - 精确匹配优先；
     * - 长度 >= 3 时允许 Levenshtein 编辑距离 <= 1；
     * - 同名异格（如阿米娅术师/近卫/医疗）支持可选 `classRgb` 显色消歧，单色白图标则确定性回落术师优先。
     */
    fun matchOperator(
        context: Context,
        rawOcrText: String,
        classRgb: Triple<Int, Int, Int>? = null,
    ): OpEntry? {
        val loaded = ensureOps(context) ?: return null
        val clean = cleanOperatorName(rawOcrText)
        if (clean.length < 2) return null

        loaded.byExactClean[clean]?.let { candidates ->
            return pickPreferredHomonym(candidates, classRgb)
        }

        // 常见 OCR 水印前缀噪（如卡片背景 "RHODES ISLAND" 扫出的 ESISLA斑点 / S安赛尔 / 5月见夜）：
        // 剥离纯 ASCII 前缀/尾噪再查精确匹配，覆盖 2 字短名（夜刀/斑点/炎熔）
        val cjkOnly = clean.replace(Regex("""[A-Z0-9]"""), "")
        if (cjkOnly.length >= 2 && cjkOnly != clean) {
            loaded.byExactClean[cjkOnly]?.let { candidates ->
                return pickPreferredHomonym(candidates, classRgb)
            }
        }

        // 常见 OCR 尾噪/前缀噪：检查是否包含完整中文干员名
        if (clean.length >= 3) {
            val probeText = if (cjkOnly.length >= 2) cjkOnly else clean
            for (op in loaded.ops) {
                if (op.cleanName.length >= 2 && probeText.contains(op.cleanName) && probeText.length - op.cleanName.length <= 2) {
                    return loaded.byExactClean[op.cleanName]?.let { pickPreferredHomonym(it, classRgb) } ?: op
                }
            }
        }

        // 编辑距离 <= 1 模糊容错（长度 >= 3 才开放，防止 2 字名互相误匹配）
        if (clean.length >= 3) {
            var bestOp: OpEntry? = null
            var bestDist = 2
            for (op in loaded.ops) {
                if (kotlin.math.abs(op.cleanName.length - clean.length) > 1) continue
                val d = levenshteinBounded(clean, op.cleanName, 1)
                if (d < bestDist) {
                    bestDist = d
                    bestOp = op
                    if (d == 1 && op.cleanName.length == clean.length) break
                }
            }
            if (bestOp != null) {
                return loaded.byExactClean[bestOp.cleanName]?.let { pickPreferredHomonym(it, classRgb) } ?: bestOp
            }
        }
        return null
    }

    /**
     * 将编队页扫描到的干员列表（1..13 人）精选为 V12（12 槽）或 V11（8 槽）策略槽位，并输出 `SquadSlotPreset[]` JSON：
     * - `<= maxSlots` 人全量保留，Rust 侧自动封死空槽绝不塞假人；
     * - `> maxSlots` 人按角色均衡精选，按当前精英化真实费用降序排列并附带 `portrait_dhash` 供战斗 `t=0` 二分图匹配。
     */
    fun buildSmartSquadPresetsJson(
        context: Context,
        scanned: List<ScannedSquadCard>,
        stageCode: String? = null,
        maxSlots: Int = 12,
    ): SquadSelectionResult? {
        val loaded = ensureOps(context) ?: return null
        if (scanned.isEmpty()) return null
        val cap = maxSlots.coerceIn(1, 12)

        // 去重同一干员 ID（保留 OCR 置信度更高者）
        val dedup = linkedMapOf<String, ScannedSquadCard>()
        for (c in scanned) {
            val prev = dedup[c.op.id]
            if (prev == null || c.ocrScore > prev.ocrScore) {
                dedup[c.op.id] = c
            }
        }
        val pool = dedup.values.toList()
        val stageMeta = stageCode?.let { getStageMeta(context, it) }

        val chosen = if (pool.size <= cap) {
            pool
        } else {
            selectBalancedKOfN(pool, stageMeta, cap)
        }

        // 先对全部扫描到的编队干员（最多 12 人）按费用降序计算真实底栏先验位次 0..N-1，
        // 确保 12 选 8 跳过高费未入选卡（如 27 费炎熔）时，其余干员的 expected_dock_rank 仍对齐真实底栏下标！
        val fullOrdered = pool.sortedWith(
            compareByDescending<ScannedSquadCard> { phaseFor(it).cost }
                .thenByDescending { it.op.rarity }
                .thenBy { it.cardIndex },
        )
        val fullRankByOpId = HashMap<String, Int>(fullOrdered.size)
        fullOrdered.forEachIndexed { idx, card -> fullRankByOpId[card.op.id] = idx }

        // 按该精英阶段真实费用降序排布，与明日方舟底栏右贵左便宜排序一致
        val ordered = chosen.sortedWith(
            compareByDescending<ScannedSquadCard> { phaseFor(it).cost }
                .thenByDescending { it.op.rarity }
                .thenBy { it.cardIndex },
        )

        val arr = JSONArray()
        val names = mutableListOf<String>()
        for (card in ordered) {
            val op = card.op
            val clampedElite = card.eliteTier.coerceIn(0, (op.phases.size - 1).coerceAtLeast(0))
            val ph = op.phases[clampedElite]
            // E0 仅解锁 S1(0)，E1 最多解锁 S2(1)，E2 解锁全部技能
            val maxUnlockedSk = clampedElite.coerceAtMost((op.skills.size - 1).coerceAtLeast(0))
            val skIdx = op.defaultSkill.coerceIn(0, maxUnlockedSk)
            val sk = op.skills.getOrNull(skIdx) ?: op.skills.first()

            val baseRange = loaded.ranges[ph.rangeId] ?: listOf(0 to 0)
            val skillRange = when {
                sk.rangeAll -> null
                !sk.skillRangeId.isNullOrEmpty() -> loaded.ranges[sk.skillRangeId]
                !sk.skillRangeOffsets.isNullOrEmpty() -> sk.skillRangeOffsets
                else -> null
            }

            val roleLabel = when (op.prof) {
                "PIONEER" -> "vanguard"
                "SNIPER" -> "sniper"
                "CASTER" -> "caster"
                "WARRIOR" -> "guard"
                "TANK" -> "defender"
                "MEDIC" -> "medic"
                "SUPPORT" -> "supporter"
                else -> "specialist"
            }

            val presetObj = JSONObject().apply {
                put("role", roleLabel)
                put("op_id", op.id)
                put("name_zh", op.name)
                if (card.portraitDhash != null && card.portraitDhash != 0L) {
                    // Rust serde_json u64 需以无符号数字写入，避免负数溢出
                    put("portrait_dhash", java.lang.Long.toUnsignedString(card.portraitDhash).toBigInteger())
                }
                card.portraitRgb?.let { (r, g, b) ->
                    put("portrait_rgb", JSONArray().apply {
                        put(r.coerceIn(0, 255))
                        put(g.coerceIn(0, 255))
                        put(b.coerceIn(0, 255))
                    })
                }
                put("skill_verified", false)
                fullRankByOpId[op.id]?.let { put("expected_dock_rank", it) }
                put("cost", ph.cost.toDouble())
                put("is_melee", op.pos == "MELEE" || op.pos == "ALL")
                put("is_ranged", op.pos == "RANGED" || op.pos == "ALL")
                put("is_arts", sk.isArts)
                put("is_heal_pure", op.prof == "MEDIC")
                put("is_vanguard", op.prof == "PIONEER")
                put("is_fast_redeploy", ph.respawn <= 25)
                put("block_cnt", ph.blockCnt.toDouble())
                put("atk", ph.atk.toDouble())
                put("def", ph.def.toDouble())
                put("res", ph.res.toDouble())
                put("max_hp", ph.maxHp.toDouble())
                put("base_attack_time", ph.bat)
                put("is_manual", sk.isManual)
                put("can_stop", sk.canStop)
                put("can_hit_air", sk.canHitAir)
                put("is_aoe", sk.isAoe)
                put("drops_block_on_skill", sk.dropsBlock)
                put("has_heal_skill_or_trait", sk.hasHeal)
                put("is_unhealable_or_self_sustain", sk.selfSustain)
                put("is_dp_generator", sk.isDpGen)
                put("skill_dps_mult", sk.dpsMult)
                put("skill_cycle_uptime", sk.uptime)
                put("skill_expands_range", sk.rangeExpand)
                put("skill_cost", sk.spCost)
                put("range_offsets", encodeOffsets(baseRange))
                // V11 扩展字段
                put("init_sp", sk.initSp)
                put("skill_duration", sk.dur)
                put("is_forever", sk.isForever)
                put("is_auto", sk.isAuto)
                put("sp_type_time", sk.spType == 0)
                put("sp_type_attack", sk.spType == 1)
                put("sp_type_hurt", sk.spType == 2)
                put("is_ammo", sk.isAmmo)
                put("adds_def_or_block", sk.addsDefOrBlock)
                put("strictly_unhealable", sk.strictlyUnhealable)
                put("base_taunt", sk.baseTaunt)
                put("has_self_shield_or_invuln", sk.hasShield)
                if (skillRange != null) {
                    put("skill_range_offsets", encodeOffsets(skillRange))
                }
                put("skill_range_all", sk.rangeAll)
                // V12 组合式机制原语（与 Rust SquadSlotPreset::to_v12_static_feats 100% 对齐）
                val b = sk.v12Bits
                put("is_true_damage", (b and (1 shl 0)) != 0)
                put("is_elemental_damage", (b and (1 shl 1)) != 0)
                put("has_stun", (b and (1 shl 2)) != 0)
                put("has_slow_or_bind", (b and (1 shl 3)) != 0)
                put("has_shift_push_pull", (b and (1 shl 4)) != 0)
                put("has_def_res_shred", (b and (1 shl 5)) != 0)
                put("has_ally_buff", (b and (1 shl 6)) != 0)
                put("has_stealth_or_camo", (b and (1 shl 7)) != 0)
                put("is_multi_target", ((b and (1 shl 8)) != 0) || sk.isAoe || sk.targetCount >= 2)
                put("target_count", sk.targetCount.coerceIn(1, 12))
                put("has_summon_or_token", (b and (1 shl 10)) != 0)
                put("has_dodge_or_dmg_reduct", (b and (1 shl 11)) != 0)
                put("has_res_revive_or_undying", (b and (1 shl 12)) != 0)
            }
            arr.put(presetObj)
            names.add("${op.name}(${ph.cost})")
        }
        return SquadSelectionResult(
            presetsJson = arr.toString(),
            selectedNames = names,
            totalScanned = pool.size,
        )
    }

    private fun selectBalancedKOfN(
        pool: List<ScannedSquadCard>,
        stageMeta: StageEntry?,
        cap: Int,
    ): List<ScannedSquadCard> {
        val selected = mutableListOf<ScannedSquadCard>()
        val used = mutableSetOf<String>()
        fun pick(pred: (ScannedSquadCard) -> Boolean, cmp: Comparator<ScannedSquadCard>) {
            if (selected.size >= cap) return
            val cand = pool.filter { it.op.id !in used && pred(it) }.minWithOrNull(cmp) ?: return
            selected.add(cand)
            used.add(cand.op.id)
        }

        val byLowCostThenStrong = compareBy<ScannedSquadCard> { phaseFor(it).cost }
            .thenByDescending { it.op.rarity }
            .thenByDescending { it.eliteTier }
        val byStrongThenLowCost = compareByDescending<ScannedSquadCard> { it.op.rarity }
            .thenByDescending { it.eliteTier }
            .thenByDescending { phaseFor(it).atk }
            .thenBy { phaseFor(it).cost }

        val needAir = (stageMeta?.preview?.getOrNull(1) ?: 0.1) > 0.0
        val highDef = (stageMeta?.avgDef ?: 0.25) >= 0.40

        // 1. 低费先手产费先锋（确保开局不断费）
        pick({ it.op.prof == "PIONEER" }, byLowCostThenStrong)
        // 2. 低费近战堵口/先锋或近卫（防前波快狗）
        pick({ it.op.pos == "MELEE" && phaseFor(it).blockCnt >= 2 }, byLowCostThenStrong)
        // 3. 主力地面阻挡（重装或强攻近卫）
        pick({ it.op.prof == "TANK" || (it.op.prof == "WARRIOR" && phaseFor(it).blockCnt >= 2) }, byStrongThenLowCost)
        // 4. 对空狙击（低费高效优先）
        if (needAir) {
            pick({ it.op.prof == "SNIPER" }, byLowCostThenStrong)
        }
        // 5. 治疗/奶盾保障续航
        pick({ it.op.prof == "MEDIC" || it.op.skills.any { s -> s.hasHeal } }, byLowCostThenStrong)
        // 6. 法伤输出（高甲关优先双法伤）
        pick({ it.op.prof == "CASTER" || it.op.skills.any { s -> s.isArts } }, byStrongThenLowCost)
        if (highDef) {
            pick({ it.op.prof == "CASTER" || it.op.skills.any { s -> s.isArts } }, byStrongThenLowCost)
        }
        // 7. 第二名近战主力输出/阻挡
        pick({ it.op.pos == "MELEE" && phaseFor(it).blockCnt >= 1 }, byStrongThenLowCost)
        // 8. 余位按综合战力与合理费用补齐至 cap 人
        val remaining = pool.filter { it.op.id !in used }.sortedWith(byStrongThenLowCost)
        for (c in remaining) {
            if (selected.size >= cap) break
            selected.add(c)
            used.add(c.op.id)
        }
        return selected
    }

    private fun phaseFor(card: ScannedSquadCard): OpPhase {
        val idx = card.eliteTier.coerceIn(0, (card.op.phases.size - 1).coerceAtLeast(0))
        return card.op.phases[idx]
    }

    private fun encodeOffsets(pts: List<Pair<Int, Int>>): JSONArray = JSONArray().apply {
        for ((dx, dy) in pts) {
            put(JSONArray().apply {
                put(dx)
                put(dy)
            })
        }
    }

    private fun pickPreferredHomonym(
        candidates: List<OpEntry>,
        classRgb: Triple<Int, Int, Int>? = null,
    ): OpEntry {
        if (candidates.size == 1) return candidates[0]
        // 明日方舟编队卡左上职业图标通常为深底纯白单色；仅当探针采到高饱和显色特征时才按职业色消歧，
        // 单色或未传参时保持确定性 CASTER -> 首项回落，绝不因背景噪色误判异格。
        if (classRgb != null) {
            val (r, g, b) = classRgb
            val maxC = maxOf(r, g, b)
            val minC = minOf(r, g, b)
            // 保守高饱和阈值（>=70），避免立绘肤色/发丝渗色把术师阿米娅误翻为近卫或医疗
            if (maxC - minC >= 70) {
                val preferredProf = when {
                    r >= g + 60 && r >= b + 60 -> "WARRIOR"
                    g >= r + 60 && g >= b + 40 -> "MEDIC"
                    b >= r + 60 && b >= g + 40 -> "CASTER"
                    else -> null
                }
                if (preferredProf != null) {
                    candidates.firstOrNull { it.prof == preferredProf }?.let { return it }
                }
            }
        }
        return candidates.firstOrNull { it.prof == "CASTER" } ?: candidates[0]
    }

    private fun normalizeStageCode(raw: String): String =
        raw.trim().uppercase(Locale.US).replace('—', '-').replace('－', '-')

    private fun cleanOperatorName(raw: String): String =
        raw.trim()
            .replace(Regex("""[\s·•・'‘’"“”\-_.,，。!！?？()（）\[\]【】]"""), "")
            .uppercase(Locale.US)

    private fun levenshteinBounded(a: String, b: String, maxDist: Int): Int {
        val n = a.length
        val m = b.length
        if (kotlin.math.abs(n - m) > maxDist) return maxDist + 1
        var prev = IntArray(m + 1) { it }
        var curr = IntArray(m + 1)
        for (i in 1..n) {
            curr[0] = i
            var rowMin = curr[0]
            for (j in 1..m) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                curr[j] = minOf(
                    prev[j] + 1,
                    curr[j - 1] + 1,
                    prev[j - 1] + cost,
                )
                if (curr[j] < rowMin) rowMin = curr[j]
            }
            if (rowMin > maxDist) return maxDist + 1
            val tmp = prev
            prev = curr
            curr = tmp
        }
        return prev[m]
    }

    private fun openCatalogStream(context: Context, baseName: String): InputStream? {
        val app = context.applicationContext
        val names = listOf("$baseName.gz", baseName)
        val candidates = mutableListOf<File>()
        for (n in names) {
            app.getExternalFilesDir(null)?.resolve(ASSET_DIR)?.resolve(n)
                ?.takeIf { it.isFile && it.length() > 0L }
                ?.let { candidates.add(it) }
            File(app.filesDir, "$ASSET_DIR/$n")
                .takeIf { it.isFile && it.length() > 0L }
                ?.let { candidates.add(it) }
        }
        val overrideFile = candidates.maxByOrNull { it.lastModified() }
        if (overrideFile != null) {
            Log.i(TAG, "CombatGameDataCatalog: using override ${overrideFile.absolutePath}")
            return overrideFile.inputStream()
        }
        // 注意：Android AAPT2 打包 assets/*.gz 时会自动解压并剥离 .gz 后缀，故同时探测 .gz 与纯 .json
        for (n in names) {
            val s = runCatching { app.assets.open("$ASSET_DIR/$n") }.getOrNull()
            if (s != null) return s
        }
        return null
    }

    private fun readCatalogJson(context: Context, baseName: String): JSONObject? {
        val stream = openCatalogStream(context, baseName) ?: return null
        return runCatching {
            val buffered = java.io.BufferedInputStream(stream)
            buffered.mark(4)
            val b0 = buffered.read()
            val b1 = buffered.read()
            buffered.reset()
            val isGzip = (b0 == 0x1F && b1 == 0x8B)
            val decoded = if (isGzip) GZIPInputStream(buffered) else buffered
            decoded.bufferedReader(Charsets.UTF_8).use { reader ->
                JSONObject(reader.readText())
            }
        }.onFailure {
            Log.e(TAG, "CombatGameDataCatalog failed to load $baseName: ${it.message}")
        }.getOrNull()
    }

    private fun ensureOps(context: Context): LoadedOps? {
        cachedOps?.let { return it }
        synchronized(loadLock) {
            cachedOps?.let { return it }
            val root = readCatalogJson(context, OPS_FILE) ?: return null
            val rangesObj = root.optJSONObject("ranges") ?: JSONObject()
            val ranges = HashMap<String, List<Pair<Int, Int>>>(rangesObj.length())
            val rk = rangesObj.keys()
            while (rk.hasNext()) {
                val rid = rk.next()
                val arr = rangesObj.optJSONArray(rid) ?: continue
                val pts = ArrayList<Pair<Int, Int>>(arr.length())
                for (i in 0 until arr.length()) {
                    val p = arr.optJSONArray(i) ?: continue
                    if (p.length() >= 2) pts.add(p.getInt(0) to p.getInt(1))
                }
                ranges[rid] = pts
            }

            val opsArr = root.optJSONArray("operators") ?: JSONArray()
            val ops = ArrayList<OpEntry>(opsArr.length())
            val byExact = HashMap<String, MutableList<OpEntry>>(opsArr.length())
            for (i in 0 until opsArr.length()) {
                val o = opsArr.optJSONObject(i) ?: continue
                val phasesArr = o.optJSONArray("phases") ?: continue
                val phases = ArrayList<OpPhase>(phasesArr.length())
                for (p in 0 until phasesArr.length()) {
                    val pa = phasesArr.optJSONArray(p) ?: continue
                    if (pa.length() < 9) continue
                    phases.add(
                        OpPhase(
                            cost = pa.getInt(0),
                            maxHp = pa.getInt(1),
                            atk = pa.getInt(2),
                            def = pa.getInt(3),
                            res = pa.getInt(4),
                            blockCnt = pa.getInt(5),
                            bat = pa.getDouble(6),
                            respawn = pa.getInt(7),
                            rangeId = pa.optString(8, ""),
                        ),
                    )
                }
                if (phases.isEmpty()) continue
                val skArr = o.optJSONArray("skills") ?: JSONArray()
                val skills = ArrayList<OpSkill>(skArr.length())
                for (s in 0 until skArr.length()) {
                    val so = skArr.optJSONObject(s) ?: continue
                    val sroff = so.optJSONArray("sroff")?.let { ja ->
                        val list = ArrayList<Pair<Int, Int>>(ja.length())
                        for (j in 0 until ja.length()) {
                            val pt = ja.optJSONArray(j) ?: continue
                            if (pt.length() >= 2) list.add(pt.getInt(0) to pt.getInt(1))
                        }
                        list
                    }
                    val hasTok = o.optBoolean("has_tok", false)
                    val subProf = o.optString("sub_prof", "")
                    val v12Bits = if (so.has("v12")) {
                        so.optInt("v12", 0)
                    } else {
                        // 兼容旧版 ops_catalog.json.gz：由 dmgc / cc / rall / has_tok 合成基础 V12 掩码
                        val dmgc = so.optJSONArray("dmgc")
                        val cc = so.optInt("cc", 0)
                        val isAoeLegacy = so.optBoolean("aoe", false)
                        val isRallLegacy = so.optBoolean("rall", false)
                        ((if (dmgc != null && dmgc.optInt(2, 0) != 0) 1 shl 0 else 0)
                            or (if ((dmgc != null && dmgc.optInt(3, 0) != 0) || subProf in setOf("ritualist", "primcaster", "primguard", "primprotector")) 1 shl 1 else 0)
                            or (if ((cc and 1) != 0) 1 shl 2 else 0)
                            or (if ((cc and 2) != 0 || subProf == "slower") 1 shl 3 else 0)
                            or (if ((cc and 4) != 0 || subProf in setOf("pusher", "hookmaster")) 1 shl 4 else 0)
                            or (if ((cc and 8) != 0 || subProf == "underminer") 1 shl 5 else 0)
                            or (if (subProf in setOf("bard", "blessing", "craftsman", "instructor", "counsellor")) 1 shl 6 else 0)
                            or (if (isAoeLegacy) 1 shl 8 else 0)
                            or (if (isRallLegacy) 1 shl 9 else 0)
                            or (if (hasTok || subProf in setOf("summoner", "tactician", "traper", "craftsman")) 1 shl 10 else 0)
                            or (if (subProf == "dollkeeper") 1 shl 12 else 0))
                    }
                    val tc = so.optInt("tc", if (so.optBoolean("aoe", false)) 3 else 1).coerceIn(1, 12)
                    skills.add(
                        OpSkill(
                            sid = so.optString("sid", ""),
                            spCost = so.optDouble("sp", 0.0),
                            initSp = so.optDouble("isp", 0.0),
                            dur = so.optDouble("dur", 0.0),
                            isManual = so.optBoolean("man", false),
                            isAuto = so.optBoolean("auto", false),
                            canStop = so.optBoolean("stop", false),
                            isForever = so.optBoolean("fvr", false),
                            isAmmo = so.optBoolean("ammo", false),
                            spType = so.optInt("spt", 0),
                            dpsMult = so.optDouble("dm", 1.0),
                            uptime = so.optDouble("up", 0.0),
                            isArts = so.optBoolean("arts", false),
                            isAoe = so.optBoolean("aoe", false),
                            canHitAir = so.optBoolean("air", false),
                            dropsBlock = so.optBoolean("drp", false),
                            addsDefOrBlock = so.optBoolean("def", false),
                            isDpGen = so.optBoolean("dp", false),
                            hasHeal = so.optBoolean("heal", false),
                            selfSustain = so.optBoolean("sus", false),
                            strictlyUnhealable = so.optBoolean("unh", false),
                            baseTaunt = so.optDouble("tnt", 0.0),
                            hasShield = so.optBoolean("shd", false),
                            rangeExpand = so.optBoolean("rexp", false),
                            rangeAll = so.optBoolean("rall", false),
                            skillRangeId = so.optString("srid", "").takeIf { it.isNotEmpty() },
                            skillRangeOffsets = sroff,
                            v12Bits = v12Bits,
                            targetCount = tc,
                        ),
                    )
                }
                if (skills.isEmpty()) continue
                val name = o.optString("name", "")
                val clean = cleanOperatorName(name)
                val entry = OpEntry(
                    id = o.optString("id", ""),
                    name = name,
                    cleanName = clean,
                    rarity = o.optInt("rarity", 3),
                    prof = o.optString("prof", "WARRIOR"),
                    subProf = o.optString("sub_prof", ""),
                    pos = o.optString("pos", "MELEE"),
                    defaultSkill = o.optInt("def_sk", 0),
                    phases = phases,
                    skills = skills,
                )
                ops.add(entry)
                if (clean.isNotEmpty()) {
                    byExact.getOrPut(clean) { mutableListOf() }.add(entry)
                }
            }
            val loaded = LoadedOps(ranges = ranges, ops = ops, byExactClean = byExact)
            cachedOps = loaded
            Log.i(TAG, "CombatGameDataCatalog loaded ${ops.size} ops, ${ranges.size} ranges")
            return loaded
        }
    }

    private fun ensureStages(context: Context): LoadedStages? {
        cachedStages?.let { return it }
        synchronized(loadLock) {
            cachedStages?.let { return it }
            val root = readCatalogJson(context, STAGES_FILE) ?: return null
            val legObj = root.optJSONObject("tile_legend") ?: JSONObject()
            val legend = HashMap<Char, Triple<Int, String, String>>(legObj.length())
            val lk = legObj.keys()
            while (lk.hasNext()) {
                val k = lk.next()
                if (k.isEmpty()) continue
                val arr = legObj.optJSONArray(k) ?: continue
                if (arr.length() >= 3) {
                    legend[k[0]] = Triple(arr.getInt(0), arr.getString(1), arr.getString(2))
                }
            }
            val stgObj = root.optJSONObject("stages") ?: JSONObject()
            val byCode = HashMap<String, StageEntry>(stgObj.length())
            val sk = stgObj.keys()
            while (sk.hasNext()) {
                val code = sk.next()
                val s = stgObj.optJSONObject(code) ?: continue
                val vArr = s.optJSONArray("v") ?: continue
                val vsArr = s.optJSONArray("vs") ?: continue
                if (vArr.length() < 3 || vsArr.length() < 3) continue
                val prvArr = s.optJSONArray("prv")
                val prv = if (prvArr != null && (prvArr.length() == 8 || prvArr.length() == 16)) {
                    DoubleArray(prvArr.length()) { idx -> prvArr.getDouble(idx) }
                } else {
                    null
                }
                val riArr = s.optJSONArray("ri")
                val routeIntel = if (riArr != null && riArr.length() > 0) {
                    val list = ArrayList<IntArray>(riArr.length())
                    for (j in 0 until riArr.length()) {
                        val rec = riArr.optJSONArray(j) ?: continue
                        if (rec.length() >= 7) {
                            list.add(IntArray(7) { k -> rec.optInt(k, 0) })
                        }
                    }
                    list.takeIf { it.isNotEmpty() }
                } else {
                    null
                }
                byCode[code] = StageEntry(
                    code = code,
                    stageId = s.optString("sid", ""),
                    name = s.optString("name", ""),
                    rows = s.optInt("r", 0),
                    cols = s.optInt("c", 0),
                    view = doubleArrayOf(vArr.getDouble(0), vArr.getDouble(1), vArr.getDouble(2)),
                    viewSide = doubleArrayOf(vsArr.getDouble(0), vsArr.getDouble(1), vsArr.getDouble(2)),
                    hasCamera = s.optBoolean("cam", false),
                    initDp = s.optDouble("dp", 10.0),
                    dpRate = s.optDouble("dpr", 1.0),
                    deployLimit = s.optInt("lim", 8),
                    lifePoints = s.optInt("lp", 3),
                    packedGrid = s.optString("g", ""),
                    preview = prv,
                    avgDef = if (s.has("def")) s.optDouble("def") else null,
                    avgRes = if (s.has("res")) s.optDouble("res") else null,
                    routeIntel = routeIntel,
                )
            }
            val loaded = LoadedStages(tileLegend = legend, byCode = byCode)
            cachedStages = loaded
            Log.i(TAG, "CombatGameDataCatalog loaded ${byCode.size} calibrated stages")
            return loaded
        }
    }
}

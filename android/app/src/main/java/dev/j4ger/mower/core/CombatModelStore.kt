package dev.j4ger.mower.core

import android.content.Context
import android.net.Uri
import android.util.Log
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.RuntimeBus
import java.io.File
import java.io.FileOutputStream
import java.util.Locale

/**
 * 作战策略模型（V7 / V11 / V12 / V13 INT8 ONNX）存储与探测管理器。
 *
 * 为什么采用「外部覆盖目录优先 → 内部私有目录回落」双路径探测：
 * - 开发联调期可通过 `adb push` 直接热替换到 `Android/data/.../files/models/combat_v7/combat.onnx`，免去重装或 SAF 选文件；
 * - 生产真机通过系统文件选择器（SAF）导入时原子写入内部私有目录，确保进程崩溃或磁盘满时不残留半截损坏模型。
 */
object CombatModelStore {
    private const val TAG = "Mower"

    const val SUB_DIR = "models/combat_v7"
    const val MODEL_FILE = "combat.onnx"
    const val VISION_MODEL_FILE = "combat_vision.onnx"
    const val STAGE_OVERRIDE_FILE = "stage.json"
    private const val MIN_VISION_BYTES = 64L * 1024L
    private const val STAGE_ASSETS_DIR = "combat/stages"
    private const val DEFAULT_STAGE_CODE = "1-7"
    private const val MAX_STAGE_JSON_BYTES = 256L * 1024L

    data class ProbeResult(
        val status: CombatModelStatus,
        val modelPath: String?,
        val summary: String,
        val visionModelPath: String? = null,
        val visionSummary: String = "未加载（回退启发式）",
    )

    /** 探测设备上可用的作战策略模型与可选 CombatVision V2.x 视觉模型（外部热替换与内部 SAF 并存时取较新者）。 */
    fun probe(context: Context): ProbeResult {
        val app = context.applicationContext
        val chosenPolicy = probeFilePair(app, MODEL_FILE, 1L)
        val chosenVision = probeFilePair(app, VISION_MODEL_FILE, MIN_VISION_BYTES)
        val visionPath = chosenVision?.first?.absolutePath
        val visionSummary = chosenVision?.let { (file, isExt) ->
            val extTag = if (isExt) "（外部）" else ""
            "CV2 · ${formatSize(file.length())}$extTag"
        } ?: "未加载（回退启发式）"

        if (chosenPolicy != null) {
            val (file, isExternal) = chosenPolicy
            val suffix = if (isExternal) "（外部热替换）" else ""
            val cvSuffix = if (visionPath != null) " + $visionSummary" else ""
            return ProbeResult(
                status = CombatModelStatus.V7_INT8_READY,
                modelPath = file.absolutePath,
                summary = "作战 INT8 · ${formatSize(file.length())}$suffix$cvSuffix",
                visionModelPath = visionPath,
                visionSummary = visionSummary,
            )
        }
        return ProbeResult(
            status = CombatModelStatus.NOT_IMPORTED,
            modelPath = null,
            summary = "未导入 ONNX 模型",
            visionModelPath = visionPath,
            visionSummary = visionSummary,
        )
    }

    private fun probeFilePair(app: Context, fileName: String, minBytes: Long): Pair<File, Boolean>? {
        val extFile = app.getExternalFilesDir(null)?.resolve(SUB_DIR)?.resolve(fileName)
            ?.takeIf { it.isFile && it.length() >= minBytes }
        val intFile = File(app.filesDir, "$SUB_DIR/$fileName")
            .takeIf { it.isFile && it.length() >= minBytes }
        return when {
            extFile != null && intFile != null -> {
                if (intFile.lastModified() >= extFile.lastModified()) intFile to false else extFile to true
            }
            intFile != null -> intFile to false
            extFile != null -> extFile to true
            else -> null
        }
    }

    /**
     * 从 SAF [uri] 原子导入 ONNX 模型到内部私有目录并刷新 [RuntimeBus]。
     *
     * 为什么先写 `.tmp` 再 `renameTo`：防止导入中途断电、用户取消或空间不足留下损坏的 `combat.onnx`，
     * 避免下次启动被误判为已就绪却在 ORT Session 初始化时崩溃。
     */
    fun importOnnxFromUri(context: Context, uri: Uri): Result<ProbeResult> = runCatching {
        val app = context.applicationContext
        val dstDir = File(app.filesDir, SUB_DIR).apply { mkdirs() }
        // 每次导入使用独立随机临时文件，防止并发导入互相覆盖写坏目标模型
        val tmpFile = File.createTempFile("combat_", ".tmp", dstDir)
        val dstFile = File(dstDir, MODEL_FILE)
        var totalBytes = 0L
        try {
            val input = app.contentResolver.openInputStream(uri)
                ?: throw IllegalArgumentException("无法读取所选文件")
            input.use { stream ->
                FileOutputStream(tmpFile).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = stream.read(buf)
                        if (read <= 0) break
                        out.write(buf, 0, read)
                        totalBytes += read
                    }
                    out.fd.sync()
                }
            }
            if (totalBytes <= 0L) {
                throw IllegalArgumentException("所选 ONNX 文件为空（0 字节）")
            }
            if (!tmpFile.renameTo(dstFile)) {
                // 极少数 ROM 上同目录覆盖 rename 需先删除旧目标
                if (dstFile.exists() && !dstFile.delete()) {
                    throw IllegalStateException("无法替换既有模型文件")
                }
                if (!tmpFile.renameTo(dstFile)) {
                    throw IllegalStateException("模型文件原子落盘失败")
                }
            }
            // 显式刷新修改时间戳，保证本次 SAF 导入的新模型一定覆盖旧的外部目录热替换文件
            runCatching { dstFile.setLastModified(System.currentTimeMillis()) }
        } catch (e: Throwable) {
            runCatching { tmpFile.delete() }
            throw e
        }

        val result = probe(app)
        RuntimeBus.update {
            it.copy(
                combatModelStatus = result.status,
                combatModelInfo = result.summary,
            )
        }
        RuntimeBus.log("已导入作战模型：${result.summary}")
        Log.i(TAG, "CombatModelStore imported ${dstFile.absolutePath} ($totalBytes bytes)")
        result
    }

    /** 从 SAF [uri] 原子导入 CombatVision V2.x ONNX 视觉模型到内部私有目录并刷新 [RuntimeBus]。 */
    fun importVisionOnnxFromUri(context: Context, uri: Uri): Result<ProbeResult> = runCatching {
        val app = context.applicationContext
        val dstDir = File(app.filesDir, SUB_DIR).apply { mkdirs() }
        val tmpFile = File.createTempFile("combat_vision_", ".tmp", dstDir)
        val dstFile = File(dstDir, VISION_MODEL_FILE)
        var totalBytes = 0L
        try {
            val input = app.contentResolver.openInputStream(uri)
                ?: throw IllegalArgumentException("无法读取所选视觉模型文件")
            input.use { stream ->
                FileOutputStream(tmpFile).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = stream.read(buf)
                        if (read <= 0) break
                        out.write(buf, 0, read)
                        totalBytes += read
                    }
                    out.fd.sync()
                }
            }
            if (totalBytes < MIN_VISION_BYTES) {
                throw IllegalArgumentException("所选视觉 ONNX 文件异常偏小（${formatSize(totalBytes)}）")
            }
            if (!tmpFile.renameTo(dstFile)) {
                if (dstFile.exists() && !dstFile.delete()) {
                    throw IllegalStateException("无法替换既有视觉模型文件")
                }
                if (!tmpFile.renameTo(dstFile)) {
                    throw IllegalStateException("视觉模型文件原子落盘失败")
                }
            }
            runCatching { dstFile.setLastModified(System.currentTimeMillis()) }
        } catch (e: Throwable) {
            runCatching { tmpFile.delete() }
            throw e
        }

        val result = probe(app)
        RuntimeBus.update {
            it.copy(
                combatModelStatus = result.status,
                combatModelInfo = result.summary,
            )
        }
        RuntimeBus.log("已导入战场视觉模型：${result.visionSummary}")
        Log.i(TAG, "CombatModelStore imported vision ${dstFile.absolutePath} ($totalBytes bytes)")
        result
    }

    /**
     * 读取指定关卡代号（如 `1-7` / `0-1` / `CE-6` / `LS-6`）的 MIT 关卡地形预设 JSON。
     *
     * 为什么先检查外部覆盖 `models/combat_v7/stage.json` 再读打包 assets：
     * - 联调新活动关或校准相机梯形时可直接 `adb push` 覆盖 `stage.json`，无需重新打包 APK；
     * - 限制外部文件 `<= 256 KB` 防止误推大文件引发内存抖动，未命中请求的关卡时安全回落至 `1-7.json`。
     */
    fun loadStagePresetJson(context: Context, stageCode: String): String? {
        val app = context.applicationContext
        val code = stageCode.trim().uppercase(Locale.US).ifBlank { DEFAULT_STAGE_CODE }

        val extStage = app.getExternalFilesDir(null)?.resolve(SUB_DIR)?.resolve(STAGE_OVERRIDE_FILE)
        if (extStage != null && extStage.isFile) {
            val len = extStage.length()
            if (len in 1L..MAX_STAGE_JSON_BYTES) {
                val externalJson = runCatching { extStage.readText(Charsets.UTF_8) }
                    .onFailure { Log.w(TAG, "读取外部关卡预设失败(${extStage.absolutePath}): ${it.message}") }
                    .getOrNull()
                if (!externalJson.isNullOrBlank()) {
                    Log.i(TAG, "CombatModelStore loaded external stage override (${len}B) for $code")
                    return externalJson
                }
            } else {
                Log.w(TAG, "忽略异常大小的外部关卡预设(${extStage.absolutePath}, ${len}B)")
            }
        }

        // 优先查询离线全量精简关卡字典（支持外部 combat/gamedata/ 热覆盖，覆盖 600+ 具备 3D 相机校准的官卡）
        CombatGameDataCatalog.buildStagePresetJson(app, code)?.let { return it }

        val assetRead = { targetCode: String ->
            runCatching {
                app.assets.open("$STAGE_ASSETS_DIR/$targetCode.json").bufferedReader(Charsets.UTF_8).use {
                    it.readText()
                }
            }.getOrNull()
        }

        assetRead(code)?.let { return it }

        // 严禁静默回落到 1-7.json，避免在未配置/缺相机校准关卡上套用错误 3D 透视相机矩阵乱拖手势
        Log.w(TAG, "未找到已校准关卡预设 $code（拒绝静默回落默认图）")
        return null
    }

    /** 启用内置 Rust DemoHeuristic 离线联调模式（无需 ONNX 文件即可体验幽灵覆层与控制链路）。 */
    fun enableDemoMode(context: Context) {
        val summary = "Rust DemoHeuristic · 离线联调"
        RuntimeBus.update {
            it.copy(
                combatModelStatus = CombatModelStatus.DEMO_MOCK,
                combatModelInfo = summary,
            )
        }
        RuntimeBus.log("作战策略已切换至演示后端：$summary")
        Log.i(TAG, "CombatModelStore enabled demo mode (${context.packageName})")
    }

    private fun formatSize(bytes: Long): String = when {
        bytes >= 1024L * 1024L -> String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
        bytes >= 1024L -> String.format(Locale.US, "%.1f KB", bytes / 1024.0)
        else -> "$bytes B"
    }
}

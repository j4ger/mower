package dev.j4ger.mower

import android.Manifest
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.CombatDriver
import dev.j4ger.mower.core.CombatModelStore
import dev.j4ger.mower.ui.DebugScreen
import dev.j4ger.mower.ui.MowerTheme
import dev.j4ger.mower.ui.RunScreen
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    private val requestProjection =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            // 授权弹窗关闭也会触发 onResume；此时不能把刚建流的会话立刻暂停
            resumeGuard = false
            val data = result.data
            if (result.resultCode == RESULT_OK && data != null) {
                val client = pendingClient
                CaptureService.start(this, result.resultCode, data, client?.packageName)
            } else {
                RuntimeBus.update { it.copy(message = "屏幕捕获授权被拒绝") }
            }
        }

    private val requestImportCombatModel =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            // 文件选择器返回同样触发 onResume，关闭防误停标记
            resumeGuard = false
            if (uri == null) return@registerForActivityResult
            if (!_importingCombatModel.compareAndSet(false, true)) return@registerForActivityResult
            // 应用级 IO 作用域 + applicationContext：旋转屏幕或销毁重建 Activity 不中断拷贝与状态回写
            val appContext = applicationContext
            appIoScope.launch {
                val result = runCatching {
                    val sizeBytes = queryDocumentSizeBytes(appContext, uri)
                    if (sizeBytes != null && sizeBytes > MAX_ONNX_IMPORT_BYTES) {
                        throw IllegalArgumentException("所选文件超过 256 MB 限制，请确认是否为量化 ONNX 模型")
                    }
                    CombatModelStore.importOnnxFromUri(appContext, uri).getOrThrow()
                }
                withContext(Dispatchers.Main) {
                    _importingCombatModel.value = false
                    result.onSuccess { probe ->
                        RuntimeBus.update { it.copy(message = "已导入作战模型：${probe.summary}") }
                        CaptureService.syncCombatMode()
                    }.onFailure { err ->
                        val reason = when (err) {
                            is OutOfMemoryError -> "内存不足，导入已中止"
                            else -> err.message ?: "导入失败"
                        }
                        RuntimeBus.log("作战模型导入失败：$reason")
                        RuntimeBus.update { it.copy(message = "模型导入失败：$reason") }
                    }
                }
            }
        }

    /** true = 下一次 onResume 是授权弹窗或文件选择器返回，跳过「展开即暂停」。 */
    private var resumeGuard = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        if (savedInstanceState != null) {
            resumeGuard = savedInstanceState.getBoolean(KEY_RESUME_GUARD, false)
            val savedPkg = savedInstanceState.getString(KEY_PENDING_CLIENT_PKG)
            if (!savedPkg.isNullOrBlank() && pendingClient == null) {
                // 进程在 MediaProjection 授权弹窗期间被系统回收后，恢复待拉起的游戏包名
                pendingClient = GameLauncher.KNOWN_CLIENTS.firstOrNull { it.packageName == savedPkg }
                    ?: GameLauncher.Client(savedPkg, savedPkg)
            }
        }
        MowerPrefs.ensureLoaded(this)
        probeCombatModelOnLaunch()
        handleDebugAutoStartIntent(intent)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            val state by RuntimeBus.state.collectAsState()
            val importingModel by importingCombatModel.collectAsState()
            var showDebug by rememberSaveable { mutableStateOf(false) }
            MowerTheme(
                themeMode = state.themeMode,
                dynamicColor = state.dynamicColor,
                accentKey = state.uiAccent,
            ) {
                Surface(modifier = Modifier.fillMaxSize()) {
                    if (showDebug) {
                        DebugScreen(onBack = { showDebug = false })
                    } else {
                        RunScreen(
                            importingCombatModel = importingModel,
                            onOpenDebug = { showDebug = true },
                        )
                    }
                }
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_PENDING_CLIENT_PKG, pendingClient?.packageName)
        outState.putBoolean(KEY_RESUME_GUARD, resumeGuard)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleDebugAutoStartIntent(intent)
    }

    /**
     * 仅 Debug 包可用的 CLI 广播直控建流入口（由 ControlReceiver `cmd=start_capture` 触发）：
     * 绕过对 Mower Compose UI 的坐标/uiautomator 模拟点击，直接走生产 `startFarming()` 授权链路。
     */
    private fun handleDebugAutoStartIntent(intent: Intent?) {
        val isDebuggable = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        if (!isDebuggable || intent == null) return
        if (!intent.getBooleanExtra(EXTRA_DEBUG_AUTO_START, false)) return
        intent.removeExtra(EXTRA_DEBUG_AUTO_START)
        val pkgOverride = intent.getStringExtra(EXTRA_DEBUG_GAME_PKG)?.takeIf { it.isNotBlank() }
        window.decorView.post {
            val clients = GameLauncher.installed(this)
            val chosen = if (pkgOverride != null) {
                clients.firstOrNull { it.packageName == pkgOverride }
            } else {
                clients.firstOrNull()
            }
            if (chosen != null) {
                selectClient(chosen)
            } else {
                startFarming()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (resumeGuard) {
            resumeGuard = false
            return
        }
        // 展开即暂停（plan §4.2）：面板可见 = 有人要操作设备，
        // 帧流关断 + 取消手势，避免面板被捕获进帧流 / 手势与人手竞争。
        val s = RuntimeBus.state.value
        if (s.capturing && !s.interactive && s.frameSize.isNotEmpty() && s.stopHint == null) {
            CaptureService.enterInteractive()
        }
    }

    override fun onDestroy() {
        // 仅在真正退出 Activity 时清理校准预演覆层；横竖屏旋转等配置变更保留 3 秒预演倒计时
        if (!isChangingConfigurations) {
            cancelScheduledPreviewClear()
            if (RuntimeBus.combatHud.value.calibrationPreviewActive) {
                RuntimeBus.clearCombatHud()
            }
        }
        super.onDestroy()
    }

    /**
     * 启动时探测本地 ONNX 模型包状态，确保主界面与校准抽屉展示真实可用状态。
     * 若此前就绪的外部/本地模型文件被删除，立即复位为未导入并把接管态降级为观察预演。
     */
    private fun probeCombatModelOnLaunch() {
        val probe = CombatModelStore.probe(this)
        var downgraded = false
        RuntimeBus.update { cur ->
            when {
                probe.status == CombatModelStatus.V7_INT8_READY ->
                    cur.copy(combatModelStatus = probe.status, combatModelInfo = probe.summary)
                cur.combatModelStatus == CombatModelStatus.V7_INT8_READY -> {
                    downgraded = cur.combatExecMode == CombatExecMode.TAKEOVER
                    cur.copy(
                        combatModelStatus = CombatModelStatus.NOT_IMPORTED,
                        combatModelInfo = probe.summary,
                        combatExecMode = CombatExecMode.DRY_RUN,
                    )
                }
                cur.combatModelStatus == CombatModelStatus.NOT_IMPORTED ->
                    cur.copy(combatModelStatus = probe.status, combatModelInfo = probe.summary)
                else -> cur
            }
        }
        if (downgraded) {
            MowerPrefs.saveConfig(this)
            CaptureService.syncCombatMode()
        }
    }

    /** 预查 SAF 文档字节数，防误选超大文件导致磁盘写爆或 OOM。 */
    private fun queryDocumentSizeBytes(context: Context, uri: Uri): Long? {
        runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { c ->
                val idx = c.getColumnIndex(OpenableColumns.SIZE)
                if (idx >= 0 && c.moveToFirst() && !c.isNull(idx)) {
                    val size = c.getLong(idx)
                    if (size >= 0L) return size
                }
            }
        }
        return runCatching {
            context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { afd ->
                afd.length.takeIf { it >= 0L }
            }
        }.getOrNull()
    }

    /** 打开系统文档选择器导入 V7 INT8 ONNX 模型文件。 */
    fun launchImportCombatModel() {
        if (_importingCombatModel.value) return
        resumeGuard = true
        // 部分 OEM 文件管理器不识别 .onnx 的 MIME，使用通配类型确保可选中
        requestImportCombatModel.launch(arrayOf("*/*"))
    }

    /** 从演示模式切回磁盘已有的本地 V7 INT8 ONNX 模型，避免重复导入。 */
    fun switchToLocalV7Model() {
        val probe = CombatModelStore.probe(this)
        if (probe.status == CombatModelStatus.V7_INT8_READY) {
            RuntimeBus.update {
                it.copy(
                    combatModelStatus = probe.status,
                    combatModelInfo = probe.summary,
                    message = "已切回本地模型：${probe.summary}",
                )
            }
            CaptureService.syncCombatMode()
        } else {
            RuntimeBus.update {
                it.copy(
                    combatModelStatus = CombatModelStatus.NOT_IMPORTED,
                    combatModelInfo = probe.summary,
                    combatExecMode = CombatExecMode.DRY_RUN,
                    message = "本地模型不存在，请重新导入",
                )
            }
            MowerPrefs.saveConfig(this)
            CaptureService.syncCombatMode()
        }
    }

    /**
     * 闪现悬浮战术意图覆盖层 3 秒，供用户离线核验全屏坐标映射。
     * 在后台 Default 线程构造预演帧，避免首次加载原生库时阻塞主线程掉帧；
     * 到期仅清理校准预演态，避免误伤正在运行的真实作战 HUD。
     */
    fun triggerCalibrationOverlayPreview(stepIdx: Int) {
        val dm = resources.displayMetrics
        val cur = RuntimeBus.state.value
        val w = if (cur.screenW > 0) cur.screenW else maxOf(dm.widthPixels, dm.heightPixels)
        val h = if (cur.screenH > 0) cur.screenH else minOf(dm.widthPixels, dm.heightPixels)
        appIoScope.launch(Dispatchers.Default) {
            val preview = CombatDriver.previewDemoStep(w, h, stepIdx)
            withContext(Dispatchers.Main) {
                RuntimeBus.updateCombatHud {
                    preview.copy(
                        active = true,
                        dryRun = true,
                        calibrationPreviewActive = true,
                        timestampMs = System.currentTimeMillis(),
                    )
                }
                scheduleCalibrationPreviewClear()
            }
        }
    }

    /**
     * 从校准抽屉一键启动安全预演：强制切入 AI 作战 + 观察预演（零触控）并拉起捕获会话。
     */
    fun startCombatSafeDryRun() {
        if (RuntimeBus.state.value.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
            CombatModelStore.enableDemoMode(this)
        }
        RuntimeBus.update {
            it.copy(
                workMode = WorkMode.COMBAT_AI,
                combatExecMode = CombatExecMode.DRY_RUN,
                combatGhostOverlay = true,
            )
        }
        MowerPrefs.saveConfig(this)
        CaptureService.syncCombatMode()
        startFarming()
    }

    /**
     * 开始除草 / 启动作战 AI：
     * 若上一轮已停机/收工且捕获服务仍驻留，先静默收口再拉起新会话；
     * 若在 AI 作战下尚未导入模型，自动开启演示模式并锁死观察预演，确保一键预演顺滑且零误触。
     */
    fun startFarming() {
        val cur = RuntimeBus.state.value
        if (cur.capturing && cur.stopHint != null) {
            CaptureService.stop(this)
        }
        ensureCombatModelForLaunch()
        RuntimeBus.update {
            it.copy(
                stopReason = null,
                stopHint = null,
                border = BorderMode.IDLE,
            )
        }
        val clients = GameLauncher.installed(this)
        when {
            clients.isEmpty() -> {
                RuntimeBus.update { it.copy(message = "未检测到明日方舟") }
            }
            clients.size == 1 -> selectClient(clients.first())
            else -> RuntimeBus.update { it.copy(clientChoices = clients) }
        }
    }

    /** 选定客户端：记录目标包名 → 请求授权（仍在前台）→ 授权后服务接管。 */
    fun selectClient(client: GameLauncher.Client) {
        pendingClient = client
        RuntimeBus.update {
            it.copy(clientChoices = emptyList(), message = "正在启动${client.label}")
        }
        startProjectionFlow()
    }

    /** 发起屏幕捕获授权弹窗（MediaProjection consent）。 */
    fun startProjectionFlow() {
        ensureCombatModelForLaunch()
        val intent = getSystemService(
            android.media.projection.MediaProjectionManager::class.java,
        )?.createScreenCaptureIntent() ?: return
        resumeGuard = true
        requestProjection.launch(intent)
    }

    /** AI 作战模式下若模型未导入，自动回落演示后端并锁死观察预演，防止冷启动落空或无模型接管。 */
    private fun ensureCombatModelForLaunch() {
        val cur = RuntimeBus.state.value
        if (cur.workMode == WorkMode.COMBAT_AI &&
            cur.combatModelStatus == CombatModelStatus.NOT_IMPORTED
        ) {
            CombatModelStore.enableDemoMode(this)
            RuntimeBus.update { it.copy(combatExecMode = CombatExecMode.DRY_RUN) }
            MowerPrefs.saveConfig(this)
            CaptureService.syncCombatMode()
        }
    }

    companion object {
        /** SAF 导入 ONNX 文件上限（256 MB），防止误选无关大文件占满存储或引发异常。 */
        private const val MAX_ONNX_IMPORT_BYTES = 256L * 1024L * 1024L
        private const val KEY_PENDING_CLIENT_PKG = "pending_client_pkg"
        private const val KEY_RESUME_GUARD = "resume_guard"
        const val EXTRA_DEBUG_AUTO_START = "mower_debug_auto_start"
        const val EXTRA_DEBUG_GAME_PKG = "mower_debug_game_pkg"

        /** 应用级后台作用域：跨配置变更执行 SAF 文件拷贝与离线预演计算。 */
        private val appIoScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

        private val previewHandler = Handler(Looper.getMainLooper())
        private var clearPreviewRunnable: Runnable? = null

        private val _importingCombatModel = MutableStateFlow(false)
        val importingCombatModel: StateFlow<Boolean> = _importingCombatModel

        /** 待拉起的客户端（授权回调时传给服务）。 */
        @Volatile
        var pendingClient: GameLauncher.Client? = null

        private fun scheduleCalibrationPreviewClear() {
            cancelScheduledPreviewClear()
            val task = Runnable {
                if (RuntimeBus.combatHud.value.calibrationPreviewActive) {
                    RuntimeBus.clearCombatHud()
                }
                clearPreviewRunnable = null
            }
            clearPreviewRunnable = task
            previewHandler.postDelayed(task, 3000L)
        }

        private fun cancelScheduledPreviewClear() {
            clearPreviewRunnable?.let { previewHandler.removeCallbacks(it) }
            clearPreviewRunnable = null
        }
    }
}

package dev.j4ger.mower

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.ui.DebugScreen
import dev.j4ger.mower.ui.MowerTheme
import dev.j4ger.mower.ui.RunScreen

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

    /** true = 下一次 onResume 是授权弹窗返回，跳过「展开即暂停」。 */
    private var resumeGuard = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        MowerPrefs.ensureLoaded(this)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            val state by RuntimeBus.state.collectAsState()
            var showDebug by remember { mutableStateOf(false) }
            MowerTheme(
                themeMode = state.themeMode,
                dynamicColor = state.dynamicColor,
            ) {
                Surface(modifier = Modifier.fillMaxSize()) {
                    if (showDebug) {
                        DebugScreen(onBack = { showDebug = false })
                    } else {
                        RunScreen(onOpenDebug = { showDebug = true })
                    }
                }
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

    /**
     * 开始除草：若上一轮已停机/收工且捕获服务仍驻留，先静默收口再拉起新会话，
     * 避免出现「点一次复位、再点一次启动」的两段式操作。
     */
    fun startFarming() {
        val cur = RuntimeBus.state.value
        if (cur.capturing && cur.stopHint != null) {
            CaptureService.stop(this)
        }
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
        val intent = getSystemService(
            android.media.projection.MediaProjectionManager::class.java,
        )?.createScreenCaptureIntent() ?: return
        resumeGuard = true
        requestProjection.launch(intent)
    }

    companion object {
        /** 待拉起的客户端（授权回调时传给服务）。 */
        @Volatile
        var pendingClient: GameLauncher.Client? = null
    }
}

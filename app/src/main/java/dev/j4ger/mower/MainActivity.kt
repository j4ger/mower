package dev.j4ger.mower

import android.Manifest
import android.content.Intent
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.MowerCore
import dev.j4ger.mower.ui.MowerScreen
import dev.j4ger.mower.ui.theme.MowerTheme
import dev.j4ger.mower.ui.theme.ThemePreference

class MainActivity : ComponentActivity() {

    private var installedClients by mutableStateOf<List<GameLauncher.Client>>(emptyList())

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    private val requestProjection =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val data = result.data
            if (result.resultCode == RESULT_OK && data != null) {
                val client = pendingClient
                CaptureService.start(this, result.resultCode, data, client?.packageName)
            } else {
                RuntimeBus.update { it.copy(message = "屏幕捕获授权已取消") }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        installedClients = GameLauncher.installed(this)

        setContent {
            val state by RuntimeBus.state.collectAsState()
            val coreVersion = remember { runCatching { MowerCore.version }.getOrDefault("dev") }
            var themePreference by rememberSaveable { mutableStateOf(ThemePreference.SYSTEM) }

            val isDark = when (themePreference) {
                ThemePreference.SYSTEM -> isSystemInDarkTheme()
                ThemePreference.LIGHT -> false
                ThemePreference.DARK -> true
            }

            // 同步状态栏与导航栏图标明暗，避免浅/深色切换时系统栏图标不可读
            LaunchedEffect(isDark) {
                val style = if (isDark) {
                    SystemBarStyle.dark(Color.TRANSPARENT)
                } else {
                    SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
                }
                enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
            }

            MowerTheme(preference = themePreference) {
                MowerScreen(
                    state = state,
                    coreVersion = coreVersion,
                    installedClients = installedClients,
                    themePreference = themePreference,
                    onCycleTheme = {
                        themePreference = when (themePreference) {
                            ThemePreference.SYSTEM -> ThemePreference.DARK
                            ThemePreference.DARK -> ThemePreference.LIGHT
                            ThemePreference.LIGHT -> ThemePreference.SYSTEM
                        }
                    },
                    onStart = {
                        if (state.farmMode) startFarming() else startProjectionFlow()
                    },
                    onStop = {
                        CaptureService.stop(this)
                    },
                    onResumeInteractive = {
                        CaptureService.resumeFromInteractive()
                        finish()
                    },
                    onFarmModeChange = { checked ->
                        RuntimeBus.update { it.copy(farmMode = checked) }
                    },
                    onSanityChange = { sanity ->
                        RuntimeBus.update { it.copy(sanityInput = sanity.coerceIn(0, 999)) }
                    },
                    onHeartbeatChange = { checked ->
                        RuntimeBus.update { it.copy(testHeartbeat = checked) }
                        CaptureService.setHeartbeat(checked)
                    },
                    onSelectClient = { client ->
                        selectClient(client)
                    },
                    onDismissClientPicker = {
                        RuntimeBus.update { it.copy(clientChoices = emptyList()) }
                    },
                    onOpenAccessibilitySettings = {
                        startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        installedClients = GameLauncher.installed(this)
    }

    /**
     * 开始除草：先探测客户端，再请求捕获授权，最后才拉起游戏。
     *
     * 顺序很关键（Android 10+ 后台启动 Activity 受限）：授权弹窗必须在除草机
     * 仍处前台时弹出；授权成功后由 CaptureService 负责拉起游戏并等它就绪。
     */
    fun startFarming() {
        val clients = GameLauncher.installed(this)
        installedClients = clients
        when {
            clients.isEmpty() -> {
                RuntimeBus.update { it.copy(message = "未检测到明日方舟客户端（官服 / B 服等），请先安装") }
            }
            clients.size == 1 -> selectClient(clients.first())
            else -> RuntimeBus.update { it.copy(clientChoices = clients) }
        }
    }

    /** 选定客户端：记录目标包名 → 请求授权（仍在前台）→ 授权后服务接管。 */
    fun selectClient(client: GameLauncher.Client) {
        pendingClient = client
        RuntimeBus.update {
            it.copy(clientChoices = emptyList(), message = "即将启动${client.label}，请授权屏幕捕获")
        }
        startProjectionFlow()
    }

    /** 发起屏幕捕获授权弹窗（MediaProjection consent）。 */
    fun startProjectionFlow() {
        val intent = getSystemService(
            android.media.projection.MediaProjectionManager::class.java,
        )?.createScreenCaptureIntent() ?: return
        requestProjection.launch(intent)
    }

    companion object {
        /** 待拉起的客户端（授权回调时传给服务）。 */
        @Volatile
        var pendingClient: GameLauncher.Client? = null
    }
}

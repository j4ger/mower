package dev.j4ger.mower

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.lifecycleScope
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.MowerCore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    private val requestProjection =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val data = result.data
            if (result.resultCode == RESULT_OK && data != null) {
                val client = pendingClient
                CaptureService.start(this, result.resultCode, data, client?.packageName)
            } else {
                RuntimeBus.update { it.copy(message = "屏幕捕获授权被拒绝") }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    ControlPanel()
                }
            }
        }
    }

    /**
     * 开始除草：先探测客户端，再请求捕获授权，最后才拉起游戏。
     *
     * 顺序很关键（Android 10+ 后台启动 Activity 受限）：授权弹窗必须在除草机
     * 仍处前台时弹出；授权成功后由 CaptureService 负责拉起游戏并等它就绪。
     */
    fun startFarming() {
        val clients = GameLauncher.installed(this)
        when {
            clients.isEmpty() -> {
                RuntimeBus.update { it.copy(message = "未检测到明日方舟（官服/B服），请先安装") }
            }
            clients.size == 1 -> selectClient(clients.first())
            else -> RuntimeBus.update { it.copy(clientChoices = clients) }
        }
    }

    /** 选定客户端：记录目标包名 → 请求授权（仍在前台）→ 授权后服务接管。 */
    fun selectClient(client: GameLauncher.Client) {
        pendingClient = client
        RuntimeBus.update {
            it.copy(clientChoices = emptyList(), message = "将启动${client.label}，请授权屏幕捕获")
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

@Composable
private fun ControlPanel() {
    val activity = LocalContext.current as? MainActivity
    val state by RuntimeBus.state.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("除草机", fontSize = 30.sp, fontWeight = FontWeight.Bold)
        Text(
            "mower-core v" + MowerCore.version,
            fontSize = 13.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        if (state.interactive) {
            Text(
                "除草机已暂停——收起面板继续工作",
                fontSize = 14.sp,
                color = MaterialTheme.colorScheme.primary,
            )
            Button(
                onClick = {
                    CaptureService.resumeFromInteractive()
                    activity?.finish()
                },
            ) {
                Text("收起并继续")
            }
        }

        StatusBlock(state)

        Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(
                checked = state.farmMode,
                onCheckedChange = { checked ->
                    RuntimeBus.update { it.copy(farmMode = checked) }
                },
                enabled = !state.capturing,
            )
            Text("刷理智模式（1-7 ×10 轮，自动导航）", fontSize = 12.sp)
        }

        if (state.farmMode && !state.capturing) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("入场理智：", fontSize = 12.sp)
                androidx.compose.material3.OutlinedTextField(
                    value = state.sanityInput.toString(),
                    onValueChange = { v ->
                        v.toIntOrNull()?.let { n ->
                            RuntimeBus.update { it.copy(sanityInput = n.coerceIn(0, 999)) }
                        }
                    },
                    singleLine = true,
                    modifier = Modifier.width(88.dp),
                )
                Text("（每轮 -6，不足自动收工）", fontSize = 11.sp)
            }
        }

        // 多客户端选择（官服/B服同时安装时）
        if (state.clientChoices.isNotEmpty()) {
            Text("检测到多个明日方舟客户端，请选择：", fontSize = 13.sp)
            state.clientChoices.forEach { client ->
                Button(onClick = { activity?.selectClient(client) }) {
                    Text("启动${client.label}")
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterHorizontally),
        ) {
            Button(
                onClick = {
                    if (state.farmMode) activity?.startFarming()
                    else activity?.startProjectionFlow()
                },
                enabled = !state.capturing,
            ) {
                Text(if (state.capturing) "除草中…" else "开始除草")
            }
            OutlinedButton(
                onClick = { CaptureService.stop(activity ?: return@OutlinedButton) },
                enabled = state.capturing,
            ) {
                Text("停止")
            }
        }

        if (!state.farmMode) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(
                    checked = state.testHeartbeat,
                    onCheckedChange = { checked ->
                        RuntimeBus.update { it.copy(testHeartbeat = checked) }
                        CaptureService.setHeartbeat(checked)
                    },
                )
                Text("测试心跳点击（静止约2.5s → 点屏幕中心）", fontSize = 12.sp)
            }
        }

        OutlinedButton(
            onClick = {
                activity?.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            },
        ) {
            Text(if (state.accessibilityReady) "无障碍通道已就绪 ✓" else "去开启无障碍服务")
        }

        Text(
            "测试指引：先到系统设置开启本应用的无障碍服务，回面板点「开始除草」并授权屏幕捕获，" +
                "勾选心跳开关后切到任意静止页面（如设置页），约 2.5 秒后应看到一次屏幕中心自动点击。",
            fontSize = 11.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun StatusBlock(state: RuntimeState) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text(state.message, fontSize = 15.sp)
        if (state.farmMode && state.farmPhase.isNotEmpty()) {
            Text(
                "阶段 ${state.farmPhase} · 第 ${state.farmRound} 轮 · 理智 ${if (state.farmSanity >= 0) state.farmSanity else "?"}",
                fontSize = 13.sp,
                color = MaterialTheme.colorScheme.primary,
            )
        }
        Text(
            when (state.border) {
                BorderMode.IDLE -> "边框：待机"
                BorderMode.MOWING -> "边框：除草中（绿·呼吸）"
                BorderMode.DETOUR -> "边框：绕行中（琥珀）"
                BorderMode.FAIL_SAFE -> "边框：被藤蔓缠住（红·常亮）"
            },
            fontSize = 12.sp,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (state.frameSize.isNotEmpty()) {
            Text(
                "帧 ${state.frameSize} · 已处理 ${state.framesProcessed} 帧 · 静止 ${state.stillFrames}",
                fontSize = 12.sp,
            )
            Text(
                "变化率 ${"%.4f".format(state.lastChangedRatio)} · 上次动作 ${state.lastAction}" +
                    if (state.tapsDispatched > 0) " · 已点击 ${state.tapsDispatched}" else "",
                fontSize = 12.sp,
            )
        }
    }
}

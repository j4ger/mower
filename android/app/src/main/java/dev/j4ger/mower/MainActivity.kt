package dev.j4ger.mower

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.PipelineDriver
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
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            MowerTheme {
                PanelRoot()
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
        // frameSize 非空才触发：授权弹窗返回时服务可能刚置 capturing，
        // 此时建流尚未完成，暂停一个不存在的帧流会留下 interactive 脏标志。
        val s = RuntimeBus.state.value
        if (s.capturing && !s.interactive && s.frameSize.isNotEmpty()) {
            CaptureService.enterInteractive()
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
        resumeGuard = true
        requestProjection.launch(intent)
    }

    companion object {
        /** 待拉起的客户端（授权回调时传给服务）。 */
        @Volatile
        var pendingClient: GameLauncher.Client? = null
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PanelRoot() {
    var tab by remember { mutableIntStateOf(0) }
    val state by dev.j4ger.mower.RuntimeBus.state.collectAsState()
    val (statusTitle, statusSub) = dev.j4ger.mower.ui.statusSummary(state)
    Scaffold(
        topBar = {
            TopAppBar(
                // 顶栏带上状态：切到调试页时也看得见"现在在做什么"（
                // 之前状态只在运行页，调试时反而只能靠猜）
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        dev.j4ger.mower.ui.StatusOrb(
                            dev.j4ger.mower.statusGlyph(state),
                            dev.j4ger.mower.ui.stateColor(state.border),
                            size = 34,
                        )
                        Column(modifier = Modifier.padding(start = 12.dp)) {
                            Text(statusTitle, fontWeight = FontWeight.Bold, fontSize = 18.sp)
                            Text(
                                "mower-core v" + PipelineDriver.coreVersion + " · " + statusSub,
                                fontSize = 11.sp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis,
                            )
                        }
                    }
                },
            )
        },
    ) { padding ->
        Surface(modifier = Modifier.fillMaxSize().padding(padding)) {
            Column(modifier = Modifier.fillMaxSize()) {
                TabRow(selectedTabIndex = tab) {
                    Tab(selected = tab == 0, onClick = { tab = 0 }, text = { Text("运行") })
                    Tab(selected = tab == 1, onClick = { tab = 1 }, text = { Text("调试") })
                }
                when (tab) {
                    0 -> RunScreen()
                    else -> DebugScreen()
                }
            }
        }
    }
}

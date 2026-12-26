package dev.j4ger.mower.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.ui.components.ClientPickerSheet
import dev.j4ger.mower.ui.components.DiagnosticsSheet
import dev.j4ger.mower.ui.components.PrimaryActionBar
import dev.j4ger.mower.ui.components.ReadinessCard
import dev.j4ger.mower.ui.components.StatusHeroCard
import dev.j4ger.mower.ui.components.TaskConfigCard
import dev.j4ger.mower.ui.icons.MowerIcons
import dev.j4ger.mower.ui.theme.MowerTheme
import dev.j4ger.mower.ui.theme.ThemePreference

/**
 * 除草机主控制面板。
 *
 * 视觉层级严格收束为三块：
 * 1. 状态主卡（当前工况、边框呼吸语义、实时进度与暂停恢复）
 * 2. 工作模式与参数卡（刷理智 / 画面观察，为后续模型交互演进留出清晰槽位）
 * 3. 环境自检卡（无障碍通道 + 游戏客户端）
 * 所有工程级遥测指标收入右上角「诊断」抽屉，保持主画面极致干净。
 */
@Composable
fun MowerScreen(
    state: RuntimeState,
    coreVersion: String,
    installedClients: List<GameLauncher.Client>,
    themePreference: ThemePreference,
    onCycleTheme: () -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onResumeInteractive: () -> Unit,
    onFarmModeChange: (Boolean) -> Unit,
    onSanityChange: (Int) -> Unit,
    onHeartbeatChange: (Boolean) -> Unit,
    onSelectClient: (GameLauncher.Client) -> Unit,
    onDismissClientPicker: () -> Unit,
    onOpenAccessibilitySettings: () -> Unit,
) {
    val colors = MowerTheme.colors
    var showDiagnostics by rememberSaveable { mutableStateOf(false) }

    Scaffold(
        modifier = Modifier
            .fillMaxSize()
            .imePadding(),
        containerColor = colors.canvas,
        topBar = {
            MowerTopBar(
                coreVersion = coreVersion,
                capturing = state.capturing,
                themePreference = themePreference,
                onCycleTheme = onCycleTheme,
                onOpenDiagnostics = { showDiagnostics = true },
            )
        },
        bottomBar = {
            PrimaryActionBar(
                state = state,
                onStart = onStart,
                onStop = onStop,
                onResumeInteractive = onResumeInteractive,
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            StatusHeroCard(
                state = state,
                onResumeInteractive = onResumeInteractive,
            )

            TaskConfigCard(
                state = state,
                onFarmModeChange = onFarmModeChange,
                onSanityChange = onSanityChange,
                onHeartbeatChange = onHeartbeatChange,
            )

            ReadinessCard(
                accessibilityReady = state.accessibilityReady,
                installedClients = installedClients,
                onOpenAccessibilitySettings = onOpenAccessibilitySettings,
            )

            Text(
                text = "全离线运行 · 识别不确定时自动停机保护 · 轻触底边把手可随时接管",
                style = MaterialTheme.typography.labelSmall,
                color = colors.textTertiary,
                textAlign = TextAlign.Center,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp, bottom = 12.dp),
            )

            Spacer(modifier = Modifier.height(4.dp))
        }
    }

    if (state.clientChoices.isNotEmpty()) {
        ClientPickerSheet(
            clients = state.clientChoices,
            onSelect = onSelectClient,
            onDismiss = onDismissClientPicker,
        )
    }

    if (showDiagnostics) {
        DiagnosticsSheet(
            state = state,
            coreVersion = coreVersion,
            onDismiss = { showDiagnostics = false },
        )
    }
}

@Composable
private fun MowerTopBar(
    coreVersion: String,
    capturing: Boolean,
    themePreference: ThemePreference,
    onCycleTheme: () -> Unit,
    onOpenDiagnostics: () -> Unit,
) {
    val colors = MowerTheme.colors

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .padding(horizontal = 20.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        // 左侧品牌标识 + 极简版本徽标
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(11.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(colors.emeraldSoft),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = MowerIcons.BrandLeaf,
                    contentDescription = "除草机",
                    tint = colors.emerald,
                    modifier = Modifier.size(20.dp),
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(1.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp),
                ) {
                    Text(
                        text = "除草机",
                        style = MaterialTheme.typography.titleLarge,
                        color = colors.textPrimary,
                    )
                    Surface(
                        shape = RoundedCornerShape(6.dp),
                        color = colors.recessed,
                    ) {
                        Text(
                            text = "v$coreVersion",
                            style = MaterialTheme.typography.labelSmall,
                            color = colors.textTertiary,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                        )
                    }
                }
                Text(
                    text = "明日方舟日常助手",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textSecondary,
                )
            }
        }

        // 右侧轻量操作：主题切换 + 诊断抽屉
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            TopBarIconButton(
                icon = when (themePreference) {
                    ThemePreference.SYSTEM -> MowerIcons.ThemeAuto
                    ThemePreference.LIGHT -> MowerIcons.Sun
                    ThemePreference.DARK -> MowerIcons.Moon
                },
                contentDescription = "切换浅色或深色主题",
                showActiveDot = false,
                onClick = onCycleTheme,
            )

            TopBarIconButton(
                icon = MowerIcons.Pulse,
                contentDescription = "打开运行诊断与遥测",
                showActiveDot = capturing,
                onClick = onOpenDiagnostics,
            )
        }
    }
}

@Composable
private fun TopBarIconButton(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    contentDescription: String,
    showActiveDot: Boolean,
    onClick: () -> Unit,
) {
    val colors = MowerTheme.colors
    Surface(
        modifier = Modifier
            .size(38.dp)
            .clip(CircleShape)
            .clickable(onClick = onClick),
        shape = CircleShape,
        color = colors.card,
        border = BorderStroke(1.dp, colors.cardBorder),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = colors.textSecondary,
                modifier = Modifier.size(18.dp),
            )
            if (showActiveDot) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(top = 7.dp, end = 7.dp)
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(colors.emerald),
                )
            }
        }
    }
}

@Preview(showBackground = true, name = "Light Idle")
@Composable
private fun MowerScreenLightPreview() {
    MowerTheme(preference = ThemePreference.LIGHT) {
        MowerScreen(
            state = RuntimeState(
                accessibilityReady = true,
                message = "放下它，它自己把今日草坪清理干净",
                sanityInput = 120,
            ),
            coreVersion = "0.1.0",
            installedClients = listOf(GameLauncher.Client("com.hypergryph.arknights", "官服")),
            themePreference = ThemePreference.LIGHT,
            onCycleTheme = {},
            onStart = {},
            onStop = {},
            onResumeInteractive = {},
            onFarmModeChange = {},
            onSanityChange = {},
            onHeartbeatChange = {},
            onSelectClient = {},
            onDismissClientPicker = {},
            onOpenAccessibilitySettings = {},
        )
    }
}

@Preview(showBackground = true, name = "Dark Running")
@Composable
private fun MowerScreenDarkRunningPreview() {
    MowerTheme(preference = ThemePreference.DARK) {
        MowerScreen(
            state = RuntimeState(
                capturing = true,
                accessibilityReady = true,
                border = BorderMode.MOWING,
                farmMode = true,
                farmPhase = "battle",
                farmRound = 4,
                farmSanity = 96,
                message = "1-7 代理指挥作战中",
            ),
            coreVersion = "0.1.0",
            installedClients = listOf(
                GameLauncher.Client("com.hypergryph.arknights", "官服"),
                GameLauncher.Client("com.hypergryph.arknights.bilibili", "B 服"),
            ),
            themePreference = ThemePreference.DARK,
            onCycleTheme = {},
            onStart = {},
            onStop = {},
            onResumeInteractive = {},
            onFarmModeChange = {},
            onSanityChange = {},
            onHeartbeatChange = {},
            onSelectClient = {},
            onDismissClientPicker = {},
            onOpenAccessibilitySettings = {},
        )
    }
}

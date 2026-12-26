package dev.j4ger.mower.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import dev.j4ger.mower.GameLauncher
import dev.j4ger.mower.ui.icons.MowerIcons
import dev.j4ger.mower.ui.theme.MowerTheme

/**
 * 运行前自检卡片：紧凑呈现无障碍通道与已安装游戏客户端，免去冗余的设置按钮堆叠。
 */
@Composable
fun ReadinessCard(
    accessibilityReady: Boolean,
    installedClients: List<GameLauncher.Client>,
    onOpenAccessibilitySettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = colors.card,
        border = BorderStroke(
            width = 1.dp,
            color = if (accessibilityReady) colors.cardBorder else colors.amber.copy(alpha = 0.35f),
        ),
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            // 第一行：无障碍服务通道（整行可点，直达系统设置）
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onOpenAccessibilitySettings)
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .clip(CircleShape)
                        .background(if (accessibilityReady) colors.emeraldSoft else colors.amberSoft),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = if (accessibilityReady) MowerIcons.ShieldCheck else MowerIcons.ShieldAlert,
                        contentDescription = null,
                        tint = if (accessibilityReady) colors.emerald else colors.amber,
                        modifier = Modifier.size(18.dp),
                    )
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    Text(
                        text = "无障碍执行通道",
                        style = MaterialTheme.typography.titleMedium,
                        color = colors.textPrimary,
                    )
                    Text(
                        text = if (accessibilityReady) {
                            "已连接 · 可注入点击与显示运行边框"
                        } else {
                            "未开启 · 点击前往系统设置启用「除草机」"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = if (accessibilityReady) colors.textSecondary else colors.amber,
                    )
                }

                if (accessibilityReady) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = colors.emeraldSoft,
                    ) {
                        Text(
                            text = "已就绪",
                            style = MaterialTheme.typography.labelSmall,
                            color = colors.emerald,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                        )
                    }
                } else {
                    Icon(
                        imageVector = MowerIcons.ChevronRight,
                        contentDescription = "前往设置",
                        tint = colors.amber,
                        modifier = Modifier.size(18.dp),
                    )
                }
            }

            HorizontalDivider(
                modifier = Modifier.padding(horizontal = 16.dp),
                thickness = 1.dp,
                color = colors.cardBorder,
            )

            // 第二行：明日方舟客户端探测状态
            val clientSummary = when (installedClients.size) {
                0 -> "未检测到已安装客户端"
                1 -> "已就绪 · ${installedClients.first().label}"
                else -> "检测到 ${installedClients.size} 个客户端（${installedClients.joinToString(" / ") { it.label }}）"
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .clip(CircleShape)
                        .background(if (installedClients.isNotEmpty()) colors.recessed else colors.slateSoft),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = MowerIcons.Gamepad,
                        contentDescription = null,
                        tint = if (installedClients.isNotEmpty()) colors.textPrimary else colors.textTertiary,
                        modifier = Modifier.size(18.dp),
                    )
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    Text(
                        text = "目标游戏",
                        style = MaterialTheme.typography.titleMedium,
                        color = colors.textPrimary,
                    )
                    Text(
                        text = clientSummary,
                        style = MaterialTheme.typography.bodySmall,
                        color = if (installedClients.isNotEmpty()) colors.textSecondary else colors.textTertiary,
                    )
                }

                if (installedClients.isNotEmpty()) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = colors.recessed,
                    ) {
                        Text(
                            text = if (installedClients.size == 1) installedClients.first().label else "启动时选择",
                            style = MaterialTheme.typography.labelSmall,
                            color = colors.textSecondary,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                        )
                    }
                }
            }
        }
    }
}

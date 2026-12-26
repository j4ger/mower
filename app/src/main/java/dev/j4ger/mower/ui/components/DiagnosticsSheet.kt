package dev.j4ger.mower.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.ui.theme.MowerTheme

/**
 * 诊断与帧流遥测抽屉：将开发期观测指标从主界面请出，需要排查链路时一触即达。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DiagnosticsSheet(
    state: RuntimeState,
    coreVersion: String,
    onDismiss: () -> Unit,
) {
    val colors = MowerTheme.colors
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = colors.card,
        contentColor = colors.textPrimary,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 26.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "运行诊断与遥测",
                        style = MaterialTheme.typography.titleLarge,
                        color = colors.textPrimary,
                    )
                    Text(
                        text = "mower-core v$coreVersion · 实时捕获与输入管线",
                        style = MaterialTheme.typography.bodySmall,
                        color = colors.textSecondary,
                    )
                }

                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = if (state.capturing) colors.emeraldSoft else colors.recessed,
                ) {
                    Text(
                        text = if (state.capturing) "采集中" else "空闲",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (state.capturing) colors.emerald else colors.textSecondary,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                }
            }

            // 2×3 遥测指标矩阵
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MetricTile(
                        label = "捕获分辨率",
                        value = state.frameSize.ifBlank { "—" },
                        modifier = Modifier.weight(1f),
                    )
                    MetricTile(
                        label = "已处理帧",
                        value = state.framesProcessed.toString(),
                        modifier = Modifier.weight(1f),
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MetricTile(
                        label = "连续静止帧",
                        value = state.stillFrames.toString(),
                        modifier = Modifier.weight(1f),
                    )
                    MetricTile(
                        label = "帧变化率",
                        value = if (state.lastChangedRatio >= 0f) {
                            "%.4f".format(state.lastChangedRatio)
                        } else {
                            "—"
                        },
                        modifier = Modifier.weight(1f),
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    MetricTile(
                        label = "最近动作",
                        value = state.lastAction,
                        modifier = Modifier.weight(1f),
                    )
                    MetricTile(
                        label = "累计派发点击",
                        value = state.tapsDispatched.toString(),
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            // 边框 & 交互说明卡
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = colors.recessed,
                border = BorderStroke(1.dp, colors.cardBorder),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    val borderDesc = when (state.border) {
                        BorderMode.IDLE -> "待机（隐藏）"
                        BorderMode.MOWING -> "除草中（绿·呼吸）"
                        BorderMode.DETOUR -> "绕行恢复（琥珀）"
                        BorderMode.FAIL_SAFE -> "停机警戒（红·常亮）"
                    }
                    Text(
                        text = "边框通道：$borderDesc",
                        style = MaterialTheme.typography.labelLarge,
                        color = colors.textPrimary,
                    )
                    Text(
                        text = "运行期间点击屏幕底边中央把手，即可立即关断帧流并展开本面板；收起面板或 10 分钟无操作后将重同步恢复。",
                        style = MaterialTheme.typography.bodySmall,
                        color = colors.textSecondary,
                    )
                }
            }
        }
    }
}

@Composable
private fun MetricTile(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(14.dp),
        color = colors.recessed,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = colors.textTertiary,
            )
            Text(
                text = value,
                style = MaterialTheme.typography.titleMedium.copy(
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.SemiBold,
                    fontFeatureSettings = "tnum",
                ),
                color = colors.textPrimary,
                maxLines = 1,
            )
        }
    }
}

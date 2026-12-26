package dev.j4ger.mower.ui.components

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.j4ger.mower.RuntimeState
import dev.j4ger.mower.ui.icons.MowerIcons
import dev.j4ger.mower.ui.theme.MowerTheme

private enum class DockMode { IDLE, RUNNING, PAUSED }

/**
 * 底部固定主操作栏：单手拇指舒适区，根据待机 / 运行 / 暂停三态平滑切换主操作。
 */
@Composable
fun PrimaryActionBar(
    state: RuntimeState,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onResumeInteractive: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MowerTheme.colors
    val dockMode = when {
        state.capturing && state.interactive -> DockMode.PAUSED
        state.capturing -> DockMode.RUNNING
        else -> DockMode.IDLE
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        color = colors.canvas,
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            HorizontalDivider(thickness = 1.dp, color = colors.cardBorder.copy(alpha = 0.7f))

            AnimatedContent(
                targetState = dockMode,
                transitionSpec = { fadeIn(tween(200)) togetherWith fadeOut(tween(150)) },
                label = "primaryDock",
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 14.dp),
            ) { mode ->
                when (mode) {
                    DockMode.IDLE -> {
                        Button(
                            onClick = onStart,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(54.dp),
                            shape = RoundedCornerShape(16.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = colors.emerald,
                                contentColor = colors.onEmerald,
                            ),
                            elevation = ButtonDefaults.buttonElevation(
                                defaultElevation = 0.dp,
                                pressedElevation = 0.dp,
                            ),
                        ) {
                            Icon(
                                imageVector = MowerIcons.Play,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp),
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(
                                text = if (state.farmMode) "开始除草" else "开始画面观察",
                                style = MaterialTheme.typography.titleMedium,
                            )
                        }
                    }

                    DockMode.RUNNING -> {
                        Button(
                            onClick = onStop,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(54.dp),
                            shape = RoundedCornerShape(16.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = colors.coralSoft,
                                contentColor = colors.coral,
                            ),
                            border = BorderStroke(1.dp, colors.coral.copy(alpha = 0.30f)),
                            elevation = ButtonDefaults.buttonElevation(
                                defaultElevation = 0.dp,
                                pressedElevation = 0.dp,
                            ),
                        ) {
                            Icon(
                                imageVector = MowerIcons.Stop,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(
                                text = "停止除草",
                                style = MaterialTheme.typography.titleMedium,
                            )
                        }
                    }

                    DockMode.PAUSED -> {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            OutlinedButton(
                                onClick = onStop,
                                modifier = Modifier
                                    .weight(0.38f)
                                    .height(54.dp),
                                shape = RoundedCornerShape(16.dp),
                                border = BorderStroke(1.dp, colors.coral.copy(alpha = 0.35f)),
                                colors = ButtonDefaults.outlinedButtonColors(
                                    containerColor = colors.coralSoft.copy(alpha = 0.55f),
                                    contentColor = colors.coral,
                                ),
                                contentPadding = PaddingValues(horizontal = 12.dp),
                            ) {
                                Icon(
                                    imageVector = MowerIcons.Stop,
                                    contentDescription = null,
                                    modifier = Modifier.size(15.dp),
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text("停止", style = MaterialTheme.typography.labelLarge)
                            }

                            Button(
                                onClick = onResumeInteractive,
                                modifier = Modifier
                                    .weight(0.62f)
                                    .height(54.dp),
                                shape = RoundedCornerShape(16.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = colors.emerald,
                                    contentColor = colors.onEmerald,
                                ),
                                elevation = ButtonDefaults.buttonElevation(
                                    defaultElevation = 0.dp,
                                    pressedElevation = 0.dp,
                                ),
                            ) {
                                Icon(
                                    imageVector = MowerIcons.Play,
                                    contentDescription = null,
                                    modifier = Modifier.size(17.dp),
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text("收起并继续", style = MaterialTheme.typography.titleMedium)
                            }
                        }
                    }
                }
            }
        }
    }
}

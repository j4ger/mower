package dev.j4ger.mower.input

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.capture.CaptureService

/**
 * 调试控制通道（宿主机 CLI ↔ App）。
 *
 * 真机调试期用 adb 直接驱动 App，避免截图+模拟点击的低效路径。
 * 用法：
 *   adb shell am broadcast -a dev.j4ger.mower.CTRL --es cmd farm_on
 *   adb shell am broadcast -a dev.j4ger.mower.CTRL --es cmd farm_off
 *   adb shell am broadcast -a dev.j4ger.mower.CTRL --es cmd sanity --ei value 171
 *   adb shell am broadcast -a dev.j4ger.mower.CTRL --es cmd status
 */
class ControlReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val cmd = intent.getStringExtra("cmd") ?: return
        Log.i(TAG, "ctrl: $cmd")
        when (cmd) {
            "farm_on" -> {
                RuntimeBus.update { it.copy(farmMode = true, message = "刷理智模式已开启") }
            }
            "farm_off" -> {
                RuntimeBus.update { it.copy(farmMode = false, message = "刷理智模式已关闭") }
            }
            "sanity" -> {
                val v = intent.getIntExtra("value", 30)
                RuntimeBus.update { it.copy(sanityInput = v) }
            }
            "status" -> {
                val s = RuntimeBus.state.value
                Log.i(
                    TAG,
                    "status: capturing=${s.capturing} farm=${s.farmMode} sanity=${s.farmSanity} " +
                        "phase=${s.farmPhase} round=${s.farmRound} msg=${s.message}",
                )
            }
            "ping" -> {
                val svc = dev.j4ger.mower.accessibility.MowerAccessibilityService.instance
                Log.i(TAG, "ping: instance=${svc != null}")
                if (svc != null) {
                    Log.i(TAG, "ping: probeBack=${svc.probeBack()}")
                }
            }
            "stop" -> CaptureService.stop(context)
        }
    }

    companion object {
        private const val TAG = "Mower"
        const val ACTION_CTRL = "dev.j4ger.mower.CTRL"
    }
}

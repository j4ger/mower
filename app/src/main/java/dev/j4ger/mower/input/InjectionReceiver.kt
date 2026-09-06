package dev.j4ger.mower.input

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import dev.j4ger.mower.accessibility.MowerAccessibilityService

/**
 * 调试注入通道：adb 广播 → 无障碍手势注入。
 * 这是 M1 采集期的临时驾驶通道；生产端动作统一走 CaptureService 的 Action 派发，
 * 本 Receiver 仅调试构建启用。
 * 用法: adb shell am broadcast -a dev.j4ger.mower.TAP --ei x 100 --ei y 200
 */
class InjectionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val service = MowerAccessibilityService.instance
        if (service == null) {
            Log.w(TAG, "injection dropped: accessibility not connected")
            return
        }
        when (intent.action) {
            ACTION_TAP -> {
                val x = intent.getIntExtra("x", -1)
                val y = intent.getIntExtra("y", -1)
                if (x < 0 || y < 0) return
                Log.i(TAG, "broadcast tap($x,$y)")
                service.tapNow(x, y)
            }
        }
    }

    companion object {
        private const val TAG = "Mower"
        const val ACTION_TAP = "dev.j4ger.mower.TAP"
    }
}

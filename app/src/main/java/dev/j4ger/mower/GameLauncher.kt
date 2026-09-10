package dev.j4ger.mower

import android.content.Context
import android.content.Intent
import dev.j4ger.mower.accessibility.MowerAccessibilityService

/**
 * 方舟客户端探测与拉起（plan §3.1 契约：运行期间保持游戏前台可见）。
 *
 * 官服/b服/国际服包名不同，App 启动时探测已安装项：
 * 仅一个 → 直接拉起；多个 → 让用户选（见 MainActivity）。
 */
object GameLauncher {

    data class Client(val packageName: String, val label: String)

    /** 已知客户端：按优先级排列（国服优先）。 */
    val KNOWN_CLIENTS = listOf(
        Client("com.hypergryph.arknights", "官服"),
        Client("com.hypergryph.arknights.bilibili", "B 服"),
        Client("com.YoStarEN.Arknights", "国际服 EN"),
        Client("com.YoStarJP.Arknights", "日服"),
        Client("com.hypergryph.arknights.korean", "韩服"),
    )

    /** 设备上已安装的方舟客户端（按 KNOWN_CLIENTS 顺序）。 */
    fun installed(context: Context): List<Client> {
        val pm = context.packageManager
        return KNOWN_CLIENTS.filter { client ->
            runCatching { pm.getPackageInfo(client.packageName, 0); true }.getOrDefault(false)
        }
    }

    /** 拉起游戏主 Activity（等价于桌面点图标）。 */
    fun launch(context: Context, packageName: String): Boolean {
        val intent = context.packageManager.getLaunchIntentForPackage(packageName) ?: return false
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED)
        return runCatching {
            context.startActivity(intent)
            true
        }.getOrDefault(false)
    }

    /**
     * 游戏是否已在前台。优先用无障碍事件记录的包名，事件缺失时主动探测活动窗口
     * （服务重连/事件丢失会让事件路径长期为 false，导致建流白等到超时）。
     */
    fun isForeground(packageName: String): Boolean {
        if (MowerAccessibilityService.currentPackage == packageName) return true
        return MowerAccessibilityService.instance?.probeForegroundPackage() == packageName
    }

    /** 轮询等待游戏进入前台（最多 timeoutMs）。 */
    fun awaitForeground(packageName: String, timeoutMs: Long = 20_000): Boolean {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            if (isForeground(packageName)) return true
            Thread.sleep(300)
        }
        return isForeground(packageName)
    }
}

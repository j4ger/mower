package dev.j4ger.mower.input

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.util.Log
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.MowerPrefs
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.WorkMode
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.capture.CaptureService
import dev.j4ger.mower.core.CombatGameDataCatalog
import dev.j4ger.mower.core.CombatModelStore
import java.util.Locale

/**
 * 调试控制通道（宿主机 CLI ↔ App，mowerctl.sh 的机内落点）。
 *
 * 真机调试期用 adb 直接驱动 App，避免截图+模拟点击的低效路径。
 * 回复统一打 logcat（tag=Mower，前缀 status:/screen:/events:），
 * CLI 侧 broadcast 完成后 grep 取末行。
 *
 * 用法（am broadcast --es cmd <命令>，参数用 --ei）：
 *   status                      状态快照（阶段/轮数/理智/识别屏/作战 HUD/帧数/停机原因）
 *   screen                      当前识别屏 + 最近一次决策
 *   events [--ei value n]       机内事件流水（调试页同源），默认 20 条
 *   farm_on / farm_off          切换刷理智模式（下次启动生效）
 *   shadow_on / shadow_off      开关影子模式（热更新免重载 ONNX）
 *   combat_on / combat_off      切换实时作战 AI / 常规日常模式
 *   combat_dry_run              作战切回只读预演（立即取消在途手势）
 *   combat_takeover             作战切入主动接管（无模型/演示时安全拒绝）
 *   combat_ghost_on / off       开关战术幽灵覆层
 *   combat_demo                 启用内置 Rust DemoHeuristic 演示后端
 *   combat_reload               重新探测本地 ONNX 模型目录并热同步作战会话
 *   combat_stage --es stage 1-7 切换实时作战关卡地形预设（如 1-7/0-1/CE-6/LS-6）
 *   sanity --ei value 171       入场理智
 *   rounds --ei value 3         最大轮数
 *   pause / resume              INTERACTIVE 暂停 / 恢复（帧流关断/挂回）
 *   dump                        转储下一帧 PNG（路径见 events）
 *   reload                      热更新日常计划（免重加载 ONNX）
 *   tap --ei x --ei y           立即注入点击（无随机延迟）
 *   swipe --ei x0 y0 x1 y1 ms   注入滑动
 *   back                        系统返回键
 *   ping                        无障碍真实可用性探测（probeBack）
 *   stop                        停止捕获服务
 */
class ControlReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val cmd = intent.getStringExtra("cmd") ?: return
        // 冷进程广播进入时先从磁盘加载持久化配置，避免用默认 RuntimeState 覆盖用户配置
        MowerPrefs.ensureLoaded(context)
        Log.i(TAG, "ctrl: $cmd")
        val s = RuntimeBus.state.value
        when (cmd) {
            "farm_on" -> RuntimeBus.update { it.copy(farmMode = true, message = "刷理智模式已开启") }
            "farm_off" -> RuntimeBus.update { it.copy(farmMode = false, message = "刷理智模式已关闭") }
            "shadow_on" -> {
                RuntimeBus.update { it.copy(uiShadowMode = true, message = "影子模式已开启（只识别不点屏）") }
                CaptureService.reloadFarm()
            }
            "shadow_off" -> {
                RuntimeBus.update { it.copy(uiShadowMode = false, message = "影子模式已关闭（恢复自动执行）") }
                CaptureService.reloadFarm()
            }
            "combat_on" -> {
                RuntimeBus.update { it.copy(workMode = WorkMode.COMBAT_AI, message = "已切换至实时作战 AI 模式") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：切换工作模式 → COMBAT_AI")
            }
            "combat_off" -> {
                MowerAccessibilityService.instance?.cancelPendingGestures()
                RuntimeBus.update { it.copy(workMode = WorkMode.DAILY, message = "已切回常规日常模式") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：切换工作模式 → DAILY")
            }
            "combat_dry_run" -> {
                MowerAccessibilityService.instance?.cancelPendingGestures()
                RuntimeBus.update { it.copy(combatExecMode = CombatExecMode.DRY_RUN, message = "作战已切至只读预演") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：作战执行档位 → DRY_RUN")
            }
            "combat_takeover" -> {
                if (s.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                    Log.w(TAG, "combat_takeover rejected: model status is NOT_IMPORTED")
                    RuntimeBus.log("CLI：拒绝切入接管（尚未导入模型或启用演示后端）")
                } else {
                    RuntimeBus.update { it.copy(combatExecMode = CombatExecMode.TAKEOVER, message = "作战已切至主动接管") }
                    MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                    CaptureService.syncCombatMode()
                    RuntimeBus.log("CLI：作战执行档位 → TAKEOVER")
                }
            }
            "combat_ghost_on" -> {
                RuntimeBus.update { it.copy(combatGhostOverlay = true) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                RuntimeBus.log("CLI：开启战术幽灵覆层")
            }
            "combat_ghost_off" -> {
                RuntimeBus.update { it.copy(combatGhostOverlay = false) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                RuntimeBus.log("CLI：关闭战术幽灵覆层")
            }
            "combat_demo" -> {
                CombatModelStore.enableDemoMode(context)
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：启用演示后端（DemoHeuristic）")
            }
            "combat_reload" -> {
                val probe = CombatModelStore.probe(context)
                RuntimeBus.update { cur ->
                    val nextExec = if (probe.status == CombatModelStatus.NOT_IMPORTED) {
                        CombatExecMode.DRY_RUN
                    } else {
                        cur.combatExecMode
                    }
                    cur.copy(
                        combatModelStatus = probe.status,
                        combatModelInfo = probe.summary,
                        combatExecMode = nextExec,
                        message = "已重载作战模型探测：${probe.summary}",
                    )
                }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：重载作战模型 → ${probe.status} (${probe.summary})")
            }
            "combat_stage" -> {
                val stage = (intent.getStringExtra("stage") ?: "").trim().uppercase(Locale.US).ifBlank { "1-7" }
                RuntimeBus.update { it.copy(targetStage = stage, message = "作战关卡已切换：$stage") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.setCombatStage(stage)
                RuntimeBus.log("CLI：切换作战关卡预设 → $stage")
            }
            "combat_diag" -> {
                Log.i(TAG, "combat_diag: ${CaptureService.combatDiagSnapshot()}")
            }
            "combat_reload_catalog" -> {
                CombatGameDataCatalog.invalidateCache()
                val curStage = RuntimeBus.state.value.targetStage.ifBlank { "1-7" }
                CaptureService.setCombatStage(curStage)
                Log.i(TAG, "combat_reload_catalog: cache cleared, reloaded stage=$curStage")
                RuntimeBus.log("CLI：已重载离线干员/关卡字典")
            }
            "start_capture" -> {
                val isDebuggable = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
                if (!isDebuggable) return
                val pkg = intent.getStringExtra("pkg")
                val launch = Intent(context, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                    putExtra(MainActivity.EXTRA_DEBUG_AUTO_START, true)
                    if (!pkg.isNullOrBlank()) putExtra(MainActivity.EXTRA_DEBUG_GAME_PKG, pkg)
                }
                context.startActivity(launch)
                Log.i(TAG, "start_capture: triggered MainActivity auto-start (pkg=${pkg ?: "auto"})")
            }
            "sanity" -> {
                val v = intent.getIntExtra("value", 30)
                RuntimeBus.update { it.copy(sanityInput = v.coerceIn(0, 999)) }
            }
            "rounds" -> {
                val v = intent.getIntExtra("value", 10)
                RuntimeBus.update { it.copy(maxRounds = v.coerceIn(1, 99)) }
            }
            "plan" -> {
                val hasCheckin = intent.hasExtra("checkin")
                val hasRecruit = intent.hasExtra("recruit")
                val hasBase = intent.hasExtra("base")
                val hasMall = intent.hasExtra("mall")
                val hasFarm = intent.hasExtra("farm")
                val stage = intent.getStringExtra("stage")
                RuntimeBus.update { cur ->
                    cur.copy(
                        enableCheckinMissions = if (hasCheckin) intent.getBooleanExtra("checkin", cur.enableCheckinMissions) else cur.enableCheckinMissions,
                        enableRecruit = if (hasRecruit) intent.getBooleanExtra("recruit", cur.enableRecruit) else cur.enableRecruit,
                        enableBase = if (hasBase) intent.getBooleanExtra("base", cur.enableBase) else cur.enableBase,
                        enableCreditMall = if (hasMall) intent.getBooleanExtra("mall", cur.enableCreditMall) else cur.enableCreditMall,
                        enableFarmSanity = if (hasFarm) intent.getBooleanExtra("farm", cur.enableFarmSanity) else cur.enableFarmSanity,
                        targetStage = stage ?: cur.targetStage,
                    )
                }
                CaptureService.reloadFarm()
            }
            "status" -> {
                val hudSuffix = if (s.workMode == WorkMode.COMBAT_AI) {
                    val h = RuntimeBus.combatHud.value
                    val confPct = (h.confidence.coerceIn(0f, 1f) * 100f).toInt()
                    String.format(
                        Locale.US,
                        " hud=%s@%d%%(%.1ffps,%.0fms,T%d,dry=%s)",
                        h.badgeText.ifBlank { "-" }.replace(' ', '_'),
                        confPct,
                        h.fps,
                        h.latencyMs,
                        h.trialIdx,
                        h.dryRun,
                    )
                } else {
                    ""
                }
                Log.i(
                    TAG,
                    "status: capturing=${s.capturing} mode=${s.workMode} combatExec=${s.combatExecMode} " +
                        "combatModel=${s.combatModelStatus} ghost=${s.combatGhostOverlay} " +
                        "farm=${s.farmMode} available=${s.farmAvailable} " +
                        "backend=${s.assetSummary.ifEmpty { "-" }} task=${s.activeTaskLabel.ifEmpty { "-" }}(${s.taskIndex + 1}/${s.taskTotal}) " +
                        "phase=${s.farmPhase} round=${s.farmRound}/${s.maxRounds} sanity=${s.farmSanity} " +
                        "screen=${s.lastScreen ?: "UNKNOWN"} attentions=${s.attentions.size} interactive=${s.interactive} " +
                        "hidden=${s.targetHidden} frames=${s.framesProcessed} taps=${s.tapsDispatched} " +
                        "gesture=${s.lastGestureStatus}$hudSuffix stop=${s.stopReason ?: "-"} msg=${s.message}",
                )
            }
            "screen" -> Log.i(
                TAG,
                "screen: id=${s.lastScreen ?: "UNKNOWN"} phase=${s.farmPhase} " +
                    "farmRound=${s.farmRound} sanity=${s.farmSanity} lastDump=${s.lastDumpPath}",
            )
            "events" -> {
                val n = intent.getIntExtra("value", 20).coerceIn(1, RuntimeBus.MAX_EVENTS)
                if (s.events.isEmpty()) {
                    Log.i(TAG, "events: <empty>")
                } else {
                    s.events.takeLast(n).forEach { Log.i(TAG, "events: ${it.text}") }
                }
            }
            "ping" -> {
                val svc = MowerAccessibilityService.instance
                Log.i(TAG, "ping: instance=${svc != null} capturing=${s.capturing}")
                if (svc != null) {
                    Log.i(TAG, "ping: probeBack=${svc.probeBack()}")
                }
            }
            "pause" -> CaptureService.enterInteractive()
            "resume" -> CaptureService.resumeFromInteractive()
            "dump" -> {
                if (!CaptureService.dumpNextFrame()) Log.w(TAG, "dump: capture service not running")
            }
            "reload" -> {
                // 热更新日常计划（不重加载 ONNX Session）
                if (!CaptureService.reloadFarm()) Log.w(TAG, "reload: pipeline not running")
            }
            "tap" -> {
                val x = intent.getIntExtra("x", -1)
                val y = intent.getIntExtra("y", -1)
                if (x >= 0 && y >= 0) MowerAccessibilityService.instance?.tapNow(x, y)
                else Log.w(TAG, "tap: missing x/y")
            }
            "swipe" -> {
                val svc = MowerAccessibilityService.instance
                if (svc != null) {
                    svc.swipe(
                        intent.getIntExtra("x0", 0), intent.getIntExtra("y0", 0),
                        intent.getIntExtra("x1", 0), intent.getIntExtra("y1", 0),
                        intent.getIntExtra("ms", 300).toUInt(),
                    )
                } else Log.w(TAG, "swipe: accessibility not connected")
            }
            "back" -> MowerAccessibilityService.instance?.globalBack()
            "stop" -> CaptureService.stop(context)
            else -> Log.w(TAG, "ctrl: unknown cmd $cmd")
        }
    }

    companion object {
        private const val TAG = "Mower"
        const val ACTION_CTRL = "dev.j4ger.mower.CTRL"
    }
}

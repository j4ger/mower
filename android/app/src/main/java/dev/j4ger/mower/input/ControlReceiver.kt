package dev.j4ger.mower.input

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.util.Log
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatModelStatus
import dev.j4ger.mower.GameLauncher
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
 * 调试控制通道（宿主机 CLI ↔ App，仅注册于 `android/app/src/debug/AndroidManifest.xml`）。
 *
 * 为什么采用有序广播同步回传（`setResultCode` + `setResultData`）并保留 `logcat` 兼容：
 * - `adb shell am broadcast` 原生打印 `Broadcast completed: result=..., data="..."`，
 *   CLI 直接解析单行同步结果即可零 `sleep`、零 `logcat -c` 竞态地获知命令成功与返回值；
 * - 需等待子线程结果的 `ping`（无障碍 `probeBack`）与 `dump --ez sync true` 使用 `goAsync()`
 *   在轻量后台线程回填结果，绝不阻塞主线程 Looper。
 */
class ControlReceiver : BroadcastReceiver() {

    private fun reply(ok: Boolean, data: String) {
        resultCode = if (ok) Activity.RESULT_OK else RESULT_ERR
        resultData = sanitizeSingleLine(data)
    }

    override fun onReceive(context: Context, intent: Intent) {
        val cmd = intent.getStringExtra("cmd")
        if (cmd.isNullOrBlank()) {
            reply(false, "err:missing_cmd")
            return
        }
        // 冷进程广播进入时先从磁盘加载持久化配置，避免用默认 RuntimeState 覆盖用户配置
        MowerPrefs.ensureLoaded(context)
        Log.i(TAG, "ctrl: $cmd")
        val s = RuntimeBus.state.value
        when (cmd) {
            "farm_on" -> {
                RuntimeBus.update { it.copy(farmMode = true, message = "刷理智模式已开启") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                reply(true, "ok:farm_on")
            }
            "farm_off" -> {
                RuntimeBus.update { it.copy(farmMode = false, message = "刷理智模式已关闭") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                reply(true, "ok:farm_off")
            }
            "shadow_on" -> {
                RuntimeBus.update { it.copy(uiShadowMode = true, message = "影子模式已开启（只识别不点屏）") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.reloadFarm()
                reply(true, "ok:shadow_on")
            }
            "shadow_off" -> {
                RuntimeBus.update { it.copy(uiShadowMode = false, message = "影子模式已关闭（恢复自动执行）") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.reloadFarm()
                reply(true, "ok:shadow_off")
            }
            "combat_on" -> {
                RuntimeBus.update { it.copy(workMode = WorkMode.COMBAT_AI, message = "已切换至实时作战 AI 模式") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：切换工作模式 → COMBAT_AI")
                reply(true, "ok:workMode=COMBAT_AI")
            }
            "combat_off" -> {
                MowerAccessibilityService.instance?.cancelPendingGestures("cli_combat_off")
                RuntimeBus.update { it.copy(workMode = WorkMode.DAILY, message = "已切回常规日常模式") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：切换工作模式 → DAILY")
                reply(true, "ok:workMode=DAILY")
            }
            "combat_dry_run" -> {
                MowerAccessibilityService.instance?.cancelPendingGestures("cli_combat_dry_run")
                RuntimeBus.update { it.copy(combatExecMode = CombatExecMode.DRY_RUN, message = "作战已切至只读预演") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：作战执行档位 → DRY_RUN")
                reply(true, "ok:combatExec=DRY_RUN")
            }
            "combat_takeover" -> {
                if (s.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                    Log.w(TAG, "combat_takeover rejected: model status is NOT_IMPORTED")
                    RuntimeBus.log("CLI：拒绝切入接管（尚未导入模型或启用演示后端）")
                    reply(false, "err:model_not_imported")
                } else {
                    RuntimeBus.update { it.copy(combatExecMode = CombatExecMode.TAKEOVER, message = "作战已切至主动接管") }
                    MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                    CaptureService.syncCombatMode()
                    RuntimeBus.log("CLI：作战执行档位 → TAKEOVER")
                    reply(true, "ok:combatExec=TAKEOVER")
                }
            }
            "set_mode" -> {
                val mode = (intent.getStringExtra("mode") ?: "").trim().lowercase(Locale.US)
                when (mode) {
                    "daily" -> {
                        MowerAccessibilityService.instance?.cancelPendingGestures("cli_set_mode_daily")
                        RuntimeBus.update { it.copy(workMode = WorkMode.DAILY, message = "已切回常规日常模式") }
                        MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                        CaptureService.syncCombatMode()
                        RuntimeBus.log("CLI：set_mode → daily")
                        reply(true, "ok:mode=daily")
                    }
                    "combat_dry", "dry" -> {
                        MowerAccessibilityService.instance?.cancelPendingGestures("cli_set_mode_dry")
                        RuntimeBus.update {
                            it.copy(
                                workMode = WorkMode.COMBAT_AI,
                                combatExecMode = CombatExecMode.DRY_RUN,
                                message = "已切至实时作战只读预演",
                            )
                        }
                        MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                        CaptureService.syncCombatMode()
                        RuntimeBus.log("CLI：set_mode → combat_dry")
                        reply(true, "ok:mode=combat_dry")
                    }
                    "combat_takeover", "takeover" -> {
                        if (s.combatModelStatus == CombatModelStatus.NOT_IMPORTED) {
                            Log.w(TAG, "set_mode combat_takeover rejected: NOT_IMPORTED")
                            reply(false, "err:model_not_imported")
                        } else {
                            RuntimeBus.update {
                                it.copy(
                                    workMode = WorkMode.COMBAT_AI,
                                    combatExecMode = CombatExecMode.TAKEOVER,
                                    message = "已切至实时作战主动接管",
                                )
                            }
                            MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                            CaptureService.syncCombatMode()
                            RuntimeBus.log("CLI：set_mode → combat_takeover")
                            reply(true, "ok:mode=combat_takeover")
                        }
                    }
                    else -> reply(false, "err:invalid_mode:$mode")
                }
            }
            "combat_config" -> {
                val hasRetry = intent.hasExtra("retry_mem")
                val hasGrid = intent.hasExtra("grid")
                val hasLogDry = intent.hasExtra("log_dry")
                val hasTouchInt = intent.hasExtra("touch_interrupt")
                val hasGhost = intent.hasExtra("ghost")
                RuntimeBus.update { cur ->
                    cur.copy(
                        combatRetryMemory = if (hasRetry) intent.getBooleanExtra("retry_mem", cur.combatRetryMemory) else cur.combatRetryMemory,
                        combatShowGrid = if (hasGrid) intent.getBooleanExtra("grid", cur.combatShowGrid) else cur.combatShowGrid,
                        combatLogDryRunGestures = if (hasLogDry) intent.getBooleanExtra("log_dry", cur.combatLogDryRunGestures) else cur.combatLogDryRunGestures,
                        combatInterruptOnTouch = if (hasTouchInt) intent.getBooleanExtra("touch_interrupt", cur.combatInterruptOnTouch) else cur.combatInterruptOnTouch,
                        combatGhostOverlay = if (hasGhost) intent.getBooleanExtra("ghost", cur.combatGhostOverlay) else cur.combatGhostOverlay,
                    )
                }
                val ns = RuntimeBus.state.value
                MowerPrefs.saveConfig(context, ns)
                CaptureService.syncCombatMode()
                val summary = "ok:retry_mem=${ns.combatRetryMemory} grid=${ns.combatShowGrid} " +
                    "log_dry=${ns.combatLogDryRunGestures} touch_interrupt=${ns.combatInterruptOnTouch} ghost=${ns.combatGhostOverlay}"
                RuntimeBus.log("CLI：combat_config → $summary")
                reply(true, summary)
            }
            "combat_ghost_on" -> {
                RuntimeBus.update { it.copy(combatGhostOverlay = true) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                RuntimeBus.log("CLI：开启战术幽灵覆层")
                reply(true, "ok:ghost=true")
            }
            "combat_ghost_off" -> {
                RuntimeBus.update { it.copy(combatGhostOverlay = false) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                RuntimeBus.log("CLI：关闭战术幽灵覆层")
                reply(true, "ok:ghost=false")
            }
            "combat_demo" -> {
                CombatModelStore.enableDemoMode(context)
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.syncCombatMode()
                RuntimeBus.log("CLI：启用演示后端（DemoHeuristic）")
                reply(true, "ok:combatModel=DEMO_MOCK")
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
                reply(true, "ok:${probe.status} (${probe.summary})")
            }
            "combat_stage" -> {
                val stage = (intent.getStringExtra("stage") ?: "").trim().uppercase(Locale.US).ifBlank { "1-7" }
                RuntimeBus.update { it.copy(targetStage = stage, message = "作战关卡已切换：$stage") }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.setCombatStage(stage)
                RuntimeBus.log("CLI：切换作战关卡预设 → $stage")
                reply(true, "ok:stage=$stage")
            }
            "combat_diag" -> {
                val snap = CaptureService.combatDiagSnapshot()
                Log.i(TAG, "combat_diag: $snap")
                reply(true, snap)
            }
            "combat_reload_catalog" -> {
                CombatGameDataCatalog.invalidateCache()
                val curStage = RuntimeBus.state.value.targetStage.ifBlank { "1-7" }
                CaptureService.setCombatStage(curStage)
                Log.i(TAG, "combat_reload_catalog: cache cleared, reloaded stage=$curStage")
                RuntimeBus.log("CLI：已重载离线干员/关卡字典")
                reply(true, "ok:catalog_reloaded stage=$curStage")
            }
            "start_capture" -> {
                val isDebuggable = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
                if (!isDebuggable) {
                    reply(false, "err:not_debuggable")
                    return
                }
                val force = intent.getBooleanExtra("force", false)
                // 幂等保护：已处于正常捕获态且非 force 时不再拉起 MainActivity，避免触发 onResume -> enterInteractive() 误暂停
                if (s.capturing && s.stopHint == null && !force) {
                    if (s.interactive) {
                        CaptureService.resumeFromInteractive()
                    }
                    Log.i(TAG, "start_capture: already capturing (resumed=${s.interactive})")
                    reply(true, "ok:already_capturing")
                    return
                }
                val pkg = intent.getStringExtra("pkg")
                val launch = Intent(context, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                    putExtra(MainActivity.EXTRA_DEBUG_AUTO_START, true)
                    if (!pkg.isNullOrBlank()) putExtra(MainActivity.EXTRA_DEBUG_GAME_PKG, pkg)
                }
                context.startActivity(launch)
                Log.i(TAG, "start_capture: triggered MainActivity auto-start (pkg=${pkg ?: "auto"})")
                reply(true, "ok:triggered pkg=${pkg ?: "auto"}")
            }
            "launch_game" -> {
                val requestedPkg = intent.getStringExtra("pkg")?.trim()?.takeIf { it.isNotEmpty() }
                val targetPkg = requestedPkg ?: GameLauncher.installed(context).firstOrNull()?.packageName
                if (targetPkg == null) {
                    reply(false, "err:no_game_installed")
                } else {
                    val ok = GameLauncher.launch(context, targetPkg)
                    Log.i(TAG, "launch_game: pkg=$targetPkg ok=$ok")
                    reply(ok, if (ok) "ok:launched=$targetPkg" else "err:launch_failed:$targetPkg")
                }
            }
            "resync" -> {
                val resetMem = intent.getBooleanExtra("reset_memory", false)
                val ok = CaptureService.resyncAll(resetCombatMemory = resetMem)
                reply(ok, if (ok) "ok:resync reset_memory=$resetMem" else "err:capture_not_running")
            }
            "reset_trial" -> {
                val ok = CaptureService.resetCombatTrial()
                reply(ok, if (ok) "ok:reset_trial" else "err:capture_not_running")
            }
            "clear_fail_safe" -> {
                val ok = CaptureService.clearFailSafe()
                reply(ok, if (ok) "ok:fail_safe_cleared" else "err:capture_not_running")
            }
            "clear_events" -> {
                RuntimeBus.clearEvents()
                reply(true, "ok:events_cleared")
            }
            "sanity" -> {
                val v = intent.getIntExtra("value", 30).coerceIn(0, 999)
                RuntimeBus.update { it.copy(sanityInput = v) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.reloadFarm()
                reply(true, "ok:sanity=$v")
            }
            "rounds" -> {
                val v = intent.getIntExtra("value", 10).coerceIn(1, 99)
                RuntimeBus.update { it.copy(maxRounds = v) }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                CaptureService.reloadFarm()
                reply(true, "ok:rounds=$v")
            }
            "plan" -> {
                val hasCheckin = intent.hasExtra("checkin")
                val hasRecruit = intent.hasExtra("recruit")
                val hasRecruitRefresh = intent.hasExtra("recruit_refresh")
                val hasBase = intent.hasExtra("base")
                val hasMall = intent.hasExtra("mall")
                val hasFarm = intent.hasExtra("farm")
                val hasRefill = intent.hasExtra("refill")
                val hasDailyOverlay = intent.hasExtra("daily_overlay")
                val stage = intent.getStringExtra("stage")
                RuntimeBus.update { cur ->
                    cur.copy(
                        enableCheckinMissions = if (hasCheckin) intent.getBooleanExtra("checkin", cur.enableCheckinMissions) else cur.enableCheckinMissions,
                        enableRecruit = if (hasRecruit) intent.getBooleanExtra("recruit", cur.enableRecruit) else cur.enableRecruit,
                        allowRecruitRefresh = if (hasRecruitRefresh) intent.getBooleanExtra("recruit_refresh", cur.allowRecruitRefresh) else cur.allowRecruitRefresh,
                        enableBase = if (hasBase) intent.getBooleanExtra("base", cur.enableBase) else cur.enableBase,
                        enableCreditMall = if (hasMall) intent.getBooleanExtra("mall", cur.enableCreditMall) else cur.enableCreditMall,
                        enableFarmSanity = if (hasFarm) intent.getBooleanExtra("farm", cur.enableFarmSanity) else cur.enableFarmSanity,
                        allowRefill = if (hasRefill) intent.getBooleanExtra("refill", cur.allowRefill) else cur.allowRefill,
                        dailyActionOverlay = if (hasDailyOverlay) intent.getBooleanExtra("daily_overlay", cur.dailyActionOverlay) else cur.dailyActionOverlay,
                        targetStage = stage ?: cur.targetStage,
                    )
                }
                MowerPrefs.saveConfig(context, RuntimeBus.state.value)
                val reloaded = CaptureService.reloadFarm()
                reply(true, "ok:plan_updated reloaded=$reloaded")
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
                val line = "status: capturing=${s.capturing} mode=${s.workMode} combatExec=${s.combatExecMode} " +
                    "combatModel=${s.combatModelStatus} ghost=${s.combatGhostOverlay} " +
                    "farm=${s.farmMode} available=${s.farmAvailable} " +
                    "backend=${s.assetSummary.ifEmpty { "-" }} task=${s.activeTaskLabel.ifEmpty { "-" }}(${s.taskIndex + 1}/${s.taskTotal}) " +
                    "phase=${s.farmPhase} round=${s.farmRound}/${s.maxRounds} sanity=${s.farmSanity} " +
                    "screen=${s.lastScreen ?: "UNKNOWN"} attentions=${s.attentions.size} interactive=${s.interactive} " +
                    "hidden=${s.targetHidden} frames=${s.framesProcessed} taps=${s.tapsDispatched} " +
                    "gesture=${s.lastGestureStatus}$hudSuffix stop=${s.stopReason ?: "-"} msg=${s.message}"
                Log.i(TAG, line)
                reply(true, line)
            }
            "screen" -> {
                val line = "screen: id=${s.lastScreen ?: "UNKNOWN"} phase=${s.farmPhase} " +
                    "farmRound=${s.farmRound} sanity=${s.farmSanity} lastDump=${s.lastDumpPath}"
                Log.i(TAG, line)
                reply(true, line)
            }
            "events" -> {
                val n = intent.getIntExtra("value", 20).coerceIn(1, RuntimeBus.MAX_EVENTS)
                if (s.events.isEmpty()) {
                    Log.i(TAG, "events: <empty>")
                    reply(true, "<empty>")
                } else {
                    val last = s.events.takeLast(n)
                    last.forEach { Log.i(TAG, "events: ${it.text}") }
                    // 用 \\n 转义拼成单行，避免 am broadcast 截断多行 data
                    val encoded = last.joinToString("\\n") { sanitizeSingleLine(it.text) }
                    reply(true, encoded)
                }
            }
            "ping" -> {
                val svc = MowerAccessibilityService.instance
                if (svc == null) {
                    Log.i(TAG, "ping: instance=false capturing=${s.capturing}")
                    reply(false, "instance=false capturing=${s.capturing} probeBack=false")
                } else {
                    // probeBack() 会 await 注入线程最多 2s，走 goAsync() 绝不阻塞主线程
                    val pending = goAsync()
                    Thread({
                        try {
                            val probe = svc.probeBack()
                            val msg = "instance=true capturing=${s.capturing} probeBack=$probe"
                            Log.i(TAG, "ping: $msg")
                            pending.setResult(if (probe) Activity.RESULT_OK else RESULT_ERR, sanitizeSingleLine(msg), null)
                        } catch (e: Throwable) {
                            pending.setResult(RESULT_ERR, sanitizeSingleLine("err:${e.message}"), null)
                        } finally {
                            pending.finish()
                        }
                    }, "mower-ctrl-ping").start()
                }
            }
            "pause" -> {
                CaptureService.enterInteractive()
                reply(true, "ok:paused")
            }
            "resume" -> {
                CaptureService.resumeFromInteractive()
                reply(true, "ok:resumed")
            }
            "dump" -> {
                val sync = intent.getBooleanExtra("sync", false)
                if (!sync) {
                    val ok = CaptureService.dumpNextFrame()
                    if (!ok) Log.w(TAG, "dump: capture service not running")
                    reply(ok, if (ok) "ok:dump_requested" else "err:capture_not_running")
                } else {
                    val timeoutMs = intent.getIntExtra("timeout_ms", 2_000).toLong().coerceIn(300L, 5_000L)
                    val pending = goAsync()
                    Thread({
                        try {
                            val path = CaptureService.dumpNextFrameSync(timeoutMs)
                            if (path != null) {
                                pending.setResult(Activity.RESULT_OK, sanitizeSingleLine(path), null)
                            } else {
                                pending.setResult(RESULT_ERR, "err:dump_timeout_or_not_running", null)
                            }
                        } catch (e: Throwable) {
                            pending.setResult(RESULT_ERR, sanitizeSingleLine("err:${e.message}"), null)
                        } finally {
                            pending.finish()
                        }
                    }, "mower-ctrl-dump").start()
                }
            }
            "reload" -> {
                // 热更新日常计划（不重加载 ONNX Session）
                val ok = CaptureService.reloadFarm()
                if (!ok) Log.w(TAG, "reload: pipeline not running")
                reply(ok, if (ok) "ok:reloaded" else "err:pipeline_not_running")
            }
            "tap" -> {
                val x = intent.getIntExtra("x", -1)
                val y = intent.getIntExtra("y", -1)
                val svc = MowerAccessibilityService.instance
                when {
                    x < 0 || y < 0 -> {
                        Log.w(TAG, "tap: missing x/y")
                        reply(false, "err:missing_xy")
                    }
                    svc == null -> {
                        Log.w(TAG, "tap: accessibility not connected")
                        reply(false, "err:accessibility_not_connected")
                    }
                    else -> {
                        svc.tapNow(x, y)
                        reply(true, "ok:tap($x,$y)")
                    }
                }
            }
            "swipe" -> {
                val svc = MowerAccessibilityService.instance
                if (svc != null) {
                    val x0 = intent.getIntExtra("x0", 0)
                    val y0 = intent.getIntExtra("y0", 0)
                    val x1 = intent.getIntExtra("x1", 0)
                    val y1 = intent.getIntExtra("y1", 0)
                    val ms = intent.getIntExtra("ms", 300).coerceAtLeast(60)
                    svc.swipe(x0, y0, x1, y1, ms.toUInt())
                    reply(true, "ok:swipe($x0,$y0->$x1,$y1 ${ms}ms)")
                } else {
                    Log.w(TAG, "swipe: accessibility not connected")
                    reply(false, "err:accessibility_not_connected")
                }
            }
            "back" -> {
                val svc = MowerAccessibilityService.instance
                if (svc != null) {
                    svc.globalBack()
                    reply(true, "ok:back")
                } else {
                    Log.w(TAG, "back: accessibility not connected")
                    reply(false, "err:accessibility_not_connected")
                }
            }
            "stop" -> {
                CaptureService.stop(context)
                reply(true, "ok:stopped")
            }
            else -> {
                Log.w(TAG, "ctrl: unknown cmd $cmd")
                reply(false, "err:unknown_cmd:$cmd")
            }
        }
    }

    companion object {
        private const val TAG = "Mower"
        private const val RESULT_ERR = 1
        const val ACTION_CTRL = "dev.j4ger.mower.CTRL"

        /** 将广播回传文本规整为安全单行，避免双引号或换行破坏 `am broadcast` 的 `data="..."` 格式。 */
        private fun sanitizeSingleLine(raw: String): String =
            raw.replace('\r', ' ').replace('\n', ' ').replace('"', '\'').trim()
    }
}

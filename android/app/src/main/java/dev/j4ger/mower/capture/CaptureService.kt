package dev.j4ger.mower.capture

import android.app.KeyguardManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import androidx.core.content.ContextCompat
import androidx.core.app.ServiceCompat
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.CombatExecMode
import dev.j4ger.mower.CombatHudState
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.MowerPrefs
import dev.j4ger.mower.NormArrowUi
import dev.j4ger.mower.NormRectUi
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.WorkMode
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.core.CombatDriver
import dev.j4ger.mower.core.CombatGameDataCatalog
import dev.j4ger.mower.core.OrtRuntimeLoader
import uniffi.mower_core.Action
import uniffi.mower_core.GestureStep
import uniffi.mower_core.NamedOcrRoi
import uniffi.mower_core.SquadCardVisualProbe
import uniffi.mower_core.probeSquadCards
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * 捕获链路（plan §3）：全屏 MediaProjection → ImageReader（物理屏半分辨率，同比例）→
 * RGBA 帧送 Rust process_frame（T0 帧差分）→ Action 回 Kotlin 执行。
 *
 * 铁律（plan §3.5）：每帧无条件 close；节流轮询而非逐帧回调；maxImages ≤ 3。
 * 帧率模式：本阶段固定 LOW（~4fps）；HIGH/PAUSED 随状态机接入后按转移下发。
 */
class CaptureService : Service() {

    private lateinit var projectionManager: MediaProjectionManager
    private lateinit var powerManager: PowerManager
    private lateinit var keyguardManager: KeyguardManager
    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: android.media.ImageReader? = null

    private val captureThread = HandlerThread("mower-capture").apply { start() }
    private val captureHandler = Handler(captureThread.looper)

    @Volatile
    private var destroyed = false

    @Volatile
    private var pipeline: dev.j4ger.mower.core.PipelineDriver? = null
    /** 作战 AI 模式下仅做 1 帧高危/付费页红线检测的轻量影子引擎（不跑 OCR 与日常任务）。 */
    @Volatile
    private var dangerWatchPipeline: dev.j4ger.mower.core.PipelineDriver? = null
    @Volatile
    private var combatDriver: CombatDriver? = null

    private val framePool = FrameBufferPool(FrameBufferPool.DEFAULT_CAPACITY)
    private var attentionNotified = false
    private var historyRecorded = false
    private var frameWidth = 0
    private var frameHeight = 0
    private var displayWidth = 0
    private var displayHeight = 0
    private var displayRotation = Surface.ROTATION_0
    @Volatile
    private var viewportMeta = DisplayViewportMeta(0, 0, 0, 0, Surface.ROTATION_0)
    private var framesProcessed = 0L
    private var interactivePaused = false
    private var screenOff = false
    private var targetBackgrounded = false
    private var combatFailSafeLatched = false
    /** 战斗态短滞回计数：技能特效/子弹时间导致单帧误判时防重置，明确结算页或高危仍 1 帧即时退场。 */
    private var combatBattleGraceFrames = 0
    /** 战斗中连续黑屏帧计数（luma < 0.06）：>=2 帧判定为放弃/重启切场，下次入战干净 resync(true)。 */
    private var combatConsecBlackFrames = 0
    /** 非高危离战 2 帧防抖计数（防技能爆发/特效单帧误判 home 清空战术状态；danger_* 绝不走此防抖，保持 1 帧零延迟熔断）。 */
    private var combatDefinitiveExitStreak = 0
    /** 战斗内暂停界面保态冻结标记（避免暂停把已部署站位与空地基线清空）。 */
    private var combatPausedInBattle = false
    /** 干员轮盘二阶段探测在 Kotlin 侧的墙钟兜底起始时间戳（单调时钟，封顶 1200ms 防止异常常驻）。 */
    private var combatRadialProbeStartMonoMs = 0L
    /** 作战 AI 异步 OCR 节流状态（严格按 screen_epoch 防过期，零阻塞 4 FPS 捕获循环）。 */
    private var lastCombatStageScanEpoch = -1L
    private var squadScanEpoch = -1L
    private var squadScanAttempts = 0
    private var lastSquadScanSubmitMs = 0L
    private var expectedOccupiedCards = 0
    private val accumulatedSquadCards = LinkedHashMap<Int, CombatGameDataCatalog.ScannedSquadCard>()
    private var combatSquadStableFrames = 0
    private var lastCombatDpOcrMonoMs = 0L
    private var lastCombatDockCostsMonoMs = 0L
    private var combatDockCostsDone = false
    private var combatDockCostsAttempts = 0
    /** 按提交帧时间戳 `capturedAtMs` 索引编队卡片视觉探针（最多保留 4 批），避免重试覆盖在途 OCR 探针元数据。 */
    private val pendingSquadProbesByTs = LinkedHashMap<Long, Map<Int, SquadCardVisualProbe>>()
    private var lastSquadDhashProbeMs = 0L
    private var lastSquadDhashSnapshot: Map<Int, Long> = emptyMap()
    private var surfaceAttached = false
    private var screenReceiverRegistered = false
    private var targetGamePackage: String? = null
    private var lastNotifKey = ""
    private var autoResumeRunnable: Runnable? = null
    private var pendingGamePollRunnable: Runnable? = null
    private var pollFrameArmed = false
    private var suspendedWatchdogArmed = false
    private var lastFgFallbackProbeMonoMs = 0L
    private var nextPollMonoMs = 0L
    /** 手动转储请求（调试页 / CLI dump）：下一帧无条件落盘，可选同步等待落盘路径。 */
    @Volatile
    private var dumpRequested = false
    @Volatile
    private var dumpWaitLatch: CountDownLatch? = null
    @Volatile
    private var dumpWaitPath: String? = null
    /** 最近一次上报到 RuntimeBus 的屏幕 id（变化才更新/记流水，避免每帧刷写）。 */
    private var lastReportedScreen: String? = null
    /** 授权结果暂存（拉起游戏后异步建流时使用；MediaProjection 授权有时效）。 */
    private var pendingResultCode = Int.MIN_VALUE
    private var pendingResultData: Intent? = null
    /** 当前节流间隔（plan §3.5 三档：HIGH/LOW/PAUSED 中的前两档动态切换）。 */
    @Volatile
    private var frameIntervalMs = FRAME_INTERVAL_LOW_MS

    /** 系统亮灭屏与解锁即时广播：熄屏立即抢占取消并通知 Rust 离前台，锁屏界面下等待 ACTION_USER_PRESENT。 */
    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            if (destroyed) return
            when (intent.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    // 不排队等待 captureHandler 当前帧结束，立即抢占 Rust 前后台锁并取消在途手势
                    combatDriver?.setForeground(false)
                    MowerAccessibilityService.instance?.cancelPendingGestures("screen_off_preempt")
                    captureHandler.post { handleScreenState(false) }
                }
                Intent.ACTION_SCREEN_ON -> captureHandler.post {
                    // 仅当已真正解锁时才允许恢复；仍在锁屏 Keyguard 时保持挂起等待 ACTION_USER_PRESENT
                    handleScreenState(isScreenUnlockedAndInteractive())
                }
                Intent.ACTION_USER_PRESENT -> captureHandler.post {
                    handleScreenState(isScreenUnlockedAndInteractive())
                    if (!screenOff) {
                        val fgPkg = MowerAccessibilityService.instance?.probeForegroundPackage()
                            ?: MowerAccessibilityService.currentPackage
                        handleForegroundPackage(fgPkg)
                    }
                }
            }
        }
    }

    private fun isScreenUnlockedAndInteractive(): Boolean =
        powerManager.isInteractive && !keyguardManager.isKeyguardLocked

    /**
     * 挂起态低频看门狗（2500ms）：仅在 `screenOff || targetBackgrounded || a11yWasDown` 时运行，
     * 彻底消除锁屏或切后台时 4 FPS 空转与频繁 Binder IPC 带来的电量损耗。
     */
    private val suspendedWatchdog = object : Runnable {
        override fun run() {
            suspendedWatchdogArmed = false
            if (destroyed || projection == null || interactivePaused || combatFailSafeLatched) return
            handleScreenState(isScreenUnlockedAndInteractive())
            if (!screenOff) {
                val fgPkg = MowerAccessibilityService.instance?.probeForegroundPackage()
                    ?: MowerAccessibilityService.currentPackage
                handleForegroundPackage(fgPkg)
            }
            ensurePollingSchedule()
        }
    }

    /** 统一调度活跃 4 FPS 轮询与挂起态 2.5s 看门狗（绝不同时运行，挂起时彻底停掉 4 FPS）。 */
    private fun ensurePollingSchedule() {
        if (destroyed || projection == null || interactivePaused || combatFailSafeLatched) {
            captureHandler.removeCallbacks(pollFrame)
            pollFrameArmed = false
            captureHandler.removeCallbacks(suspendedWatchdog)
            suspendedWatchdogArmed = false
            return
        }
        val suspended = screenOff || targetBackgrounded || a11yWasDown
        if (suspended) {
            if (pollFrameArmed) {
                captureHandler.removeCallbacks(pollFrame)
                pollFrameArmed = false
                nextPollMonoMs = 0L
            }
            if (!suspendedWatchdogArmed) {
                suspendedWatchdogArmed = true
                captureHandler.postDelayed(suspendedWatchdog, SUSPENDED_WATCHDOG_MS)
            }
        } else {
            if (suspendedWatchdogArmed) {
                captureHandler.removeCallbacks(suspendedWatchdog)
                suspendedWatchdogArmed = false
            }
            if (!pollFrameArmed) {
                nextPollMonoMs = 0L
                pollFrameArmed = true
                captureHandler.post(pollFrame)
            }
        }
    }

    private val pollFrame = object : Runnable {
        override fun run() {
            pollFrameArmed = false
            if (destroyed) return
            val reader = imageReader
            if (reader == null || projection == null || interactivePaused || combatFailSafeLatched) return
            val loopStartMono = SystemClock.elapsedRealtime()

            // 锁屏/熄屏为本地轻量查询，每帧复核；前台包名由事件驱动 + 每 2s 低频兜底，避免 4Hz Binder IPC
            handleScreenState(isScreenUnlockedAndInteractive())
            if (!screenOff && loopStartMono - lastFgFallbackProbeMonoMs >= FG_FALLBACK_PROBE_MS) {
                lastFgFallbackProbeMonoMs = loopStartMono
                val fgPkg = MowerAccessibilityService.instance?.probeForegroundPackage()
                    ?: MowerAccessibilityService.currentPackage
                handleForegroundPackage(fgPkg)
            }

            if (screenOff || targetBackgrounded || a11yWasDown || interactivePaused || combatFailSafeLatched) {
                ensurePollingSchedule()
                return
            }

            try {
                val image = reader.acquireLatestImage()
                if (image != null) {
                    try {
                        processImage(image)
                    } finally {
                        // 铁律：每帧无条件 close，防止 BufferQueue 卡死
                        image.close()
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "frame processing failed: ${e.message}")
            }

            // 本帧可能已触发熔断锁停、挂起或暂停
            if (destroyed || interactivePaused || combatFailSafeLatched || screenOff || targetBackgrounded || a11yWasDown) {
                ensurePollingSchedule()
                return
            }

            // 单调时钟漂移补偿：扣除本帧推理耗时，确保作战 AI 模式稳定运行在真实 4.0 FPS；
            // 超时退避硬下限 50ms，避免低端机推理超载时 CPU 满载 96%
            val targetInterval = if (RuntimeBus.state.value.workMode == WorkMode.COMBAT_AI) {
                FRAME_INTERVAL_LOW_MS
            } else {
                frameIntervalMs
            }
            val nowAfter = SystemClock.elapsedRealtime()
            if (nextPollMonoMs <= 0L) nextPollMonoMs = loopStartMono
            var nextDeadline = nextPollMonoMs + targetInterval
            if (nextDeadline < nowAfter) {
                nextDeadline = nowAfter + MIN_OVERRUN_BACKOFF_MS
            }
            nextPollMonoMs = nextDeadline
            val delayMs = (nextDeadline - nowAfter).coerceAtLeast(MIN_OVERRUN_BACKOFF_MS)
            pollFrameArmed = true
            captureHandler.postDelayed(this, delayMs)
        }
    }

    private var a11yWasDown = false

    /**
     * 无障碍断连看门狗（plan §12）。
     *
     * App 无法自行恢复（WRITE_SECURE_SETTINGS 是系统权限），恢复由宿主侧
     * adb 循环负责（调试期）；此处只做「断 → 摘除表面并暂停动作」「恢复 → 重同步续跑」。
     */
    private val a11yWatchdog = object : Runnable {
        override fun run() {
            if (destroyed) return
            val connected = MowerAccessibilityService.instance != null
            if (!connected && RuntimeBus.state.value.capturing) {
                if (!a11yWasDown) {
                    a11yWasDown = true
                    Log.e(TAG, "a11y 断连 → 摘除表面并暂停动作（等待恢复）")
                    RuntimeBus.update { it.copy(message = "无障碍服务被系统关闭——恢复中…") }
                    RuntimeBus.log("无障碍断连（MIUI 抢占？）→ 摘除表面并暂停动作，等待恢复")
                    syncSurfaceAttachment()
                    pipeline?.pause()
                    combatDriver?.setForeground(false)
                    RuntimeBus.clearCombatHud()
                    ensurePollingSchedule()
                }
            } else if (connected && a11yWasDown) {
                a11yWasDown = false
                // 终态（failsafe/done）或作战熔断锁停绝不可被无障碍重绑强行复活；恢复运行必须先 resync
                val isDailyTerminal = pipeline?.isTerminal() == true && RuntimeBus.state.value.workMode == WorkMode.DAILY
                if (isDailyTerminal || combatFailSafeLatched || RuntimeBus.state.value.border == BorderMode.FAIL_SAFE) {
                    Log.i(TAG, "a11y 已恢复，但引擎处于终态/熔断态，保持停机")
                } else {
                    Log.i(TAG, "a11y 已恢复 → 重同步续跑")
                    RuntimeBus.update { it.copy(message = "无障碍已恢复，继续运行") }
                    RuntimeBus.log("无障碍已恢复 → 重同步续跑")
                    syncSurfaceAttachment()
                    resyncAllEngines(resetCombatMemory = false)
                    pipeline?.resume()
                    combatDriver?.setForeground(!screenOff && !targetBackgrounded && !interactivePaused)
                    ensurePollingSchedule()
                }
                MowerAccessibilityService.instance?.setBorder(RuntimeBus.state.value.border)
            }
            captureHandler.postDelayed(this, 2_000)
        }
    }

    /** 屏幕旋转/尺寸变化 → 热切换捕获表面（事件驱动，不做时间猜测）。 */
    private val displayListener = object : android.hardware.display.DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) {}

        override fun onDisplayRemoved(displayId: Int) {}

        override fun onDisplayChanged(displayId: Int) {
            if (displayId != android.view.Display.DEFAULT_DISPLAY) return
            captureHandler.post { adaptToDisplay() }
        }
    }

    override fun onCreate() {
        super.onCreate()
        projectionManager = getSystemService(MediaProjectionManager::class.java)
        powerManager = getSystemService(PowerManager::class.java)
        keyguardManager = getSystemService(KeyguardManager::class.java)
        getSystemService(android.hardware.display.DisplayManager::class.java)
            .registerDisplayListener(displayListener, captureHandler)
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_SCREEN_ON)
            addAction(Intent.ACTION_USER_PRESENT)
        }
        ContextCompat.registerReceiver(this, screenReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
        screenReceiverRegistered = true
        MowerAccessibilityService.onForegroundPackageChanged = { pkg ->
            if (!destroyed) {
                // 检测到切往非游戏前台（如通知栏/微信/桌面）时，不等待当前帧推理结束立即抢占取消
                if (!isAllowedForegroundPackage(pkg)) {
                    combatDriver?.setForeground(false)
                    MowerAccessibilityService.instance?.cancelPendingGestures("bg_preempt")
                }
                captureHandler.post { handleForegroundPackage(pkg) }
            }
        }
        createNotificationChannel()
        activeService = this
        captureHandler.postDelayed(a11yWatchdog, 3_000)
    }

    /** 内存紧张时主动清空零 GC 帧缓冲池，降低 LMK 强杀风险。 */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (!destroyed && level >= TRIM_MEMORY_RUNNING_LOW) {
            captureHandler.post {
                if (!destroyed) {
                    framePool.clear()
                    Log.i(TAG, "onTrimMemory(level=$level) → cleared FrameBufferPool")
                }
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // 通知栏「停止」按钮
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        @Suppress("DEPRECATION")
        val resultData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)

        if (resultCode == Int.MIN_VALUE || resultData == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        startAsForeground()

        RuntimeBus.update { it.copy(capturing = true, message = "捕获启动中") }
        // 先拉起游戏：投影会话建立时必须让**游戏**作为捕获源，
        // 否则会连同除草机自身窗口一起捕获（真机 dump 帧实测 2026-09-10）。
        val gamePkg = intent?.getStringExtra(EXTRA_GAME_PACKAGE)
        targetGamePackage = gamePkg
        if (gamePkg != null) {
            pendingResultCode = resultCode
            pendingResultData = resultData
            RuntimeBus.update { it.copy(message = "正在启动游戏…") }
            val ok = dev.j4ger.mower.GameLauncher.launch(this, gamePkg)
            Log.i(TAG, "launch game $gamePkg → $ok")
            RuntimeBus.log(if (ok) "拉起游戏 $gamePkg，等待前台就绪" else "无法启动游戏，请手动打开")
            if (ok) {
                // 事件驱动等待游戏前台（无障碍窗口事件 + ActivityManager 双信号），
                // 就绪后在捕获线程异步建流，绝不在主线程解压/加载 ONNX 引发 ANR。
                pollGameReady(gamePkg, deadline = System.currentTimeMillis() + 30_000) {
                    captureHandler.post { startCaptureSafely(pendingResultCode, pendingResultData) }
                }
                return START_NOT_STICKY
            }
            RuntimeBus.update { it.copy(message = "无法启动游戏，请手动打开") }
        }
        // 统一投递至 captureHandler 后台初始化 ORT/UiEncoder，严禁阻塞主线程导致 ANR
        captureHandler.post { startCaptureSafely(resultCode, resultData) }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        destroyed = true
        runCatching {
            getSystemService(android.hardware.display.DisplayManager::class.java)
                .unregisterDisplayListener(displayListener)
        }
        if (screenReceiverRegistered) {
            runCatching { unregisterReceiver(screenReceiver) }
            screenReceiverRegistered = false
        }
        if (activeService === this) {
            MowerAccessibilityService.onForegroundPackageChanged = null
        }
        MowerAccessibilityService.instance?.cancelPendingGestures("capture_service_destroy")

        // 严禁在主线程直接释放仍在 captureThread 上使用的 native 引擎与缓冲池（消除 UAF）：
        // 先投递全量释放任务到 captureHandler 并同步等待最多 800ms 完成，再安全退出线程。
        val teardownLatch = CountDownLatch(1)
        val posted = captureHandler.post {
            try {
                captureHandler.removeCallbacksAndMessages(null)
                teardownCaptureStreamLocked()
                combatDriver?.close()
                combatDriver = null
                dangerWatchPipeline?.close()
                dangerWatchPipeline = null
                pipeline?.close()
                pipeline = null
            } finally {
                teardownLatch.countDown()
            }
        }
        if (posted) {
            runCatching {
                if (!teardownLatch.await(800L, TimeUnit.MILLISECONDS)) {
                    Log.w(TAG, "onDestroy: captureThread teardown timed out after 800ms")
                }
            }
        }
        pendingResultData = null
        captureThread.quitSafely()
        if (activeService === this) activeService = null
        MowerAccessibilityService.instance?.setBorder(BorderMode.IDLE)
        RuntimeBus.clearCombatHud()
        // 停止后有意保留 taskReports 与 attentions，让用户点开面板或通知后仍可看到待关注事项
        RuntimeBus.update {
            it.copy(
                capturing = false, interactive = false, targetHidden = false,
                border = BorderMode.IDLE, statusGlyphCore = "", message = "已停止",
            )
        }
        super.onDestroy()
    }

    private fun startAsForeground() {
        ServiceCompat.startForeground(
            this, NOTIFICATION_ID, buildNotification(),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
        )
    }

    /** 常驻通知：运行期交互主通道（plan §4.2），农场模式显示进度。 */
    private fun buildNotification(): Notification {
        val state = RuntimeBus.state.value
        val stopIntent = PendingIntent.getService(
            this, 0,
            Intent(this, CaptureService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val (title, text) = if (state.workMode == WorkMode.COMBAT_AI) {
            val modeLabel = if (state.combatExecMode == CombatExecMode.DRY_RUN) "只读预演" else "主动接管"
            val hud = RuntimeBus.combatHud.value
            "除草机 · 实时作战（$modeLabel）" to
                "${hud.backendTag} · ${hud.badgeText.ifBlank { state.message }}"
        } else if (state.farmMode && state.activeTaskLabel.isNotEmpty() && state.taskTotal > 0) {
            val sanity = if (state.farmSanity >= 0) state.farmSanity.toString() else "?"
            val step = (state.taskIndex + 1).coerceAtMost(state.taskTotal)
            "除草机：${state.activeTaskLabel} ($step/${state.taskTotal}) · 理智 $sanity" to
                state.message.ifEmpty { dev.j4ger.mower.phaseLabel(state.farmPhase) }
        } else if (state.farmMode) {
            val sanity = if (state.farmSanity >= 0) state.farmSanity.toString() else "?"
            "除草机：理智 $sanity · 第 ${state.farmRound}/${state.maxRounds} 轮" to
                dev.j4ger.mower.phaseLabel(state.farmPhase)
        } else {
            "除草机运行中" to "屏幕正在被机器操作——展开面板或点此停止"
        }
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_notify_sync_noanim)
            .setContentTitle(title)
            .setContentText(text)
            .setContentIntent(
                PendingIntent.getActivity(
                    this, 0, Intent(this, MainActivity::class.java),
                    PendingIntent.FLAG_IMMUTABLE,
                )
            )
            .addAction(0, "停止", stopIntent)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    /** 刷新常驻通知（仅状态实质变化时触发，避免 4fps 轰炸系统通知栏）。 */
    private fun updateNotification() {
        val state = RuntimeBus.state.value
        val key = "${state.workMode}|${state.combatExecMode}|${state.farmMode}|${state.activeTaskLabel}|" +
            "${state.taskIndex}/${state.taskTotal}|${state.farmPhase}|${state.farmRound}/${state.maxRounds}|" +
            "${state.farmSanity}|${state.stopReason}"
        if (key == lastNotifKey) return
        lastNotifKey = key
        runCatching {
            getSystemService(NotificationManager::class.java)
                .notify(NOTIFICATION_ID, buildNotification())
        }.onFailure { Log.w(TAG, "notification update failed: ${it.message}") }
    }

    /** 收工/停机后推送非阻塞待关注事项汇总通知（ADR-0006：高资公招等先保留，做完统一提醒）。 */
    private fun postAttentionSummaryNotification(items: List<uniffi.mower_core.AttentionItem>) {
        if (items.isEmpty()) return
        val first = items.first()
        val bigText = items.joinToString("\n") { "• ${it.title}：${it.detail}" }
        val openIntent = PendingIntent.getActivity(
            this, 1, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val notif = Notification.Builder(this, ATTENTION_CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("除草机收工 · ${items.size} 项待关注")
            .setContentText("${first.title}：${first.detail}")
            .setStyle(Notification.BigTextStyle().bigText(bigText))
            .setContentIntent(openIntent)
            .setAutoCancel(true)
            .build()
        runCatching {
            getSystemService(NotificationManager::class.java)
                .notify(SUMMARY_NOTIFICATION_ID, notif)
            Log.i(TAG, "已推送待关注事项汇总通知（${items.size} 项）")
            RuntimeBus.log("已推送待关注汇总通知：${items.size} 项（含 ${first.title}）")
        }.onFailure { Log.w(TAG, "attention notification failed: ${it.message}") }
    }

    /**
     * 判断当前前台包名是否属于允许捕获的目标（无法探测时保守返回 true，不误挂起）。
     *
     * 为什么明确拒绝 `com.android.systemui` 与 `com.android.permissioncontroller`：
     * 下拉通知栏、锁屏界面、系统权限弹窗都属于非游戏前台，必须立即触发 `TARGET_HIDDEN` + 取消手势 + 摘除 Surface，
     * 返回明日方舟后再经 `resync()` 干净恢复，严禁在系统弹窗上误点。
     */
    private fun isAllowedForegroundPackage(pkg: String?): Boolean {
        if (pkg.isNullOrBlank()) return true
        if (pkg == targetGamePackage) return true
        if (dev.j4ger.mower.GameLauncher.KNOWN_CLIENTS.any { it.packageName == pkg }) return true
        if (pkg == packageName) return true
        return false
    }

    /** 统一异常兜底：仅在 captureThread 执行，避免主线程 ANR 且回调异常不会静默丢失。 */
    private fun startCaptureSafely(resultCode: Int, resultData: Intent?) {
        if (destroyed) return
        if (resultData == null) {
            Log.e(TAG, "startCaptureSafely: resultData 为空，无法建流")
            RuntimeBus.update { it.copy(message = "授权数据丢失，请重试") }
            stopSelf()
            return
        }
        try {
            startCapture(resultCode, resultData)
        } catch (e: Exception) {
            Log.e(TAG, "startCapture failed", e)
            RuntimeBus.update { it.copy(capturing = false, message = "捕获启动失败：${e.message}") }
            stopSelf()
        }
    }

    /** 释放既有投影流与帧缓冲资源（用于重入建流防泄漏与 onDestroy 清理，严格运行在 captureThread）。 */
    private fun teardownCaptureStreamLocked() {
        captureHandler.removeCallbacks(pollFrame)
        pollFrameArmed = false
        captureHandler.removeCallbacks(suspendedWatchdog)
        suspendedWatchdogArmed = false
        pendingGamePollRunnable?.let { captureHandler.removeCallbacks(it) }
        pendingGamePollRunnable = null
        cancelAutoResume()
        runCatching { virtualDisplay?.setSurface(null) }
        surfaceAttached = false
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { projection?.stop() }
        projection = null
        clearFailRing()
        framePool.clear()
        dumpRequested = false
        dumpWaitPath = null
        dumpWaitLatch?.countDown()
        dumpWaitLatch = null
    }

    /**
     * 读取显示器**当前逻辑尺寸**（随旋转变化）与旋转角。
     *
     * 真机实测（2026-09-10 dump 帧）：VirtualDisplay 尺寸必须跟随逻辑朝向，
     * 否则横屏游戏会被镜像进竖屏表面导致内容旋转 90°、指纹全部失配。
     * 返回 (逻辑宽, 逻辑高, 旋转角)。
     */
    private fun currentDisplaySize(): Triple<Int, Int, Int> {
        val dm = getSystemService(android.hardware.display.DisplayManager::class.java)
        val display = dm.getDisplay(android.view.Display.DEFAULT_DISPLAY)
        val metrics = android.util.DisplayMetrics()
        @Suppress("DEPRECATION")
        display?.getRealMetrics(metrics)
        val rot = display?.rotation ?: android.view.Surface.ROTATION_0
        // 原生横屏设备（平板 / Waydroid）在 ROTATION_0 时物理宽 > 高；
        // 结合 physicalWidth/Height 与旋转角计算真实逻辑朝向，同时兼容竖屏手机与横屏平板。
        val naturalLandscape = if (android.os.Build.VERSION.SDK_INT >= 23) {
            val mode = display?.mode
            mode != null && mode.physicalWidth > mode.physicalHeight
        } else {
            metrics.widthPixels > metrics.heightPixels && rot == android.view.Surface.ROTATION_0
        }
        val rotated90 = rot == android.view.Surface.ROTATION_90 ||
            rot == android.view.Surface.ROTATION_270
        val landscape = if (naturalLandscape) !rotated90 else rotated90
        val longSide = maxOf(metrics.widthPixels, metrics.heightPixels)
        val shortSide = minOf(metrics.widthPixels, metrics.heightPixels)
        val w = if (landscape) longSide else shortSide
        val h = if (landscape) shortSide else longSide
        return Triple(w, h, rot)
    }

    /**
     * 统一表面挂摘状态机（帧铁律）：
     * INTERACTIVE / 锁屏 / 切后台 / 无障碍断连 / 作战熔断锁停五态均通过 `setSurface(null)` 暂停帧流，
     * 绝不 release 重建 VirtualDisplay。
     */
    private fun syncSurfaceAttachment() {
        val vd = virtualDisplay ?: return
        val shouldAttach = !destroyed && !interactivePaused && !screenOff &&
            !targetBackgrounded && !a11yWasDown && !combatFailSafeLatched
        if (shouldAttach) {
            val surface = imageReader?.surface ?: return
            if (!surfaceAttached) {
                runCatching { vd.setSurface(surface) }
                    .onSuccess { surfaceAttached = true }
                    .onFailure { Log.w(TAG, "virtualDisplay.setSurface(attach) failed: ${it.message}") }
            }
        } else if (surfaceAttached) {
            runCatching { vd.setSurface(null) }
                .onSuccess { surfaceAttached = false }
                .onFailure { Log.w(TAG, "virtualDisplay.setSurface(null) failed: ${it.message}") }
        }
    }

    /** 统一处理亮/灭屏与锁屏状态切换（事件驱动 + 挂起态看门狗幂等兜底）。 */
    private fun handleScreenState(unlockedInteractiveNow: Boolean) {
        if (destroyed) return
        if (!unlockedInteractiveNow && !screenOff) {
            screenOff = true
            syncSurfaceAttachment()
            pipeline?.setForeground(false)
            combatDriver?.setForeground(false)
            MowerAccessibilityService.instance?.cancelPendingGestures("screen_off_or_locked")
            RuntimeBus.clearCombatHud()
            RuntimeBus.update { it.copy(targetHidden = true, message = "锁屏或熄灭——挂起中") }
            RuntimeBus.log("看门狗：熄屏/锁屏 → 挂起（TARGET_HIDDEN）")
            Log.i(TAG, "watchdog: screen off/locked → suspend")
            ensurePollingSchedule()
        } else if (unlockedInteractiveNow && screenOff) {
            screenOff = false
            syncSurfaceAttachment()
            val fg = !targetBackgrounded && !a11yWasDown && !interactivePaused && !combatFailSafeLatched
            pipeline?.setForeground(fg)
            combatDriver?.setForeground(fg)
            if (fg) resyncAllEngines(resetCombatMemory = false)
            RuntimeBus.update { it.copy(targetHidden = targetBackgrounded, message = "已解锁恢复（重同步）") }
            RuntimeBus.log("看门狗：亮屏解锁 → 重同步恢复")
            Log.i(TAG, "watchdog: screen unlocked → resync")
            ensurePollingSchedule()
        }
    }

    /** 统一处理前台应用包名变更（由无障碍窗口事件 <10ms 驱动，低频看门狗幂等兜底）。 */
    private fun handleForegroundPackage(fgPkg: String?) {
        if (destroyed || screenOff) return
        val gameInFg = isAllowedForegroundPackage(fgPkg)
        if (!gameInFg && !targetBackgrounded) {
            targetBackgrounded = true
            syncSurfaceAttachment()
            pipeline?.setForeground(false)
            combatDriver?.setForeground(false)
            MowerAccessibilityService.instance?.cancelPendingGestures("target_backgrounded")
            RuntimeBus.clearCombatHud()
            RuntimeBus.update { it.copy(targetHidden = true, message = "游戏已切后台——挂起中") }
            RuntimeBus.log("看门狗：前台切至 $fgPkg → 挂起（TARGET_HIDDEN）")
            Log.i(TAG, "watchdog: foreground switched to $fgPkg → suspend")
            ensurePollingSchedule()
        } else if (gameInFg && targetBackgrounded) {
            targetBackgrounded = false
            syncSurfaceAttachment()
            val fg = !a11yWasDown && !interactivePaused && !combatFailSafeLatched
            pipeline?.setForeground(fg)
            combatDriver?.setForeground(fg)
            if (fg) resyncAllEngines(resetCombatMemory = false)
            RuntimeBus.update { it.copy(targetHidden = false, message = "游戏回到前台（重同步）") }
            RuntimeBus.log("看门狗：游戏回到前台 → 重同步恢复")
            Log.i(TAG, "watchdog: game returned to foreground → resync")
            ensurePollingSchedule()
        }
    }

    /** 恢复重同步：锁屏、切后台、暂停恢复、旋转热切或无障碍重连后必须调用。 */
    private fun resyncAllEngines(resetCombatMemory: Boolean) {
        pipeline?.resync()
        dangerWatchPipeline?.resync()
        combatDriver?.resync(SystemClock.elapsedRealtime(), resetMemory = resetCombatMemory)
    }

    /**
     * 方向自适应（帧铁律与热切换严格顺序）：
     * 取消在途手势 → setSurface(null) → close 旧 ImageReader → 重建 ImageReader(MAX_IMAGES=3) →
     * virtualDisplay.resize() → syncSurfaceAttachment() → 清缓冲池 → resync。
     */
    private fun adaptToDisplay() {
        if (destroyed || virtualDisplay == null || imageReader == null) return
        val (w, h, rot) = currentDisplaySize()
        val nextFw = w / 2
        val nextFh = h / 2
        if (nextFw < 2 || nextFh < 2) {
            Log.w(TAG, "adaptToDisplay ignored invalid dimensions ${w}×${h}")
            return
        }
        if (w == displayWidth && h == displayHeight && rot == displayRotation) return
        MowerAccessibilityService.instance?.cancelPendingGestures("display_resize")
        displayWidth = w
        displayHeight = h
        displayRotation = rot
        frameWidth = nextFw
        frameHeight = nextFh
        Log.i(TAG, "display changed rot=$rot → resize ${frameWidth}×${frameHeight}")
        runCatching {
            // 先摘除旧 Surface 再 close ImageReader，防止 SurfaceFlinger 写入已释放的 BufferQueue
            virtualDisplay?.setSurface(null)
            surfaceAttached = false
            imageReader?.close()
            imageReader = null
            val reader = android.media.ImageReader.newInstance(
                frameWidth, frameHeight, android.graphics.PixelFormat.RGBA_8888, MAX_IMAGES,
            )
            imageReader = reader
            if (android.os.Build.VERSION.SDK_INT >= 31) {
                runCatching {
                    reader.surface.setFrameRate(30f, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT)
                }
            }
            virtualDisplay?.resize(frameWidth, frameHeight, resources.displayMetrics.densityDpi)
            syncSurfaceAttachment()
        }.onFailure { Log.e(TAG, "adaptToDisplay failed: ${it.message}") }
        clearFailRing()
        framePool.clear()
        viewportMeta = DisplayViewportMeta.fromContext(
            context = this,
            displayWidth = displayWidth,
            displayHeight = displayHeight,
            frameWidth = frameWidth,
            frameHeight = frameHeight,
            rotation = displayRotation,
        )
        RuntimeBus.update {
            it.copy(
                frameSize = "$frameWidth×$frameHeight",
                screenW = displayWidth,
                screenH = displayHeight,
            )
        }
        resyncAllEngines(resetCombatMemory = false)
    }

    private fun startCapture(resultCode: Int, resultData: Intent) {
        if (destroyed) return
        // 重入保护：若已有活跃投影/VirtualDisplay/ImageReader，先干净回收再建新流，绝不泄漏 Surface
        if (projection != null || virtualDisplay != null || imageReader != null) {
            Log.w(TAG, "startCapture re-entry detected → tearing down previous stream first")
            teardownCaptureStreamLocked()
        }

        val (w, h, rot) = currentDisplaySize()
        displayWidth = w
        displayHeight = h
        displayRotation = rot
        Log.i(TAG, "display: ${displayWidth}×${displayHeight} rot=$rot")
        // 同比例整数倍缩降（plan §3.4）
        frameWidth = displayWidth / 2
        frameHeight = displayHeight / 2
        viewportMeta = DisplayViewportMeta.fromContext(
            context = this,
            displayWidth = displayWidth,
            displayHeight = displayHeight,
            frameWidth = frameWidth,
            frameHeight = frameHeight,
            rotation = displayRotation,
        )

        val newProjection = projectionManager.getMediaProjection(resultCode, resultData).also {
            projection = it
        }
        newProjection.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
                    // 若已被新投影替换，忽略旧投影回调避免误杀新会话
                    if (projection !== newProjection) return
                    Log.i(TAG, "projection stopped by system/user")
                    stopSelf()
                }

                /** API 34+：捕获内容尺寸变化（单应用捕获/旋转）→ 热切换。 */
                override fun onCapturedContentResize(width: Int, height: Int) {
                    if (destroyed || projection !== newProjection) return
                    Log.i(TAG, "onCapturedContentResize $width×$height")
                    captureHandler.post { adaptToDisplay() }
                }
            },
            captureHandler,
        )

        val reader = android.media.ImageReader.newInstance(
            frameWidth, frameHeight,
            android.graphics.PixelFormat.RGBA_8888, MAX_IMAGES,
        ).also { imageReader = it }

        virtualDisplay = newProjection.createVirtualDisplay(
            "mower-capture", frameWidth, frameHeight,
            resources.displayMetrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface, null, captureHandler,
        )
        surfaceAttached = true
        interactivePaused = false
        combatFailSafeLatched = false
        combatBattleGraceFrames = 0
        combatConsecBlackFrames = 0
        combatDefinitiveExitStreak = 0
        combatPausedInBattle = false
        combatRadialProbeStartMonoMs = 0L
        squadScanEpoch = -1L
        squadScanAttempts = 0
        lastSquadScanSubmitMs = 0L
        expectedOccupiedCards = 0
        accumulatedSquadCards.clear()
        pendingSquadProbesByTs.clear()
        lastSquadDhashProbeMs = 0L
        lastSquadDhashSnapshot = emptyMap()
        combatSquadStableFrames = 0
        a11yWasDown = MowerAccessibilityService.instance == null
        screenOff = !isScreenUnlockedAndInteractive()
        targetBackgrounded = false

        MowerPrefs.ensureLoaded(this)
        initEnginesForCurrentMode()
        // 引擎加载耗时期间若服务已被销毁，立即终止建流避免向已销毁服务注册轮询
        if (destroyed) {
            teardownCaptureStreamLocked()
            return
        }

        // 增强：帧率建议（plan §3.5，API 31+，仅 hint）
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            runCatching {
                reader.surface.setFrameRate(
                    30f, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT,
                )
            }
        }
        syncSurfaceAttachment()

        // 新会话：清掉上一次的停机原因、待关注列表与失败现场留存
        failDumped = false
        clearFailRing()
        attentionNotified = false
        historyRecorded = false
        nextPollMonoMs = 0L
        lastFgFallbackProbeMonoMs = SystemClock.elapsedRealtime()
        RuntimeBus.update {
            it.copy(
                frameSize = "$frameWidth×$frameHeight",
                framesProcessed = 0,
                lastAction = "—",
                lastScreen = null,
                stopReason = null,
                stopHint = null,
                activeTaskLabel = "",
                taskIndex = 0,
                taskTotal = 0,
                statusGlyphCore = "",
                taskReports = emptyList(),
                attentions = emptyList(),
                message = if (it.workMode == WorkMode.COMBAT_AI) {
                    if (it.combatExecMode == CombatExecMode.DRY_RUN) "作战预演已启动" else "作战接管已启动"
                } else {
                    "帧流已建立"
                },
                border = BorderMode.MOWING,
                targetHidden = screenOff,
                interactive = false,
                screenW = displayWidth,
                screenH = displayHeight,
            )
        }
        updateNotification()
        // 边框只是状态指示，不能让它的失败影响建流（真机踩坑：跨线程改 View
        // 抛异常冒泡到此处的兜底 catch，把整个捕获流程 stopSelf 掉了）。
        runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.MOWING) }
            .onFailure { Log.w(TAG, "border update failed: ${it.message}") }
        ensurePollingSchedule()
        RuntimeBus.log("帧流建立：$frameWidth×$frameHeight（屏幕 $displayWidth×$displayHeight rot=$rot）")
        Log.i(TAG, "capture started: $frameWidth×$frameHeight (display $displayWidth×$displayHeight)")
    }

    /** 按当前 [WorkMode] 初始化日常流水线或实时作战引擎（单线程运行于捕获线程）。 */
    private fun initEnginesForCurrentMode() {
        var state = RuntimeBus.state.value
        if (state.workMode == WorkMode.COMBAT_AI) {
            pipeline?.close()
            pipeline = null
            if (dangerWatchPipeline == null) {
                dangerWatchPipeline = buildDangerWatchPipeline()
            }
            // P0 安全底线：若 1 帧高危/付费页哨兵未能加载，强制拒绝 TAKEOVER 并降级只读预演
            state = enforceDangerSentinelForCombat(state)
            if (combatDriver == null) {
                combatDriver = CombatDriver(
                    context = this,
                    onGestureSteps = ::dispatchCombatSteps,
                    onFatalFailSafe = ::handleCombatFatalFailSafe,
                    onCancelGesturesOnly = ::handleCombatCancelGesturesOnly,
                )
            }
            combatDriver?.start(state)
            combatDriver?.setForeground(!screenOff && !targetBackgrounded && !a11yWasDown && !interactivePaused)
            frameIntervalMs = FRAME_INTERVAL_LOW_MS
            RuntimeBus.update { it.copy(farmAvailable = true) }
            return
        }

        // 切回日常模式：关闭作战会话并清空幽灵覆层
        combatDriver?.close()
        combatDriver = null
        dangerWatchPipeline?.close()
        dangerWatchPipeline = null
        RuntimeBus.clearCombatHud()

        if (state.farmMode && pipeline == null) {
            pipeline = buildPipeline()
            if (pipeline?.available == true) {
                val summary = pipeline?.summary() ?: "v2"
                Log.i(TAG, "v2 PipelineDriver ready: $summary")
                RuntimeBus.log("v2 日常引擎就绪：$summary")
                RuntimeBus.update { it.copy(farmAvailable = true, assetSummary = summary) }
            } else {
                pipeline?.close()
                pipeline = null
                Log.e(TAG, "v2 PipelineDriver 初始化失败 → 拒绝盲点")
                RuntimeBus.log("日常引擎不可用：感知模型初始化失败")
                RuntimeBus.update { it.copy(farmAvailable = false, assetSummary = "初始化失败") }
            }
        } else if (!state.farmMode) {
            RuntimeBus.update { it.copy(farmAvailable = true) }
        }
    }

    /** 安全哨兵缺失时强制封禁主动接管：绝不在无付费页/高危红线守护的情况下注入触控。 */
    private fun enforceDangerSentinelForCombat(state: dev.j4ger.mower.RuntimeState): dev.j4ger.mower.RuntimeState {
        if (dangerWatchPipeline?.available == true) return state
        if (state.combatExecMode == CombatExecMode.TAKEOVER) {
            val warn = "安全哨兵未就绪，已强制降级观察预演"
            Log.w(TAG, warn)
            RuntimeBus.log(warn)
            RuntimeBus.update {
                it.copy(
                    combatExecMode = CombatExecMode.DRY_RUN,
                    message = warn,
                )
            }
            MowerPrefs.saveConfig(this, RuntimeBus.state.value)
            return RuntimeBus.state.value
        }
        return state
    }

    /** 构造运行 MowerUIEncoder 高危检测 + 后台异步 PP-OCRv4 的轻量影子守卫（不执行任何日常动作）。 */
    private fun buildDangerWatchPipeline(): dev.j4ger.mower.core.PipelineDriver? {
        val modelDir = ensureUiModelDir() ?: return null
        val ortLibPath = OrtRuntimeLoader.resolveLibPath(this)
        val ocrDir = ensureOcrModelDir()
        val driver = dev.j4ger.mower.core.PipelineDriver(
            ortLibPath = ortLibPath,
            uiModelDir = modelDir.absolutePath,
            ocrModelDir = ocrDir?.absolutePath,
            planJson = dev.j4ger.mower.core.PipelineDriver.buildDangerWatchPlanJson(),
            dispatch = {},
            onProgress = {},
        )
        if (!driver.available) {
            driver.close()
            return null
        }
        Log.i(TAG, "Combat danger-watch UiEncoder ready (ocr=${ocrDir != null})")
        return driver
    }

    /**
     * 构建 v2 全日常引擎（ADR-0006）：统一挂载 `MowerUIEncoder v1.1` + 异步 `PP-OCRv4`，
     * 消费单一 `EngineTick` 驱动任务进度、非阻塞关注项与通知刷新。
     */
    private fun buildPipeline(): dev.j4ger.mower.core.PipelineDriver? {
        val modelDir = ensureUiModelDir() ?: return null
        val ortLibPath = OrtRuntimeLoader.resolveLibPath(this)
        val ocrDir = ensureOcrModelDir()
        val planJson = dev.j4ger.mower.core.PipelineDriver.buildPlanJson(RuntimeBus.state.value)
        val driver = dev.j4ger.mower.core.PipelineDriver(
            ortLibPath = ortLibPath,
            uiModelDir = modelDir.absolutePath,
            ocrModelDir = ocrDir?.absolutePath,
            planJson = planJson,
            dispatch = ::dispatchFarmAction,
            onProgress = ::handlePipelineTick,
        )
        if (!driver.available) {
            driver.close()
            return null
        }
        return driver
    }

    private fun handlePipelineTick(tick: uniffi.mower_core.EngineTick) {
        val phase = when {
            tick.stop != null && !tick.done -> "failsafe"
            tick.done -> "done"
            tick.statusGlyph == "战" -> "wait"
            tick.statusGlyph == "结" -> "dismiss"
            else -> "nav"
        }
        val reportsUi = tick.reports.map {
            dev.j4ger.mower.TaskReportUi(
                id = it.id,
                label = it.label,
                status = it.status.name.lowercase(),
                summary = it.summary,
            )
        }
        val attentionsUi = tick.attentions.map {
            dev.j4ger.mower.AttentionUi(
                taskId = it.taskId,
                level = it.level.name.lowercase(),
                title = it.title,
                detail = it.detail,
            )
        }
        val screenId = tick.screen?.takeIf { it.isNotEmpty() }
        val stopHint = tick.stopHint ?: if (tick.done) "今日日常计划已全部完成" else null
        RuntimeBus.update {
            it.copy(
                farmPhase = phase,
                farmSanity = tick.sanity,
                activeTaskLabel = tick.taskLabel,
                taskIndex = tick.taskIndex.toInt(),
                taskTotal = tick.taskTotal.toInt(),
                statusGlyphCore = tick.statusGlyph,
                message = tick.note,
                lastScreen = screenId ?: it.lastScreen,
                stopReason = tick.stop?.name,
                stopHint = stopHint,
                taskReports = reportsUi,
                attentions = attentionsUi,
            )
        }
        if (tick.stop != null) dumpPipelineFailureContext(tick)
        if ((tick.done || tick.stop != null) && !historyRecorded) {
            historyRecorded = true
            val cur = RuntimeBus.state.value
            val stageLabel = cur.targetStage.trim().ifEmpty { "续刷" }
            val ok = phase != "failsafe"
            val summaryParts = reportsUi.mapNotNull { r ->
                r.summary.takeIf { it.isNotBlank() }?.let { "${r.label} $it" }
            }
            val detail = if (summaryParts.isNotEmpty()) {
                summaryParts.take(3).joinToString(" · ")
            } else {
                stopHint ?: tick.note
            }
            dev.j4ger.mower.MowerPrefs.appendHistory(
                this,
                dev.j4ger.mower.RunRecordUi(
                    finishedAtMs = System.currentTimeMillis(),
                    title = if (ok) "日常 · $stageLabel" else "停机 · ${tick.stop?.name ?: "FAIL_SAFE"}",
                    detail = detail,
                    ok = ok,
                    attentionCount = attentionsUi.size,
                ),
            )
        }
        if (tick.cancelPending || tick.stop != null || phase == "failsafe") {
            RuntimeBus.clearCombatHud()
        }
        if (phase == "failsafe" && RuntimeBus.state.value.border != BorderMode.FAIL_SAFE) {
            RuntimeBus.update { it.copy(border = BorderMode.FAIL_SAFE) }
            runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.FAIL_SAFE) }
                .onFailure { Log.w(TAG, "failsafe border failed: ${it.message}") }
        }
        applyFrameRate(tick.frameRate)
        if (tick.notifyChanged || tick.done || tick.stop != null) {
            updateNotification()
        }
        if ((tick.done || tick.stop != null) && tick.attentions.isNotEmpty() && !attentionNotified) {
            attentionNotified = true
            postAttentionSummaryNotification(tick.attentions)
        }
    }

    /** 将 APK `assets/models/ui_encoder/` 解压缓存到私有目录，供 Rust `ort` 直接按文件路径 mmap/加载。 */
    private fun ensureUiModelDir(): java.io.File? = ensureModelAssetsDir(
        subDir = "models/ui_encoder",
        metaFile = "model_meta.json",
        required = listOf("model_meta.json", "prototypes.bin", "mower_ui_encoder_fp32.onnx"),
    )

    /** 将 APK `assets/models/ocr/`（PP-OCRv4_mobile）解压缓存到私有目录。 */
    private fun ensureOcrModelDir(): java.io.File? = ensureModelAssetsDir(
        subDir = "models/ocr",
        metaFile = "ocr_meta.json",
        required = listOf(
            "ocr_meta.json",
            "ppocr_keys_v1.txt",
            "ch_PP-OCRv4_det_mobile.onnx",
            "ch_PP-OCRv4_rec_mobile.onnx",
        ),
    )

    private fun ensureModelAssetsDir(
        subDir: String,
        metaFile: String,
        required: List<String>,
    ): java.io.File? {
        // 允许外部目录热替换（adb push 到 files/<subDir>/）
        val extDir = getExternalFilesDir(null)?.resolve(subDir)
        if (extDir != null && required.all { extDir.resolve(it).isFile }) {
            return extDir
        }
        val dstDir = java.io.File(filesDir, subDir)
        return runCatching {
            dstDir.mkdirs()
            // 为什么对比 meta 字节而非 assets.openFd().length：APK 压缩后的 asset 调用 openFd() 会抛异常，
            // 导致旧版升级后永远不覆盖缓存；meta 文件仅 1-4KB，按内容逐字节比对（内含模型 SHA256）绝对可靠。
            val bundledMeta = assets.open("$subDir/$metaFile").use { it.readBytes() }
            val cachedMeta = java.io.File(dstDir, metaFile)
            val metaChanged = !cachedMeta.isFile || !cachedMeta.readBytes().contentEquals(bundledMeta)
            for (name in required) {
                val assetPath = "$subDir/$name"
                val dst = java.io.File(dstDir, name)
                if (metaChanged || !dst.isFile || dst.length() == 0L) {
                    assets.open(assetPath).use { input ->
                        java.io.FileOutputStream(dst).use { output -> input.copyTo(output) }
                    }
                }
            }
            // 同步外部增量原型 overlay_prototypes.json（mowerctl.sh sync 仅推送该单文件，
            // 需复制到内部私有目录与 APK 内置三件套同目录共存，Rust 侧才能零重训合并）。
            val dstOverlay = java.io.File(dstDir, "overlay_prototypes.json")
            val extOverlay = extDir?.resolve("overlay_prototypes.json")
            if (extOverlay != null && extOverlay.isFile && extOverlay.length() > 0L) {
                extOverlay.copyTo(dstOverlay, overwrite = true)
            } else if (dstOverlay.isFile) {
                dstOverlay.delete()
            }
            dstDir
        }.onFailure {
            Log.e(TAG, "解压模型资源($subDir)失败: ${it.message}")
        }.getOrNull()
    }

    private fun processImage(image: android.media.Image) {
        val captured = framePool.copyRgba(image, SystemClock.elapsedRealtime())
        val rgba = captured.rgba
        val fw = captured.width
        val fh = captured.height
        var ownedByRing = false

        try {
            // 手动转储请求优先于两条处理路径（调试页 / CLI dump 命令）
            if (dumpRequested) {
                dumpRequested = false
                dumpFrame(rgba, fw, fh, framesProcessed + 1)
            }

            // 1. 实时作战 AI 路径（4.0 FPS）：复用 MowerUIEncoder 高危守卫 + 后台异步 OCR + 双层离战滞回
            if (RuntimeBus.state.value.workMode == WorkMode.COMBAT_AI) {
                framesProcessed++
                val dw = dangerWatchPipeline
                val (externalDanger, detectedScreen) = dw?.probeDangerShadow(rgba, fw, fh)
                    ?: (false to null)
                if (detectedScreen != null && detectedScreen != lastReportedScreen) {
                    lastReportedScreen = detectedScreen
                    RuntimeBus.update { it.copy(lastScreen = detectedScreen, framesProcessed = framesProcessed) }
                } else if (framesProcessed % 20L == 0L) {
                    RuntimeBus.update { it.copy(framesProcessed = framesProcessed) }
                }

                // 消费后台已完成异步 OCR 批次（关卡自动识别 / 编队 12+1 干员扫描 / 实时 DP 校准）
                if (dw != null) {
                    pollCombatOcrResults(dw)
                }

                val lastHudPresent = combatDriver?.isLastBattleHudPresent() == true
                val wasInBattle = combatDriver?.isInActiveBattle() == true
                val gestureBusy = MowerAccessibilityService.instance?.isCombatGestureBusy() == true
                val frameLuma = sampleCenterFrameLuma(rgba, fw, fh)
                val isBlackFrame = frameLuma < COMBAT_BLACK_FRAME_LUMA
                combatConsecBlackFrames = if (isBlackFrame) combatConsecBlackFrames + 1 else 0
                val isBlackScreenExit = combatConsecBlackFrames >= 2
                val isDefinitiveNonBattle = detectedScreen != null && detectedScreen in COMBAT_DEFINITIVE_EXIT_SCREENS
                val isSettlementOrPopup = detectedScreen != null && detectedScreen in COMBAT_SETTLEMENT_OR_POPUP_SCREENS
                val activeRect = detectActiveViewport(rgba, fw, fh)
                val hudPresentNow = if (!isBlackFrame) probeBattleHudLite(rgba, fw, fh, activeRect) else false
                val driverAwaitingRadial = combatDriver?.isAwaitingRadialProbe() == true
                if (driverAwaitingRadial) {
                    if (combatRadialProbeStartMonoMs == 0L) {
                        combatRadialProbeStartMonoMs = captured.monoMs
                    }
                } else {
                    combatRadialProbeStartMonoMs = 0L
                }
                val radialProbeWithinCap = driverAwaitingRadial &&
                    (captured.monoMs - combatRadialProbeStartMonoMs) in 0L..COMBAT_RADIAL_PROBE_MAX_MS
                val radialProbePass = wasInBattle &&
                    !externalDanger &&
                    !isDefinitiveNonBattle &&
                    detectedScreen != "battle_pause" &&
                    !isBlackFrame &&
                    radialProbeWithinCap

                // 战斗态 / 暂停保态 / 明确退场状态机：
                // 1) 高危红线（externalDanger）：严格 1 帧零延迟硬熔断（绝不防抖）；
                // 2) 非高危明确离战页（如结算/home）：2 帧防抖——第 1 帧立即暂停冻结并取消在途手势（零盲点），
                //    连续 2 帧确认离战才彻底退场并触发下次 resync(true)，避免技能亮标单帧误判丢弃 h_mem 与站位；
                // 3) 连续 >=2 帧黑屏：彻底退场；单帧黑屏先冻结不重置；
                // 4) 手势门控（0 帧）：仅 battle_running 或演习态（detectedScreen==null && hudPresentNow）允许发射手势。
                var inBattle = false
                var battlePaused = false
                var definitiveExit = false
                when {
                    externalDanger -> {
                        combatBattleGraceFrames = 0
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = false
                        definitiveExit = true
                    }
                    isBlackScreenExit -> {
                        combatBattleGraceFrames = 0
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = false
                        definitiveExit = true
                    }
                    isDefinitiveNonBattle -> {
                        if (wasInBattle) {
                            combatDefinitiveExitStreak += 1
                            // 结算页/确认弹窗（AGENTS.md #3）严禁放行在途手势且固定 2 帧退场；
                            // 仅对非结算/非弹窗误判（如 home/loading/squad）在战斗 HUD 仍在屏幕上时抬高至 5 帧（1.25s）。
                            val exitThreshold = if (hudPresentNow && !isSettlementOrPopup) 5 else 2
                            if (combatDefinitiveExitStreak >= exitThreshold) {
                                combatBattleGraceFrames = 0
                                combatDefinitiveExitStreak = 0
                                combatPausedInBattle = false
                                definitiveExit = true
                            } else if (hudPresentNow && gestureBusy && !isSettlementOrPopup) {
                                // HUD 仍在且手势在途时的非结算/非弹窗早期误判毛刺：不取消在途手势、不调 onBattlePause()；
                                // 保持 inBattle = true、battlePaused = false，由下方 allowGestures = false 禁止发射任何新手势。
                                inBattle = true
                                battlePaused = false
                            } else {
                                // 结算页/弹窗无条件第 1 帧暂停冻结并取消在途手势（零盲点），其余非高危离战防抖保态等待确认
                                inBattle = true
                                battlePaused = true
                            }
                        } else {
                            combatBattleGraceFrames = 0
                            combatDefinitiveExitStreak = 0
                            combatPausedInBattle = false
                            definitiveExit = true
                        }
                    }
                    wasInBattle && isBlackFrame -> {
                        // 单帧黑屏（第 1 帧）先冻结不重置；若下一帧继续黑屏则由 isBlackScreenExit 触发彻底重置
                        combatDefinitiveExitStreak = 0
                        inBattle = true
                        battlePaused = true
                    }
                    detectedScreen == "battle_running" && (wasInBattle || hudPresentNow) -> {
                        // 首入战必须确认真实战斗 HUD（[1X/2X]/[||]/DP）已出现，杜绝把暗色 "OPERATION 0-1" 加载屏当 t=0 入战
                        combatBattleGraceFrames = 4
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = false
                        inBattle = true
                    }
                    !wasInBattle && detectedScreen == null && hudPresentNow -> {
                        // 演习红标/1X 导致 UiEncoder 返回 null 时，只要三点战斗 HUD 同时就绪亦可干净入战
                        combatBattleGraceFrames = 4
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = false
                        inBattle = true
                    }
                    wasInBattle && detectedScreen == "battle_pause" -> {
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = true
                        inBattle = true
                        battlePaused = true
                    }
                    wasInBattle && combatPausedInBattle -> {
                        combatDefinitiveExitStreak = 0
                        if (hudPresentNow && !externalDanger && !isDefinitiveNonBattle && detectedScreen == null) {
                            // 解除暂停恢复（battle_running 已由上游分支处理；演习/特殊顶标导致解除暂停后输出 null 但实时战斗 HUD 就绪时无缝恢复）
                            combatPausedInBattle = false
                            combatBattleGraceFrames = 4
                            inBattle = true
                        } else {
                            inBattle = true
                            battlePaused = true
                        }
                    }
                    wasInBattle -> {
                        combatDefinitiveExitStreak = 0
                        if (gestureBusy || (detectedScreen == null && hudPresentNow) || radialProbePass) {
                            // 子弹时间压暗、轮盘二阶段探测或演习红标/1X 按钮使 UiEncoder 输出 null，但战斗仍在进行
                            if (hudPresentNow) combatBattleGraceFrames = 4
                            inBattle = true
                        } else if (combatBattleGraceFrames > 1 && lastHudPresent && hudPresentNow) {
                            combatBattleGraceFrames -= 1
                            inBattle = true
                        } else {
                            // 未命中任何明确退场页且非黑屏，HUD 已消失 -> 视为暂停/覆盖弹窗，保态冻结而不清零状态
                            combatPausedInBattle = true
                            inBattle = true
                            battlePaused = true
                        }
                    }
                    else -> {
                        combatBattleGraceFrames = 0
                        combatDefinitiveExitStreak = 0
                        combatPausedInBattle = false
                        combatRadialProbeStartMonoMs = 0L
                    }
                }
                val allowGestures = !externalDanger && !isDefinitiveNonBattle && inBattle && !battlePaused && (
                    detectedScreen == "battle_running" ||
                        (detectedScreen == null && hudPresentNow) ||
                        radialProbePass
                    )

                combatDriver?.onFrame(
                    rgba = rgba,
                    width = fw,
                    height = fh,
                    nowMs = captured.monoMs,
                    externalDanger = externalDanger,
                    inBattle = inBattle,
                    detectedScreen = detectedScreen,
                    gestureBusy = gestureBusy,
                    allowGestures = allowGestures,
                    battlePaused = battlePaused,
                    definitiveExit = definitiveExit,
                    exitScreen = if (definitiveExit) detectedScreen else null,
                )

                // 低频后台提交异步 OCR（严格非阻塞，暂停期间不提交战斗 HUD OCR 且不重置 t=0 底栏状态）
                if (!externalDanger && dw != null && !battlePaused) {
                    maybeSubmitCombatOcr(
                        dw = dw,
                        rgba = rgba,
                        width = fw,
                        height = fh,
                        activeRect = activeRect,
                        nowMonoMs = captured.monoMs,
                        detectedScreen = detectedScreen,
                        inBattle = inBattle,
                        gestureBusy = gestureBusy,
                    )
                }
                return
            }

            // 2. v2 全日常流水线（ADR-0006）
            pipeline?.let { driver ->
                framesProcessed++
                rememberFrame(captured)
                ownedByRing = true
                val screen = driver.onFrame(rgba, fw, fh)
                if (screen != lastReportedScreen) {
                    lastReportedScreen = screen
                    RuntimeBus.update { it.copy(lastScreen = screen, framesProcessed = framesProcessed) }
                    RuntimeBus.log("屏幕: ${screen ?: "UNKNOWN"}")
                } else if (framesProcessed % 20L == 0L) {
                    RuntimeBus.update { it.copy(framesProcessed = framesProcessed) }
                }
                if (framesProcessed % 20L == 0L) {
                    val st = RuntimeBus.state.value
                    Log.i(
                        TAG,
                        "frame #$framesProcessed ${fw}x$fh screen=${screen ?: "UNKNOWN"} " +
                            "task=${st.activeTaskLabel}(${st.taskIndex + 1}/${st.taskTotal}) phase=${st.farmPhase}",
                    )
                }
                return
            }

            // 3. 非日常/非作战纯观察模式：仅统计捕获帧率
            framesProcessed++
            if (framesProcessed % 20L == 0L) {
                RuntimeBus.update { it.copy(framesProcessed = framesProcessed) }
            }
        } finally {
            // 未交给环形失败缓存持有时立即归还缓冲池，保持零 GC
            if (!ownedByRing) {
                framePool.recycle(rgba)
            }
        }
    }


    /**
     * 失败现场：保留最近几帧 [CapturedFrame]（自带帧宽高，旋转后落盘不再越界崩溃）。
     * 出队淘汰的帧自动归还 [framePool] 复用。
     */
    private val failRing = ArrayDeque<CapturedFrame>()
    private var failDumped = false

    private fun rememberFrame(frame: CapturedFrame) {
        failRing.addLast(frame)
        while (failRing.size > FAIL_RING_FRAMES) {
            framePool.recycle(failRing.removeFirst().rgba)
        }
    }

    private fun clearFailRing() {
        while (failRing.isNotEmpty()) {
            framePool.recycle(failRing.removeFirst().rgba)
        }
    }

    private fun dumpPipelineFailureContext(tick: uniffi.mower_core.EngineTick) {
        if (failDumped) return
        failDumped = true
        runCatching {
            val dir = getExternalFilesDir(null) ?: return
            val stamp = java.text.SimpleDateFormat("MMdd_HHmmss", java.util.Locale.US)
                .format(java.util.Date())
            var n = 0
            for ((i, frame) in failRing.withIndex()) {
                dumpFrameAs(frame.rgba, frame.width, frame.height, "fail_${stamp}_$i.png")
                n++
            }
            val txt = java.io.File(dir, "fail_$stamp.txt")
            txt.writeText(
                buildString {
                    appendLine("engine=v2 task=${tick.taskId}(${tick.taskIndex + 1u}/${tick.taskTotal})")
                    appendLine("screen=${tick.screen ?: "UNKNOWN"} sanity=${tick.sanity}")
                    appendLine("stop=${tick.stop ?: "-"}")
                    appendLine("hint=${tick.stopHint ?: "-"}")
                    appendLine("note=${tick.note}")
                    appendLine("attentions=${tick.attentions.size}")
                    appendLine("frames=$n (最近 $FAIL_RING_FRAMES 帧)")
                },
            )
            val eventJsonl = pipeline?.exportEventLogJsonl().orEmpty()
            if (eventJsonl.isNotEmpty()) {
                java.io.File(dir, "fail_${stamp}_events.jsonl").writeText(eventJsonl)
            }
            Log.i(TAG, "v2 失败现场已落盘 → ${txt.absolutePath}（$n 帧 + events.jsonl）")
            RuntimeBus.log("失败现场已落盘：fail_$stamp.txt + $n 帧 + events.jsonl")
            RuntimeBus.update { it.copy(lastDumpPath = txt.absolutePath) }
        }.onFailure { Log.w(TAG, "dumpPipelineFailureContext failed: ${it.message}") }
    }

    /** 与 [dumpFrame] 同源，但可指定文件名（失败落帧用）。 */
    private fun dumpFrameAs(rgba: ByteArray, w: Int, h: Int, name: String) {
        runCatching {
            val bmp = android.graphics.Bitmap.createBitmap(w, h, android.graphics.Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(java.nio.ByteBuffer.wrap(rgba))
            val f = java.io.File(getExternalFilesDir(null), name)
            java.io.FileOutputStream(f).use { bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 90, it) }
            bmp.recycle()
        }.onFailure { Log.w(TAG, "dumpFrameAs($name) failed: ${it.message}") }
    }
    /** 诊断用：把帧写成 PNG 到 app 私有目录，宿主机可 adb pull 比对。 */
    private fun dumpFrame(rgba: ByteArray, w: Int, h: Int, n: Long) {
        runCatching {
            val bmp = android.graphics.Bitmap.createBitmap(w, h, android.graphics.Bitmap.Config.ARGB_8888)
            val buf = java.nio.ByteBuffer.wrap(rgba)
            bmp.copyPixelsFromBuffer(buf)
            val f = java.io.File(getExternalFilesDir(null), "frame_$n.png")
            java.io.FileOutputStream(f).use { bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 90, it) }
            Log.i(TAG, "dumpFrame → ${f.absolutePath}")
            RuntimeBus.update { it.copy(lastDumpPath = f.absolutePath) }
            RuntimeBus.log("转储帧 #$n → ${f.name}")
            bmp.recycle()
            dumpWaitPath = f.absolutePath
        }.onFailure {
            Log.w(TAG, "dumpFrame failed: ${it.message}")
            dumpWaitPath = null
        }
        dumpWaitLatch?.countDown()
        dumpWaitLatch = null
    }

    /**
     * 帧率档位执行（plan §3.5）。档位由 Rust FSM 决定（转移即下发），
     * Kotlin 只负责落地：改节流间隔 + setFrameRate hint（API 31+）。
     */
    private fun applyFrameRate(mode: uniffi.mower_core.FrameRateMode) {
        // 档位语义在 Rust 决定，具体毫秒值在此落地（与 farm.rs interval_ms 对齐）
        val target = when (mode) {
            uniffi.mower_core.FrameRateMode.LOW -> FRAME_INTERVAL_LOW_MS
            uniffi.mower_core.FrameRateMode.IDLE -> FRAME_INTERVAL_IDLE_MS
            else -> FRAME_INTERVAL_LOW_MS
        }
        if (target == frameIntervalMs) return
        frameIntervalMs = target
        val fps = if (target >= 1000L) 1f else 4f
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            runCatching {
                imageReader?.surface?.setFrameRate(fps, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT)
            }
        }
        Log.i(TAG, "frame rate → ${fps}fps (interval=${target}ms, mode=$mode)")
    }

    /**
     * 非阻塞等待游戏前台：每 500ms 检查一次，就绪后回调 [onReady]。
     * 检测走「无障碍前台包名 + ActivityManager + 屏幕旋转」三信号，任一命中即就绪。
     *
     * 旋转信号是最可靠的一条：真机上 MIUI 会反复重绑无障碍服务，事件路径
     * （currentPackage）与 windows 主动探测都会长期为 false，导致每次建流都白等
     * 满超时；而游戏强制横屏，屏幕从竖屏转横屏就是「游戏已接管屏幕」的直接证据，
     * 且完全不走无障碍/权限。
     */
    private fun pollGameReady(gamePkg: String, deadline: Long, onReady: () -> Unit) {
        pendingGamePollRunnable?.let { captureHandler.removeCallbacks(it) }
        pendingGamePollRunnable = null
        Log.i(TAG, "pollGameReady start pkg=$gamePkg")
        var started = false
        val check = object : Runnable {
            override fun run() {
                if (started || destroyed) return
                val byA11y = dev.j4ger.mower.GameLauncher.isForeground(gamePkg)
                val byAm = isForegroundViaAm(gamePkg)
                val byRotation = isLandscape()
                Log.d(TAG, "poll: a11y=$byA11y am=$byAm landscape=$byRotation pkg=$gamePkg")
                if (byA11y || byAm || byRotation) {
                    started = true
                    pendingGamePollRunnable = null
                    Log.i(TAG, "game foreground ready (a11y=$byA11y am=$byAm landscape=$byRotation)")
                    RuntimeBus.update { it.copy(message = "游戏已就绪，开始除草") }
                    RuntimeBus.log("游戏已前台就绪（a11y=$byA11y am=$byAm 横屏=$byRotation），${ORIENTATION_SETTLE_MS}ms 后建流")
                    captureHandler.postDelayed({
                        if (destroyed) return@postDelayed
                        onReady()
                    }, ORIENTATION_SETTLE_MS)
                    return
                }
                if (System.currentTimeMillis() >= deadline) {
                    started = true
                    pendingGamePollRunnable = null
                    Log.w(TAG, "game not foreground within timeout, continue anyway")
                    RuntimeBus.update { it.copy(message = "游戏未就绪，仍继续尝试") }
                    onReady()
                    return
                }
                captureHandler.postDelayed(this, 500)
            }
        }
        pendingGamePollRunnable = check
        captureHandler.postDelayed(check, 500)
    }

    /** 屏幕是否已转为横屏（游戏接管屏幕的判据，不依赖无障碍）。 */
    private fun isLandscape(): Boolean {
        val dm = getSystemService(android.hardware.display.DisplayManager::class.java) ?: return false
        val rot = dm.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.rotation ?: return false
        return rot == android.view.Surface.ROTATION_90 || rot == android.view.Surface.ROTATION_270
    }

    /** ActivityManager 兜底判断（无障碍事件可能漏）。 */
    private fun isForegroundViaAm(pkg: String): Boolean {
        val am = getSystemService(android.app.ActivityManager::class.java) ?: return false
        @Suppress("DEPRECATION")
        val tasks = am.getRunningTasks(1)
        return tasks.firstOrNull()?.topActivity?.packageName == pkg
    }

    /**
     * 农场 Action 执行。统一在入口检查无障碍通道可用性（涵盖 Tap / Swipe / Back 全部动作），
     * 避免以往仅 Tap 判空导致 Swipe/Back 静默丢弃。
     */
    private fun dispatchFarmAction(action: Action) {
        if (action !is Action.Tap && action !is Action.Swipe && action != Action.Back) return
        val service = MowerAccessibilityService.instance
        if (service == null) {
            onAccessibilityUnavailable(action.toString())
            return
        }
        val px = { v: Double, base: Int -> Math.round(v * base).toInt() }
        // 在无障碍执行前发射日常超轻落点/滑动意图提示（650ms 自动淡出，不遮挡操作）
        emitDailyActionHint(action)
        when (action) {
            is Action.Tap -> {
                service.tap(px(action.x, displayWidth), px(action.y, displayHeight))
                RuntimeBus.update { it.copy(tapsDispatched = it.tapsDispatched + 1) }
            }
            is Action.Swipe -> {
                service.swipe(
                    px(action.x0, displayWidth), px(action.y0, displayHeight),
                    px(action.x1, displayWidth), px(action.y1, displayHeight), action.ms,
                )
                RuntimeBus.update { it.copy(tapsDispatched = it.tapsDispatched + 1) }
            }
            Action.Back -> service.globalBack()
            else -> Unit
        }
    }

    /** 为日常自动化动作投影超轻幽灵提示（仅 WorkMode.DAILY 且开关开启时生效）。 */
    private fun emitDailyActionHint(action: Action) {
        val state = RuntimeBus.state.value
        if (state.workMode != WorkMode.DAILY || !state.dailyActionOverlay) return
        val nowMono = SystemClock.elapsedRealtime()
        val shortContext = extractDailyShortHint(state)
        when (action) {
            is Action.Tap -> {
                val nx = action.x.toFloat().coerceIn(0f, 1f)
                val ny = action.y.toFloat().coerceIn(0f, 1f)
                val r = 0.015f
                val target = NormRectUi(
                    x0 = (nx - r).coerceIn(0f, 1f),
                    y0 = (ny - r).coerceIn(0f, 1f),
                    x1 = (nx + r).coerceIn(0f, 1f),
                    y1 = (ny + r).coerceIn(0f, 1f),
                )
                val label = if (shortContext.isNotEmpty()) "点 · $shortContext" else "点击"
                RuntimeBus.updateCombatHud {
                    CombatHudState(
                        active = true,
                        dryRun = false,
                        minimalOverlay = true,
                        badgeText = label,
                        radialTarget = target,
                        timestampMs = nowMono,
                    )
                }
            }
            is Action.Swipe -> {
                val arrow = NormArrowUi(
                    x1 = action.x0.toFloat().coerceIn(0f, 1f),
                    y1 = action.y0.toFloat().coerceIn(0f, 1f),
                    x2 = action.x1.toFloat().coerceIn(0f, 1f),
                    y2 = action.y1.toFloat().coerceIn(0f, 1f),
                )
                val label = if (shortContext.isNotEmpty()) "滑 · $shortContext" else "滑 · 翻页"
                RuntimeBus.updateCombatHud {
                    CombatHudState(
                        active = true,
                        dryRun = false,
                        minimalOverlay = true,
                        badgeText = label,
                        dragArrow = arrow,
                        timestampMs = nowMono,
                    )
                }
            }
            Action.Back -> {
                RuntimeBus.updateCombatHud {
                    CombatHudState(
                        active = true,
                        dryRun = false,
                        minimalOverlay = true,
                        badgeText = "← 返回",
                        timestampMs = nowMono,
                    )
                }
            }
            else -> Unit
        }
    }

    /** 从当前日常任务/识别屏提取 2–8 字精炼动作意图短标，避免落点气泡过长遮挡画面。 */
    private fun extractDailyShortHint(state: dev.j4ger.mower.RuntimeState): String {
        val rawNote = state.message.substringBefore(" [sim=").trim()
        val screen = state.lastScreen.orEmpty()
        return when {
            screen == "stage_detail" -> "开始行动"
            screen == "squad_prep" -> "确认编队"
            screen.startsWith("battle_result") || screen == "level_up" -> "关闭结算"
            screen == "mail_inbox" -> "领取邮件"
            screen == "missions_daily" || screen == "missions_weekly" -> "领取任务"
            screen == "recruit_main" || screen == "recruit_config" -> "公开招募"
            screen == "base_overview" -> "基建待办"
            screen == "credit_mall" -> "信用采购"
            screen == "home" && state.activeTaskLabel.isNotBlank() -> state.activeTaskLabel.take(6)
            rawNote.isNotEmpty() && rawNote != "帧流已建立" && rawNote != "待命" -> {
                rawNote.substringAfter("：").substringAfter(":").trim().take(8)
            }
            state.activeTaskLabel.isNotBlank() -> state.activeTaskLabel.take(6)
            else -> ""
        }
    }

    /** 作战 AI 多步手势派发：双重 Dry-Run 硬锁 + 统一无障碍判空保护。 */
    private fun dispatchCombatSteps(steps: List<GestureStep>, requestedDryRun: Boolean) {
        val state = RuntimeBus.state.value
        val effectiveDryRun = requestedDryRun || state.combatExecMode != CombatExecMode.TAKEOVER
        val service = MowerAccessibilityService.instance
        if (service == null) {
            if (!effectiveDryRun) {
                combatDriver?.onGestureCancelled()
                onAccessibilityUnavailable("combat(${steps.size} steps)")
            }
            return
        }
        val accepted = service.dispatchCombatSteps(
            steps = steps,
            meta = viewportMeta,
            dryRun = effectiveDryRun,
            logDryRun = state.combatLogDryRunGestures,
        )
        // 若主动接管手势被执行器拒绝（冷却/坐标/忙冲突），立刻清零 Rust 侧子弹时间与相机回正锁，避免空等 ~700ms
        if (!effectiveDryRun && !accepted) {
            combatDriver?.onGestureCancelled()
        }
    }

    /** 非致命手势取消（模式切换、离战边沿、后端热重建）：只取消在途手势，绝不锁存 FAIL_SAFE。 */
    private fun handleCombatCancelGesturesOnly(reason: String) {
        MowerAccessibilityService.instance?.cancelPendingGestures(reason)
        combatDriver?.onGestureCancelled()
        Log.i(TAG, "Combat gestures cancelled (non-fatal): $reason")
    }

    /**
     * 作战引擎 1 帧致命熔断：立即取消手势、降级 DRY_RUN、切 FAIL_SAFE、清空 HUD、
     * 摘除 Surface 并停止轮询（永不自动恢复，必须由用户人工重启/确认）。
     */
    private fun handleCombatFatalFailSafe(reason: String) {
        MowerAccessibilityService.instance?.cancelPendingGestures("combat_fail_safe")
        combatFailSafeLatched = true
        cancelAutoResume()
        ensurePollingSchedule()
        syncSurfaceAttachment()
        RuntimeBus.clearCombatHud()
        Log.e(TAG, "Combat FAIL_SAFE latched: $reason")
        RuntimeBus.log("作战安全熔断停机：$reason")
        RuntimeBus.update {
            it.copy(
                combatExecMode = CombatExecMode.DRY_RUN,
                border = BorderMode.FAIL_SAFE,
                stopReason = "COMBAT_FAIL_SAFE",
                stopHint = reason,
                lastGestureStatus = "熔断停机：$reason",
                message = "作战熔断：$reason",
            )
        }
        MowerPrefs.saveConfig(this, RuntimeBus.state.value)
        runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.FAIL_SAFE) }
        updateNotification()
    }

    private fun onAccessibilityUnavailable(actionDesc: String) {
        if (!a11yWasDown) {
            a11yWasDown = true
            Log.w(TAG, "$actionDesc dropped: accessibility 不可用 → 摘除表面并暂停动作")
            RuntimeBus.update {
                it.copy(message = "无障碍服务不可用，已暂停——请在设置中重新启用")
            }
            RuntimeBus.log("动作丢弃：无障碍不可用 → 摘除表面并暂停（$actionDesc）")
        }
        syncSurfaceAttachment()
        pipeline?.pause()
        combatDriver?.setForeground(false)
        RuntimeBus.clearCombatHud()
        ensurePollingSchedule()
    }

    /** 手动转储下一帧（调试页 / CLI dump 命令）。 */
    fun dumpNextFrame() {
        dumpRequested = true
        RuntimeBus.log("已请求转储下一帧")
    }

    /** 同步请求并等待下一帧落盘，供 Debug 广播 `cmd=dump --ez sync true` 直接返回路径（绝不在捕获线程调用）。 */
    fun dumpNextFrameSync(timeoutMs: Long = 2_000L): String? {
        if (destroyed || projection == null || interactivePaused || screenOff || targetBackgrounded || combatFailSafeLatched) {
            return null
        }
        val latch = CountDownLatch(1)
        dumpWaitPath = null
        dumpWaitLatch = latch
        dumpRequested = true
        RuntimeBus.log("已请求同步转储下一帧")
        val ok = runCatching { latch.await(timeoutMs.coerceIn(200L, 5_000L), TimeUnit.MILLISECONDS) }
            .getOrDefault(false)
        if (!ok) {
            if (dumpWaitLatch === latch) dumpWaitLatch = null
            return null
        }
        return dumpWaitPath
    }

    /** 解除作战熔断锁存并强制重同步恢复捕获（仅供调试广播 `cmd=clear_fail_safe` 使用，保持 DRY_RUN 安全起步）。 */
    private fun clearFailSafeInternal() {
        if (destroyed) return
        combatFailSafeLatched = false
        interactivePaused = false
        cancelAutoResume()
        RuntimeBus.update {
            it.copy(
                combatExecMode = CombatExecMode.DRY_RUN,
                border = BorderMode.MOWING,
                stopReason = null,
                stopHint = null,
                interactive = false,
                message = "已解除熔断锁存并重同步（预演态）",
            )
        }
        MowerPrefs.saveConfig(this, RuntimeBus.state.value)
        syncSurfaceAttachment()
        resyncAllEngines(resetCombatMemory = true)
        val fg = !screenOff && !targetBackgrounded && !a11yWasDown
        pipeline?.setForeground(fg)
        combatDriver?.setForeground(fg)
        runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.MOWING) }
        ensurePollingSchedule()
        updateNotification()
        RuntimeBus.log("CLI：已解除熔断锁存并重同步")
        Log.i(TAG, "clearFailSafeInternal: latch cleared and resynced (fg=$fg)")
    }

    /** 热更新日常计划：严格投递回 captureHandler 串行执行，杜绝跨线程操作 failRing / framePool。 */
    fun reloadFarm() {
        if (destroyed) return
        captureHandler.post { reloadFarmInternal() }
    }

    private fun reloadFarmInternal() {
        if (destroyed) return
        val v2 = pipeline
        if (v2 == null) {
            RuntimeBus.log("热更失败：日常引擎未运行")
            return
        }
        failDumped = false
        clearFailRing()
        attentionNotified = false
        historyRecorded = false
        val planJson = dev.j4ger.mower.core.PipelineDriver.buildPlanJson(RuntimeBus.state.value)
        if (v2.updatePlan(planJson)) {
            val summary = v2.summary()
            RuntimeBus.update {
                it.copy(
                    assetSummary = summary,
                    stopReason = null,
                    stopHint = null,
                    border = BorderMode.MOWING,
                    farmPhase = "nav",
                    attentions = emptyList(),
                    taskReports = emptyList(),
                )
            }
            runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.MOWING) }
            Log.i(TAG, "v2 pipeline hot-reloaded (shadow=${RuntimeBus.state.value.uiShadowMode})")
        } else {
            RuntimeBus.log("热更失败：日常计划 JSON 无效")
        }
    }

    // ---------- INTERACTIVE：展开即暂停（plan §4.2） ----------

    private fun enterInteractiveInternal(
        reasonMessage: String = "除草机已暂停——收起面板继续工作",
        fromHumanTouch: Boolean = false,
    ) {
        if (destroyed || !RuntimeBus.state.value.capturing || interactivePaused) return
        interactivePaused = true
        ensurePollingSchedule()
        // 帧流关断：摘掉 VirtualDisplay 的 surface（绝不 release 重建）
        syncSurfaceAttachment()
        MowerAccessibilityService.instance?.cancelPendingGestures("enter_interactive")
        RuntimeBus.clearCombatHud()
        val cur = RuntimeBus.state.value
        RuntimeBus.update {
            it.copy(interactive = true, message = reasonMessage)
        }
        RuntimeBus.log("INTERACTIVE：帧流关断 + 手势取消（$reasonMessage）")
        Log.i(TAG, "INTERACTIVE: frame flow off, gestures cancelled ($reasonMessage, human=$fromHumanTouch)")
        // 人工触屏让权打断或处于作战接管态时，严禁 10 分钟后静默自动复活抢控
        val suppressAutoResume = fromHumanTouch ||
            (cur.workMode == WorkMode.COMBAT_AI && cur.combatExecMode == CombatExecMode.TAKEOVER)
        if (suppressAutoResume) {
            cancelAutoResume()
        } else {
            scheduleAutoResume()
        }
    }

    private fun resumeFromInteractiveInternal() {
        if (destroyed) return
        if (!interactivePaused && !RuntimeBus.state.value.interactive) return
        // 安全锁：终态或 FAIL_SAFE 熔断态禁止经由面板收起或定时器自动复活
        val cur = RuntimeBus.state.value
        val isDailyTerminal = pipeline?.isTerminal() == true && cur.workMode == WorkMode.DAILY
        if (combatFailSafeLatched || isDailyTerminal || cur.border == BorderMode.FAIL_SAFE) {
            Log.w(TAG, "resumeFromInteractive refused: engine is in terminal/FAIL_SAFE state")
            RuntimeBus.log("当前处于停机/熔断终态，请确认处理后重新启动")
            cancelAutoResume()
            return
        }
        interactivePaused = false
        cancelAutoResume()
        syncSurfaceAttachment()
        resyncAllEngines(resetCombatMemory = false)
        combatDriver?.setForeground(!screenOff && !targetBackgrounded && !a11yWasDown)
        nextPollMonoMs = 0L
        RuntimeBus.update { it.copy(interactive = false, message = "已恢复（重同步）") }
        RuntimeBus.log("恢复运行：surface 挂回 + 状态重同步")
        Log.i(TAG, "resume: surface reattached, core resynced")
        ensurePollingSchedule()
    }

    /** 运行期同步作战模式 / 预演接管档位 / 记忆配置（严格在捕获线程串行化）。 */
    private fun syncCombatModeInternal() {
        if (destroyed || projection == null) return
        var state = RuntimeBus.state.value
        if (state.workMode == WorkMode.COMBAT_AI) {
            if (dangerWatchPipeline == null) {
                dangerWatchPipeline = buildDangerWatchPipeline()
            }
            state = enforceDangerSentinelForCombat(state)
            if (combatDriver == null) {
                initEnginesForCurrentMode()
            } else {
                combatDriver?.syncMode(state)
                // 运行期间目标关卡若发生变更，立即热同步关卡地形预设至视觉状态估计器
                val desiredStage = state.targetStage.trim().uppercase(java.util.Locale.US).ifBlank { "1-7" }
                if (combatDriver?.currentStageCode != desiredStage) {
                    combatDriver?.setStage(this, desiredStage)
                }
            }
        } else if (combatDriver != null) {
            initEnginesForCurrentMode()
        }
        updateNotification()
    }

    /** 消费后台已完成的作战异步 OCR 批次（严格匹配当前 screen_epoch，零阻塞 4 FPS 循环）。 */
    private fun pollCombatOcrResults(dw: dev.j4ger.mower.core.PipelineDriver) {
        val batches = dw.pollOcrBatches()
        if (batches.isEmpty()) return
        val curEpoch = dw.currentScreenEpoch()
        for (batch in batches) {
            if (batch.screenEpoch.toLong() != curEpoch) continue
            when (batch.key) {
                "combat_stage" -> {
                    for (line in batch.lines) {
                        if (line.score < 0.72f || line.text.isBlank()) continue
                        val code = CombatGameDataCatalog.matchStageCodeFromOcr(this, line.text)
                        if (code != null && code != combatDriver?.currentLoadedStageCode()) {
                            Log.i(TAG, "Combat OCR auto-detected stage: $code (raw='${line.text}', score=${"%.2f".format(line.score)})")
                            RuntimeBus.update { it.copy(targetStage = code) }
                            combatDriver?.setStage(this, code)
                            break
                        }
                    }
                }
                "combat_squad" -> {
                    val batchEpoch = batch.screenEpoch.toLong()
                    if (batchEpoch != squadScanEpoch) {
                        squadScanEpoch = batchEpoch
                        squadScanAttempts = 0
                        lastSquadScanSubmitMs = 0L
                        expectedOccupiedCards = 0
                        accumulatedSquadCards.clear()
                        pendingSquadProbesByTs.clear()
                        lastSquadDhashProbeMs = 0L
                        lastSquadDhashSnapshot = emptyMap()
                    }
                    val batchTs = batch.capturedAtMs.toLong()
                    val probes = pendingSquadProbesByTs[batchTs]
                        ?: pendingSquadProbesByTs.values.lastOrNull()
                        ?: emptyMap()
                    var matchedThisBatch = 0
                    var mergedImproved = false
                    for (line in batch.lines) {
                        val cardIdx = line.tag.removePrefix("c").toIntOrNull() ?: continue
                        if (line.score < 0.55f || line.text.isBlank()) continue
                        val probe = probes[cardIdx]
                        val classRgb = probe?.let {
                            Triple(
                                it.classR.toInt(),
                                it.classG.toInt(),
                                it.classB.toInt(),
                            )
                        }
                        val op = CombatGameDataCatalog.matchOperator(this, line.text, classRgb) ?: continue
                        val card = CombatGameDataCatalog.ScannedSquadCard(
                            cardIndex = cardIdx,
                            op = op,
                            eliteTier = probe?.eliteTier?.toInt() ?: 0,
                            portraitDhash = probe?.portraitDhash?.toLong(),
                            portraitRgb = probe?.let {
                                Triple(
                                    it.portraitR.toInt(),
                                    it.portraitG.toInt(),
                                    it.portraitB.toInt(),
                                )
                            },
                            classRgb = classRgb,
                            ocrScore = line.score,
                        )
                        matchedThisBatch++
                        val prev = accumulatedSquadCards[cardIdx]
                        if (prev == null || card.ocrScore > prev.ocrScore) {
                            accumulatedSquadCards[cardIdx] = card
                            mergedImproved = true
                        }
                    }
                    if (mergedImproved && accumulatedSquadCards.isNotEmpty()) {
                        val stageCode = combatDriver?.currentLoadedStageCode()
                            ?.takeIf { it.isNotEmpty() }
                            ?: RuntimeBus.state.value.targetStage
                        val maxSlots = combatDriver?.maxSquadSlots() ?: 8
                        val mergedList = accumulatedSquadCards.values.toList()
                        val sel = CombatGameDataCatalog.buildSmartSquadPresetsJson(this, mergedList, stageCode, maxSlots)
                        if (sel != null) {
                            combatDriver?.setSquadPresets(sel.presetsJson, sel.selectedNames)
                        }
                        val rawPreview = batch.lines.joinToString(",") { "${it.tag}='${it.text}'" }
                        Log.i(
                            TAG,
                            "Combat squad OCR merged ${accumulatedSquadCards.size}/${expectedOccupiedCards.coerceAtLeast(batch.lines.size)} (batch=$matchedThisBatch/${batch.lines.size}, try=$squadScanAttempts/$COMBAT_SQUAD_SCAN_MAX_ATTEMPTS): $rawPreview",
                        )
                    } else if (matchedThisBatch == 0) {
                        val preview = batch.lines.joinToString(",") { "${it.tag}='${it.text}'(${"%.2f".format(it.score)})" }
                        Log.i(TAG, "Combat squad OCR returned 0 matched ops (lines=${batch.lines.size}, try=$squadScanAttempts/$COMBAT_SQUAD_SCAN_MAX_ATTEMPTS): $preview")
                    }
                }
                "combat_hud" -> {
                    var parsedDp: Float? = null
                    var parsedKills: Int? = null
                    var parsedTotal: Int? = null
                    var parsedLife: Int? = null
                    for (line in batch.lines) {
                        val txt = line.text.trim()
                        if (txt.isEmpty()) continue
                        when (line.tag) {
                            "dp" -> {
                                if (line.score >= 0.85f && txt.matches(COMBAT_DP_REGEX)) {
                                    val dp = txt.toIntOrNull()
                                    if (dp != null && dp in 0..99) {
                                        parsedDp = dp.toFloat()
                                    }
                                }
                            }
                            "kills" -> {
                                if (line.score >= 0.70f) {
                                    val m = COMBAT_KILLS_REGEX.find(txt)
                                    val k = m?.groupValues?.getOrNull(1)?.toIntOrNull()
                                    val tot = m?.groupValues?.getOrNull(2)?.toIntOrNull()
                                    if (k != null && tot != null && tot in 1..999 && k in 0..tot) {
                                        parsedKills = k
                                        parsedTotal = tot
                                    }
                                }
                            }
                            "life" -> {
                                if (line.score >= 0.75f) {
                                    val m = COMBAT_LIFE_REGEX.find(txt)
                                    val lf = m?.groupValues?.getOrNull(1)?.toIntOrNull()
                                    if (lf != null && lf in 0..99) {
                                        parsedLife = lf
                                    }
                                }
                            }
                        }
                    }
                    if (parsedDp != null || parsedKills != null || parsedLife != null) {
                        combatDriver?.setOcrHudAt(
                            dp = parsedDp,
                            kills = parsedKills,
                            totalEnemies = parsedTotal,
                            life = parsedLife,
                            capturedAtMs = batch.capturedAtMs.toLong(),
                        )
                    }
                }
                "combat_dp" -> {
                    val line = batch.lines.firstOrNull() ?: continue
                    if (line.score < 0.85f) continue
                    val digits = line.text.trim()
                    if (digits.matches(COMBAT_DP_REGEX)) {
                        val dp = digits.toIntOrNull()
                        if (dp != null && dp in 0..99) {
                            combatDriver?.setOcrDpAt(dp.toFloat(), batch.capturedAtMs.toLong())
                        }
                    }
                }
                "combat_dock_costs" -> {
                    val costs = MutableList(12) { -1 }
                    var validCount = 0
                    for (line in batch.lines) {
                        val p = line.tag.removePrefix("p").toIntOrNull() ?: continue
                        if (p !in 0..11 || line.score < 0.55f) continue
                        // 过滤偶发混入的小菱形误识前缀，仅提取末 1..2 位纯数字（明日方舟干员费用 1..45）
                        val tailDigits = Regex("""(\d{1,2})$""").find(line.text.trim())?.groupValues?.get(1) ?: continue
                        val c = tailDigits.toIntOrNull() ?: continue
                        if (c in 1..45) {
                            costs[p] = c
                            validCount++
                        }
                    }
                    if (validCount >= 2) {
                        combatDriver?.setDockCostsAt(costs, batch.capturedAtMs.toLong())
                        if (validCount >= 4) {
                            combatDockCostsDone = true
                        }
                        Log.i(TAG, "Combat t=0 dock costs OCR ($validCount/12): ${costs.joinToString(",")}")
                    } else {
                        val rawPreview = batch.lines.joinToString(",") { "${it.tag}='${it.text}'(${"%.2f".format(it.score)})" }
                        Log.i(TAG, "Combat t=0 dock costs OCR weak ($validCount/12): $rawPreview")
                    }
                }
            }
        }
    }

    /** 按界面状态与防抖节流向后台 `OcrWorker` 提交作战批 OCR（100% 非阻塞）。 */
    private fun maybeSubmitCombatOcr(
        dw: dev.j4ger.mower.core.PipelineDriver,
        rgba: ByteArray,
        width: Int,
        height: Int,
        activeRect: ActiveRect,
        nowMonoMs: Long,
        detectedScreen: String?,
        inBattle: Boolean,
        gestureBusy: Boolean,
    ) {
        if (width <= 0 || height <= 0) return
        val epoch = dw.currentScreenEpoch()

        // 1) 关卡详情页：每 epoch 1 次自动识别关卡号并热切关卡预设
        if (!inBattle && detectedScreen == "stage_detail" && epoch != lastCombatStageScanEpoch) {
            val rois = buildStageCodeRois(width, height, activeRect)
            if (dw.submitOcrBatch(rgba, width, height, "combat_stage", rois, nowMonoMs)) {
                lastCombatStageScanEpoch = epoch
            }
            return
        }

        // 2) 编队页：稳定 2 帧后按每 epoch 最多 3 次（间隔 >=1000ms）提交占用卡 BatchRecRois，
        //    并持续以 ~1s 节拍探查立绘 dHash 变化以检测原地切换编队标签 1/2/3/4 并自动触发重扫。
        if (!inBattle && detectedScreen == "squad") {
            if (epoch != squadScanEpoch) {
                squadScanEpoch = epoch
                squadScanAttempts = 0
                lastSquadScanSubmitMs = 0L
                expectedOccupiedCards = 0
                accumulatedSquadCards.clear()
                pendingSquadProbesByTs.clear()
                lastSquadDhashProbeMs = 0L
                lastSquadDhashSnapshot = emptyMap()
            }
            combatSquadStableFrames = (combatSquadStableFrames + 1).coerceAtMost(10)
            val probeDue = squadScanAttempts == 0 ||
                (nowMonoMs - lastSquadDhashProbeMs) >= COMBAT_SQUAD_SCAN_RETRY_MS
            if (combatSquadStableFrames >= 2 && probeDue) {
                val (cardBoxes, nameRois) = buildSquadCardAndNameRois(width, height, activeRect)
                val probes = runCatching {
                    probeSquadCards(rgba, width.toUInt(), height.toUInt(), cardBoxes)
                }.getOrDefault(emptyList())
                val probeMap = probes.associateBy { it.index.toInt() }
                val curDhashSnapshot = probes
                    .filter { it.occupied && it.portraitDhash != 0uL }
                    .associate { it.index.toInt() to it.portraitDhash.toLong() }
                if (lastSquadDhashSnapshot.isNotEmpty() && curDhashSnapshot.isNotEmpty()) {
                    val changedCards = curDhashSnapshot.entries.count { (idx, hash) ->
                        val prevHash = lastSquadDhashSnapshot[idx]
                        prevHash == null || java.lang.Long.bitCount(prevHash xor hash) > 20
                    }
                    if (curDhashSnapshot.size != lastSquadDhashSnapshot.size || changedCards >= 2) {
                        Log.i(
                            TAG,
                            "Combat squad tab/roster change detected (prev=${lastSquadDhashSnapshot.size}, cur=${curDhashSnapshot.size}, changed=$changedCards) -> rescanning",
                        )
                        accumulatedSquadCards.clear()
                        squadScanAttempts = 0
                        lastSquadScanSubmitMs = 0L
                        expectedOccupiedCards = 0
                        pendingSquadProbesByTs.clear()
                    }
                }
                if (curDhashSnapshot.isNotEmpty()) {
                    lastSquadDhashSnapshot = curDhashSnapshot
                }
                lastSquadDhashProbeMs = nowMonoMs

                val occupiedCount = probes.count { it.occupied }
                if (occupiedCount > expectedOccupiedCards) {
                    expectedOccupiedCards = occupiedCount
                }
                val allOccupiedMatched = expectedOccupiedCards > 0 && accumulatedSquadCards.size >= expectedOccupiedCards
                val intervalOk = squadScanAttempts == 0 || (nowMonoMs - lastSquadScanSubmitMs) >= COMBAT_SQUAD_SCAN_RETRY_MS
                if (!allOccupiedMatched && squadScanAttempts < COMBAT_SQUAD_SCAN_MAX_ATTEMPTS && intervalOk) {
                    // 仅把检测为已占用（或全部，若探针未命中）卡片送入 OCR，节省无效识别耗时
                    val activeNameRois = nameRois.filterIndexed { idx, _ ->
                        probeMap[idx]?.occupied != false
                    }
                    if (activeNameRois.isNotEmpty() &&
                        dw.submitOcrBatch(rgba, width, height, "combat_squad", activeNameRois, nowMonoMs)
                    ) {
                        squadScanAttempts += 1
                        lastSquadScanSubmitMs = nowMonoMs
                        pendingSquadProbesByTs[nowMonoMs] = probeMap
                        while (pendingSquadProbesByTs.size > 4) {
                            val oldestKey = pendingSquadProbesByTs.keys.firstOrNull() ?: break
                            pendingSquadProbesByTs.remove(oldestKey)
                        }
                    }
                }
            }
            return
        } else {
            combatSquadStableFrames = 0
        }

        if (!inBattle) {
            combatDockCostsDone = false
            combatDockCostsAttempts = 0
            lastCombatDockCostsMonoMs = 0L
        }

        // 3) 战斗开局 t=0（等战斗 HUD 亮起后按每局最多 4 次重试，避免切场过渡帧或单帧失焦吞掉 1-shot）：
        //    批扫底栏 12 卡右上角真实 DP 数字用于高精度二分图绑定（自动扣除信箱/挖孔黑边）
        val hudReady = combatDriver?.isLastBattleHudPresent() == true
        if (inBattle && hudReady && !gestureBusy && !combatDockCostsDone &&
            combatDockCostsAttempts < 4 &&
            nowMonoMs - lastCombatDockCostsMonoMs >= 1_500L &&
            detectedScreen == "battle_running"
        ) {
            val dockRois = buildBattleDockCostRois(width, height, activeRect)
            if (dockRois.isNotEmpty() &&
                dw.submitOcrBatch(rgba, width, height, "combat_dock_costs", dockRois, nowMonoMs)
            ) {
                lastCombatDockCostsMonoMs = nowMonoMs
                combatDockCostsAttempts++
                return
            }
        }

        // 4) 战斗中（非手势子弹时间）：1 Hz 单批合并识别 DP + 顶栏击杀(XX/YY) + 目标生命(N)，
        //    严格遵守 OcrWorker MAX_IN_FLIGHT=2 预算且全部 ROI 均按非黑边有效视口 activeRect 投影。
        if (inBattle && !gestureBusy && nowMonoMs - lastCombatDpOcrMonoMs >= COMBAT_DP_OCR_INTERVAL_MS) {
            val hudRois = buildBattleHudRois(width, height, activeRect)
            if (hudRois.isNotEmpty() &&
                dw.submitOcrBatch(rgba, width, height, "combat_hud", hudRois, nowMonoMs)
            ) {
                lastCombatDpOcrMonoMs = nowMonoMs
            }
        }
    }

    /** 帧内去除四周纯黑信箱/刘海黑边后的有效游戏视口矩形（与 Rust `detect_active_viewport` 算法同构）。 */
    private data class ActiveRect(val x0: Int, val y0: Int, val w: Int, val h: Int)

    /** 零分配探测 RGBA 帧四周纯黑信箱黑边，避免 Waydroid/挖孔屏把战斗 OCR 裁切偏移进黑边内。 */
    private fun detectActiveViewport(rgba: ByteArray, w: Int, h: Int): ActiveRect {
        if (w < 64 || h < 64) return ActiveRect(0, 0, w, h)
        val stride = w * 4
        if (rgba.size < h * stride) return ActiveRect(0, 0, w, h)

        fun isBlackRow(y: Int): Boolean {
            val rowOff = y * stride
            val margin = w / 16
            val span = (w - 2 * margin).coerceAtLeast(1)
            for (i in 0 until 16) {
                val x = (margin + (i * span) / 16).coerceAtMost(w - 1)
                val off = rowOff + x * 4
                if ((rgba[off].toInt() and 0xFF) > 4 ||
                    (rgba[off + 1].toInt() and 0xFF) > 4 ||
                    (rgba[off + 2].toInt() and 0xFF) > 4
                ) {
                    return false
                }
            }
            return true
        }

        fun isBlackCol(x: Int, yLo: Int, yHi: Int): Boolean {
            val span = (yHi - yLo).coerceAtLeast(1)
            for (i in 0 until 12) {
                val y = (yLo + (i * span) / 12).coerceAtMost(h - 1)
                val off = y * stride + x * 4
                if ((rgba[off].toInt() and 0xFF) > 4 ||
                    (rgba[off + 1].toInt() and 0xFF) > 4 ||
                    (rgba[off + 2].toInt() and 0xFF) > 4
                ) {
                    return false
                }
            }
            return true
        }

        val maxCropY = (h * 35) / 100
        var top = 0
        while (top < maxCropY && isBlackRow(top)) top++
        var bot = h
        val minBot = (h - maxCropY).coerceAtLeast(0)
        while (bot > minBot && bot > top + 1 && isBlackRow(bot - 1)) bot--

        val maxCropX = (w * 35) / 100
        var left = 0
        while (left < maxCropX && isBlackCol(left, top, bot)) left++
        var right = w
        val minRight = (w - maxCropX).coerceAtLeast(0)
        while (right > minRight && right > left + 1 && isBlackCol(right - 1, top, bot)) right--

        val aw = (right - left).coerceAtLeast(0)
        val ah = (bot - top).coerceAtLeast(0)
        val cropped = left + (w - right) + top + (h - bot)
        return if (cropped >= 4 && aw * 100 >= w * 60 && ah * 100 >= h * 60) {
            ActiveRect(left, top, aw, ah)
        } else {
            ActiveRect(0, 0, w, h)
        }
    }

    /** 轻量 4×4 采样画面中心区域亮度 `[0.0, 1.0]`（与 Rust `estimator.rs` 黑屏切场门控同源）。 */
    private fun sampleCenterFrameLuma(rgba: ByteArray, w: Int, h: Int): Float {
        if (w < 8 || h < 8) return 0f
        val stride = w * 4
        if (rgba.size < h * stride) return 0f
        val x0 = (w * 0.15f).toInt().coerceIn(0, w - 1)
        val x1 = (w * 0.85f).toInt().coerceIn(x0 + 1, w)
        val y0 = (h * 0.20f).toInt().coerceIn(0, h - 1)
        val y1 = (h * 0.80f).toInt().coerceIn(y0 + 1, h)
        val sx = x1 - x0
        val sy = y1 - y0
        var sum = 0f
        val n = 4
        for (iy in 0 until n) {
            val py = (y0 + (iy * sy + sy / 2) / n).coerceAtMost(y1 - 1)
            val rowOff = py * stride
            for (ix in 0 until n) {
                val px = (x0 + (ix * sx + sx / 2) / n).coerceAtMost(x1 - 1)
                val off = rowOff + px * 4
                val r = (rgba[off].toInt() and 0xFF) / 255f
                val g = (rgba[off + 1].toInt() and 0xFF) / 255f
                val b = (rgba[off + 2].toInt() and 0xFF) / 255f
                sum += 0.299f * r + 0.587f * g + 0.114f * b
            }
        }
        return sum / (n * n)
    }

    /** 零拷贝轻量战斗 HUD 像素探针（与 Rust `probe_battle_hud` 同构：校验右上角 `[1X/2X]`/`[||]` 与右下角 DP 徽章）。 */
    private fun probeBattleHudLite(rgba: ByteArray, w: Int, h: Int, act: ActiveRect): Boolean {
        if (w < 64 || h < 64 || act.w <= 0 || act.h <= 0) return false
        val stride = w * 4
        if (rgba.size < h * stride) return false
        val s = kotlin.math.min(act.h.toFloat(), act.w.toFloat() * (9f / 16f))
        if (s <= 0f) return false
        val actRight = (act.x0 + act.w).toFloat()
        val actTop = act.y0.toFloat()
        val actBottom = (act.y0 + act.h).toFloat()

        fun hasWhiteHudGlyph(px0: Float, py0: Float, px1: Float, py1: Float): Boolean {
            val ix0 = px0.toInt().coerceIn(0, w - 1)
            val iy0 = py0.toInt().coerceIn(0, h - 1)
            val ix1 = px1.toInt().coerceIn(ix0 + 1, w)
            val iy1 = py1.toInt().coerceIn(iy0 + 1, h)
            val sx = ix1 - ix0
            val sy = iy1 - iy0
            var whiteHits = 0
            val n = 8
            for (iy in 0 until n) {
                val py = (iy0 + (iy * sy + sy / 2) / n).coerceAtMost(iy1 - 1)
                val rowOff = py * stride
                for (ix in 0 until n) {
                    val px = (ix0 + (ix * sx + sx / 2) / n).coerceAtMost(ix1 - 1)
                    val off = rowOff + px * 4
                    val r = (rgba[off].toInt() and 0xFF) / 255f
                    val g = (rgba[off + 1].toInt() and 0xFF) / 255f
                    val b = (rgba[off + 2].toInt() and 0xFF) / 255f
                    val luma = 0.299f * r + 0.587f * g + 0.114f * b
                    val maxC = maxOf(r, g, b)
                    val minC = minOf(r, g, b)
                    if (luma >= 0.78f && (maxC - minC) <= 0.22f) {
                        whiteHits++
                    }
                }
            }
            return whiteHits in 2..52
        }

        val hasSpeed = hasWhiteHudGlyph(
            actRight - 0.295f * s, actTop + 0.018f * s,
            actRight - 0.145f * s, actTop + 0.112f * s,
        )
        val hasPause = hasWhiteHudGlyph(
            actRight - 0.140f * s, actTop + 0.018f * s,
            actRight - 0.018f * s, actTop + 0.112f * s,
        )
        val hasDp = hasWhiteHudGlyph(
            actRight - 0.200f * s, actBottom - 0.305f * s,
            actRight - 0.012f * s, actBottom - 0.178f * s,
        )
        return hasSpeed && hasPause && hasDp
    }

    /** 构造编队页 2×6 干员卡 + 第 13 张助战卡的完整卡盒与底部白字名字条 ROI（锚定于非黑边有效视口 activeRect）。 */
    private fun buildSquadCardAndNameRois(
        width: Int,
        height: Int,
        act: ActiveRect,
    ): Pair<List<NamedOcrRoi>, List<NamedOcrRoi>> {
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val actLeft = act.x0.toFloat()
        val actTop = act.y0.toFloat()
        val actW = act.w.toFloat().coerceAtLeast(1f)
        val actH = act.h.toFloat().coerceAtLeast(1f)
        // Unity 16:9 居中参考画布锚定在 activeRect 内部，自适应挖孔/信箱黑边及 16:9 ~ 21:9 屏幕
        val s = kotlin.math.min(actH, actW * (9f / 16f))
        val canvasW = s * (16f / 9f)
        val canvasH = s
        val canvasX0 = actLeft + (actW - canvasW) * 0.5f
        val canvasY0 = actTop + (actH - canvasH) * 0.5f
        val minX = (actLeft / w).coerceIn(0f, 1f)
        val maxX = ((actLeft + actW) / w).coerceIn(minX, 1f)
        val minY = (actTop / h).coerceIn(0f, 1f)
        val maxY = ((actTop + actH) / h).coerceIn(minY, 1f)

        fun mapX(cx: Float): Float = ((canvasX0 + cx * canvasW) / w).coerceIn(minX, maxX)
        fun mapY(cy: Float): Float = ((canvasY0 + cy * canvasH) / h).coerceIn(minY, maxY)

        val cardBoxes = ArrayList<NamedOcrRoi>(13)
        val nameRois = ArrayList<NamedOcrRoi>(13)
        val cardW = 0.104f
        val colStep = 0.12083f
        val col0 = 0.0818f

        fun addCard(idx: Int, col: Int, row: Int) {
            val cx0 = col0 + col * colStep
            val cx1 = cx0 + cardW
            val cy0 = if (row == 0) 0.115f else 0.514f
            val cy1 = if (row == 0) 0.488f else 0.888f
            // 严格内缩避开卡片底部亮白边与上方技能框底边，确保半分辨率 540p 下 2 字/4 字白字均清晰
            val ny0 = if (row == 0) 0.453f else 0.854f
            val ny1 = if (row == 0) 0.483f else 0.883f

            val nx0 = mapX(cx0)
            val nx1 = mapX(cx1).coerceAtLeast((nx0 + 0.002f).coerceAtMost(maxX))
            val cy0Norm = mapY(cy0)
            val cy1Norm = mapY(cy1).coerceAtLeast((cy0Norm + 0.002f).coerceAtMost(maxY))
            val nameX0 = mapX(cx0 + cardW * 0.20f)
            val nameX1 = mapX(cx1 - cardW * 0.015f).coerceAtLeast((nameX0 + 0.002f).coerceAtMost(maxX))
            val ny0Norm = mapY(ny0)
            val ny1Norm = mapY(ny1).coerceAtLeast((ny0Norm + 0.002f).coerceAtMost(maxY))

            val tag = "c$idx"
            cardBoxes.add(NamedOcrRoi(tag = tag, x0 = nx0, y0 = cy0Norm, x1 = nx1, y1 = cy1Norm))
            nameRois.add(NamedOcrRoi(tag = tag, x0 = nameX0, y0 = ny0Norm, x1 = nameX1, y1 = ny1Norm))
        }

        var idx = 0
        for (row in 0..1) {
            for (col in 0..5) {
                addCard(idx++, col, row)
            }
        }
        // 第 13 张助战干员卡（第 7 列上行）
        addCard(idx, 6, 0)
        return cardBoxes to nameRois
    }

    /** 构造关卡详情页右侧标题区关卡代号 ROI（覆盖主线与资源/活动关右上角 `OPERATION X-Y`，自动扣除黑边）。 */
    private fun buildStageCodeRois(width: Int, height: Int, act: ActiveRect): List<NamedOcrRoi> {
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val actRight = (act.x0 + act.w).toFloat()
        val actY0 = act.y0.toFloat()
        val actH = act.h.toFloat().coerceAtLeast(1f)
        val s = kotlin.math.min(actH, act.w.toFloat() * (9f / 16f))
        val x0 = ((actRight - 0.62f * s) / w).coerceIn(0f, 1f)
        val x1 = ((actRight - 0.12f * s) / w).coerceIn(x0 + 0.02f, 1f)
        val y0a = ((actY0 + 0.095f * actH) / h).coerceIn(0f, 1f)
        val y1a = ((actY0 + 0.185f * actH) / h).coerceIn(y0a + 0.01f, 1f)
        val y0b = ((actY0 + 0.180f * actH) / h).coerceIn(0f, 1f)
        val y1b = ((actY0 + 0.280f * actH) / h).coerceIn(y0b + 0.01f, 1f)
        return listOf(
            NamedOcrRoi(tag = "s0", x0 = x0, y0 = y0a, x1 = x1, y1 = y1a),
            NamedOcrRoi(tag = "s1", x0 = x0, y0 = y0b, x1 = x1, y1 = y1b),
        )
    }

    /** 构造战斗底栏 12 张物理卡槽（p=0..11 右对齐）右上角 DP 数字区 ROI，基于有效非黑边视口与 `DockSpec::default()` 同构。 */
    private fun buildBattleDockCostRois(width: Int, height: Int, act: ActiveRect): List<NamedOcrRoi> {
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val actLeft = act.x0.toFloat()
        val actRight = (act.x0 + act.w).toFloat()
        val actBottom = (act.y0 + act.h).toFloat()
        val s = kotlin.math.min(act.h.toFloat(), act.w.toFloat() * (9f / 16f))
        val rightMarginS = 0.002f
        val bottomCenterS = 0.088f
        val slotW = 0.162f
        val slotH = 0.172f
        val stepS = slotW + 0.002f
        val out = ArrayList<NamedOcrRoi>(12)
        for (p in 0 until 12) {
            val rPx = actRight - (rightMarginS + p * stepS) * s
            val lPx = rPx - slotW * s
            if (lPx < actLeft - 1f) break
            val cy = actBottom - bottomCenterS * s
            val y0 = cy - 0.5f * slotH * s
            val y1 = cy + 0.5f * slotH * s
            // 精测实机 2400×1080（半分辨率 1200×540）：x ∈ [40%..98%] 完整包住贴右边的两位数字（如 27/18/15）
            val nx0 = ((lPx + (rPx - lPx) * 0.40f) / w).coerceIn(0f, 1f)
            val nx1 = ((lPx + (rPx - lPx) * 0.98f) / w).coerceIn(0f, 1f)
            val ny0 = ((y0 + (y1 - y0) * 0.03f) / h).coerceIn(0f, 1f)
            val ny1 = ((y0 + (y1 - y0) * 0.28f) / h).coerceIn(0f, 1f)
            if (nx1 > nx0 && ny1 > ny0) {
                out.add(NamedOcrRoi(tag = "p$p", x0 = nx0, y0 = ny0, x1 = nx1, y1 = ny1))
            }
        }
        return out
    }

    /** 构造战斗右下角纯 DP 数字框 ROI（避开左侧 ◆ 图标，按非黑边有效视口右下角锚定）。 */
    private fun buildBattleDpRoi(width: Int, height: Int, act: ActiveRect): NamedOcrRoi {
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val actRight = (act.x0 + act.w).toFloat()
        val actY0 = act.y0.toFloat()
        val actH = act.h.toFloat().coerceAtLeast(1f)
        val s = kotlin.math.min(actH, act.w.toFloat() * (9f / 16f))
        val x0 = ((actRight - 0.105f * s) / w).coerceIn(0f, 0.98f)
        val x1 = ((actRight - 0.012f * s) / w).coerceIn((x0 + 0.01f).coerceAtMost(1f), 1f)
        val y0 = ((actY0 + 0.682f * actH) / h).coerceIn(0f, 0.98f)
        val y1 = ((actY0 + 0.752f * actH) / h).coerceIn((y0 + 0.01f).coerceAtMost(1f), 1f)
        return NamedOcrRoi(tag = "dp", x0 = x0, y0 = y0, x1 = x1, y1 = y1)
    }

    /** 将右下角 DP、顶中击杀计数（`XX/YY`）与顶中目标生命点（`N`）打包进单一 `combat_hud` 批 OCR（满足 MAX_IN_FLIGHT=2）。 */
    private fun buildBattleHudRois(width: Int, height: Int, act: ActiveRect): List<NamedOcrRoi> {
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val actCenterX = act.x0.toFloat() + act.w.toFloat() * 0.5f
        val actTop = act.y0.toFloat()
        val s = kotlin.math.min(act.h.toFloat(), act.w.toFloat() * (9f / 16f))
        if (s <= 0f) return emptyList()

        val dpRoi = buildBattleDpRoi(width, height, act)
        val topY0 = ((actTop + 0.010f * s) / h).coerceIn(0f, 0.98f)
        val topY1 = ((actTop + 0.072f * s) / h).coerceIn((topY0 + 0.01f).coerceAtMost(1f), 1f)

        // 顶中战况栏左侧击杀数 XX/YY（居中偏左，避开左侧骷髅图标）
        val killsX0 = ((actCenterX - 0.132f * s) / w).coerceIn(0f, 0.98f)
        val killsX1 = ((actCenterX - 0.005f * s) / w).coerceIn((killsX0 + 0.01f).coerceAtMost(1f), 1f)
        val killsRoi = NamedOcrRoi(tag = "kills", x0 = killsX0, y0 = topY0, x1 = killsX1, y1 = topY1)

        // 顶中战况栏右侧目标生命点 N（居中偏右，避开蓝盾图标）
        val lifeX0 = ((actCenterX + 0.065f * s) / w).coerceIn(0f, 0.98f)
        val lifeX1 = ((actCenterX + 0.168f * s) / w).coerceIn((lifeX0 + 0.01f).coerceAtMost(1f), 1f)
        val lifeRoi = NamedOcrRoi(tag = "life", x0 = lifeX0, y0 = topY0, x1 = lifeX1, y1 = topY1)

        return listOf(dpRoi, killsRoi, lifeRoi)
    }

    /** 防呆：面板忘收 10 分钟自动恢复（plan §4.2）。 */
    private fun scheduleAutoResume() {
        cancelAutoResume()
        val r = Runnable {
            Log.i(TAG, "auto-resume after 10min idle")
            resumeFromInteractiveInternal()
        }
        autoResumeRunnable = r
        captureHandler.postDelayed(r, AUTO_RESUME_MS)
    }

    private fun cancelAutoResume() {
        autoResumeRunnable?.let { captureHandler.removeCallbacks(it) }
        autoResumeRunnable = null
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ID, "除草机运行状态",
                NotificationManager.IMPORTANCE_LOW,
            ),
        )
        nm.createNotificationChannel(
            NotificationChannel(
                ATTENTION_CHANNEL_ID, "待关注事项提醒",
                NotificationManager.IMPORTANCE_DEFAULT,
            ),
        )
    }

    companion object {
        private const val TAG = "Mower"
        private const val CHANNEL_ID = "mower_running"
        private const val ATTENTION_CHANNEL_ID = "mower_attention"
        private const val NOTIFICATION_ID = 1
        private const val SUMMARY_NOTIFICATION_ID = 2
        private const val MAX_IMAGES = 3
        // LOW 模式 ~4fps（plan §3.5）；战斗监视 HIGH / 挂机 PAUSED 后续按状态机转移下发
        // 失败现场保留帧数：每帧 3.2MB（1328×610 RGBA），4 帧约 13MB 常驻。
        // 取 4 是因为关键是"失败那一刻 + 前一两帧的转场"，再多收益很小。
        private const val FAIL_RING_FRAMES = 4
        private const val FRAME_INTERVAL_LOW_MS = 250L   // 4.0 FPS：导航/作战 AI
        private const val FRAME_INTERVAL_IDLE_MS = 1000L // ~1fps：战斗等待/收工
        /** 推理耗时超帧间隔时的退避下限（防止低端机 CPU 满载 96%）。 */
        private const val MIN_OVERRUN_BACKOFF_MS = 50L
        /** 挂起态低频看门狗周期（彻底停掉 4 FPS 空转）。 */
        private const val SUSPENDED_WATCHDOG_MS = 2_500L
        /** 活跃态前台包名兜底探测周期（主路径由无障碍事件驱动）。 */
        private const val FG_FALLBACK_PROBE_MS = 2_000L
        private const val ORIENTATION_SETTLE_MS = 1500L  // 等待游戏完成横屏切换
        private const val AUTO_RESUME_MS = 10 * 60 * 1000L
        private const val COMBAT_DP_OCR_INTERVAL_MS = 1_000L
        private const val COMBAT_RADIAL_PROBE_MAX_MS = 1_200L
        private const val COMBAT_SQUAD_SCAN_MAX_ATTEMPTS = 3
        private const val COMBAT_SQUAD_SCAN_RETRY_MS = 1_000L
        private const val COMBAT_BLACK_FRAME_LUMA = 0.06f
        private val COMBAT_DP_REGEX = Regex("""^\d{1,2}$""")
        private val COMBAT_KILLS_REGEX = Regex("""(\d{1,3})\s*/\s*(\d{1,3})""")
        private val COMBAT_LIFE_REGEX = Regex("""(\d{1,2})""")
        /** 结算页与未知/确认弹窗集合（AGENTS.md #3 零盲点）：首帧无条件暂停并取消在途手势，绝不因 HUD 残留延长至 5 帧。 */
        private val COMBAT_SETTLEMENT_OR_POPUP_SCREENS = setOf(
            "battle_result_win",
            "battle_result_fail",
            "battle_failed",
            "dialog_confirm",
            "level_up",
        )
        /** 明确终结/放弃/重开非战斗页集合（不含 battle_pause）。 */
        private val COMBAT_DEFINITIVE_EXIT_SCREENS = setOf(
            "battle_result_win",
            "battle_result_fail",
            "battle_failed",
            "squad",
            "stage_detail",
            "stage_map",
            "home",
            "dialog_confirm",
            "loading",
            "level_up",
        )
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val EXTRA_GAME_PACKAGE = "game_package"
        const val ACTION_STOP = "dev.j4ger.mower.capture.STOP"

        fun start(
            activity: android.app.Activity,
            resultCode: Int,
            resultData: Intent,
            gamePackage: String? = null,
        ) {
            val intent = Intent(activity, CaptureService::class.java)
                .putExtra(EXTRA_RESULT_CODE, resultCode)
                .putExtra(EXTRA_RESULT_DATA, resultData)
            if (gamePackage != null) intent.putExtra(EXTRA_GAME_PACKAGE, gamePackage)
            ContextCompat.startForegroundService(activity, intent)
        }

        fun stop(context: android.content.Context) {
            context.stopService(Intent(context, CaptureService::class.java))
        }

        /** 手动转储下一帧（服务未运行时忽略并提示）。 */
        fun dumpNextFrame(): Boolean {
            val svc = activeService ?: return false
            svc.dumpNextFrame()
            return true
        }

        /** 同步等待下一帧落盘并返回绝对路径（超时或服务未运行时返回 null）。 */
        fun dumpNextFrameSync(timeoutMs: Long = 2_000L): String? {
            val svc = activeService ?: return null
            return svc.dumpNextFrameSync(timeoutMs)
        }

        /** 强制重同步全部引擎（递增 screen_epoch、丢弃过期差分与 OCR，可选重置作战记忆）。 */
        fun resyncAll(resetCombatMemory: Boolean = false): Boolean {
            val svc = activeService ?: return false
            svc.captureHandler.post {
                if (!svc.destroyed) {
                    svc.resyncAllEngines(resetCombatMemory = resetCombatMemory)
                    RuntimeBus.log("CLI：已重同步全部引擎（resetMem=$resetCombatMemory）")
                }
            }
            return true
        }

        /** 重置作战试次基线与事件银行（不重建 ONNX Session）。 */
        fun resetCombatTrial(): Boolean {
            val svc = activeService ?: return false
            svc.captureHandler.post {
                if (!svc.destroyed) {
                    svc.combatDriver?.resetTrial()
                    RuntimeBus.log("CLI：已重置作战试次")
                }
            }
            return true
        }

        /** 解除作战熔断锁存并恢复预演态重同步。 */
        fun clearFailSafe(): Boolean {
            val svc = activeService ?: return false
            svc.captureHandler.post { svc.clearFailSafeInternal() }
            return true
        }

        /** 热更新日常计划（服务未运行时忽略）。 */
        fun reloadFarm(): Boolean {
            val svc = activeService ?: return false
            svc.reloadFarm()
            return true
        }

        /** 进入 INTERACTIVE：帧流关断 + 手势取消（plan §4.2）。 */
        fun enterInteractive() {
            val svc = activeService ?: return
            svc.captureHandler.post { svc.enterInteractiveInternal() }
        }

        /** 收起面板恢复运行：surface 挂回 + 指纹重同步。 */
        fun resumeFromInteractive() {
            val svc = activeService ?: return
            svc.captureHandler.post { svc.resumeFromInteractiveInternal() }
        }

        /** 手势被执行器拒绝或取消时立即通知作战会话清零子弹时间与相机回正锁。 */
        fun onCombatGestureCancelled(reason: String) {
            val svc = activeService ?: return
            svc.combatDriver?.onGestureCancelled()
            Log.d(TAG, "onCombatGestureCancelled: $reason")
        }

        /** 人工触屏让权打断：立刻同步取消在途手势，并切入 INTERACTIVE 暂停态（永不自动恢复抢控）。 */
        fun onHumanTouchInterrupt() {
            MowerAccessibilityService.instance?.cancelPendingGestures("human_touch_interrupt")
            RuntimeBus.update { it.copy(lastGestureStatus = "人工触屏接管，已让权暂停") }
            val svc = activeService ?: return
            svc.captureHandler.post {
                svc.enterInteractiveInternal(
                    reasonMessage = "检测到人工触屏——已暂停让权",
                    fromHumanTouch = true,
                )
            }
        }

        /** 同步作战工作模式、预演/接管档位与多试次记忆开关。 */
        fun syncCombatMode() {
            val svc = activeService ?: return
            svc.captureHandler.post { svc.syncCombatModeInternal() }
        }

        /** 切换作战关卡预设并串行热同步到当前 `CombatSession`。 */
        fun setCombatStage(stageCode: String) {
            val normalized = stageCode.trim().uppercase(java.util.Locale.US).ifBlank { "1-7" }
            RuntimeBus.update { it.copy(targetStage = normalized) }
            val svc = activeService ?: return
            svc.captureHandler.post {
                if (!svc.destroyed) svc.combatDriver?.setStage(svc, normalized)
            }
        }

        /** 查询当前作战会话的一行结构化诊断快照（供 Debug `combat_diag` 广播调用）。 */
        fun combatDiagSnapshot(): String {
            val svc = activeService ?: return "capture_not_running"
            return svc.combatDriver?.diagnosticsSnapshot() ?: "combat_driver_inactive"
        }

        @Volatile
        private var activeService: CaptureService? = null
    }
}

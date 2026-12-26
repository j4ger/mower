package dev.j4ger.mower.capture

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import android.view.Surface
import androidx.core.content.ContextCompat
import androidx.core.app.ServiceCompat
import dev.j4ger.mower.BorderMode
import dev.j4ger.mower.MainActivity
import dev.j4ger.mower.RuntimeBus
import dev.j4ger.mower.accessibility.MowerAccessibilityService
import dev.j4ger.mower.core.MowerCore
import uniffi.mower_core.Action
import uniffi.mower_core.Mower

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
    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: android.media.ImageReader? = null

    private val captureThread = HandlerThread("mower-capture").apply { start() }
    private val captureHandler = Handler(captureThread.looper)

    private var core: Mower? = null
    @Volatile
    private var pipeline: dev.j4ger.mower.core.PipelineDriver? = null
    @Volatile
    private var farm: dev.j4ger.mower.core.FarmDriver? = null
    private var attentionNotified = false
    private var frameWidth = 0
    private var frameHeight = 0
    private var displayWidth = 0
    private var displayHeight = 0
    private var framesProcessed = 0L
    private var screenOff = false
    private var targetBackgrounded = false
    private var targetGamePackage: String? = null
    private var lastNotifKey = ""
    private var autoResumeRunnable: Runnable? = null
    /** 手动转储请求（调试页 / CLI dump）：下一帧无条件落盘。 */
    @Volatile
    private var dumpRequested = false
    /** 最近一次上报到 RuntimeBus 的屏幕 id（变化才更新/记流水，避免每帧刷写）。 */
    private var lastReportedScreen: String? = null
    /** 授权结果暂存（拉起游戏后异步建流时使用；MediaProjection 授权有时效）。 */
    private var pendingResultCode = Int.MIN_VALUE
    private var pendingResultData: Intent? = null
    /** 当前节流间隔（plan §3.5 三档：HIGH/LOW/PAUSED 中的前两档动态切换）。 */
    @Volatile
    private var frameIntervalMs = FRAME_INTERVAL_LOW_MS

    private val pollFrame = object : Runnable {
        override fun run() {
            val reader = imageReader
            if (reader == null || projection == null) return
            // 可见性看门狗（plan §3.3）：锁屏或目标游戏切后台均立即挂起 + 取消在途手势，
            // 严禁在用户切到其他 App（如微信/桌面）时继续识别或误发 Back。
            val interactiveNow = powerManager.isInteractive
            if (!interactiveNow && !screenOff) {
                screenOff = true
                pipeline?.setForeground(false)
                MowerAccessibilityService.instance?.cancelPendingGestures()
                RuntimeBus.update { it.copy(targetHidden = true, message = "屏幕熄灭——挂起中") }
                RuntimeBus.log("看门狗：屏幕熄灭 → 挂起（TARGET_HIDDEN）")
                Log.i(TAG, "watchdog: screen off → suspend")
            } else if (interactiveNow && screenOff) {
                screenOff = false
                core?.reset() // 恢复一律重同步，不对暂停期间的世界做任何假设
                pipeline?.setForeground(!targetBackgrounded)
                pipeline?.resync()
                farm?.resync()
                RuntimeBus.update { it.copy(targetHidden = targetBackgrounded, message = "已恢复（重同步）") }
                RuntimeBus.log("看门狗：亮屏 → 重同步恢复")
                Log.i(TAG, "watchdog: screen on → resync")
            }
            if (!screenOff) {
                val fgPkg = MowerAccessibilityService.instance?.probeForegroundPackage()
                    ?: MowerAccessibilityService.currentPackage
                val gameInFg = isAllowedForegroundPackage(fgPkg)
                if (!gameInFg && !targetBackgrounded) {
                    targetBackgrounded = true
                    pipeline?.setForeground(false)
                    MowerAccessibilityService.instance?.cancelPendingGestures()
                    RuntimeBus.update { it.copy(targetHidden = true, message = "游戏已切后台——挂起中") }
                    RuntimeBus.log("看门狗：前台切至 $fgPkg → 挂起（TARGET_HIDDEN）")
                    Log.i(TAG, "watchdog: foreground switched to $fgPkg → suspend")
                } else if (gameInFg && targetBackgrounded) {
                    targetBackgrounded = false
                    core?.reset()
                    pipeline?.setForeground(true)
                    pipeline?.resync()
                    farm?.resync()
                    RuntimeBus.update { it.copy(targetHidden = false, message = "游戏回到前台（重同步）") }
                    RuntimeBus.log("看门狗：游戏回到前台 → 重同步恢复")
                    Log.i(TAG, "watchdog: game returned to foreground → resync")
                }
            }
            if (!screenOff && !targetBackgrounded) {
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
            }
            captureHandler.postDelayed(this, frameIntervalMs)
        }
    }

    private var a11yWasDown = false

    /**
     * 无障碍断连看门狗（plan §12）。
     *
     * App 无法自行恢复（WRITE_SECURE_SETTINGS 是系统权限），恢复由宿主侧
     * adb 循环负责（调试期）；此处只做「断 → 暂停动作」「恢复 → 自动续跑」。
     */
    private val a11yWatchdog = object : Runnable {
        override fun run() {
            val connected = MowerAccessibilityService.instance != null
            if (!connected && RuntimeBus.state.value.capturing) {
                if (!a11yWasDown) {
                    a11yWasDown = true
                    Log.e(TAG, "a11y 断连 → 暂停动作（等待恢复）")
                    RuntimeBus.update { it.copy(message = "无障碍服务被系统关闭——恢复中…") }
                    RuntimeBus.log("无障碍断连（MIUI 抢占？）→ 暂停动作，等待 adb 恢复")
                    pipeline?.pause()
                    farm?.pause()
                }
            } else if (connected && a11yWasDown) {
                a11yWasDown = false
                // 终态（failsafe/done）绝不可被无障碍重绑强行复活；恢复运行必须先 resync
                if (pipeline?.isTerminal() == true || farm?.isTerminal() == true) {
                    Log.i(TAG, "a11y 已恢复，但引擎处于终态，保持停机")
                } else {
                    Log.i(TAG, "a11y 已恢复 → 重同步续跑")
                    RuntimeBus.update { it.copy(message = "无障碍已恢复，继续除草") }
                    RuntimeBus.log("无障碍已恢复 → 重同步续跑")
                    pipeline?.resync()
                    pipeline?.resume()
                    farm?.resync()
                    farm?.resume()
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
        getSystemService(android.hardware.display.DisplayManager::class.java)
            .registerDisplayListener(displayListener, captureHandler)
        createNotificationChannel()
        activeService = this
        captureHandler.postDelayed(a11yWatchdog, 3_000)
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
                // 就绪后建流——不做时间猜测。
                pollGameReady(gamePkg, deadline = System.currentTimeMillis() + 30_000) {
                    startCaptureSafely(pendingResultCode, pendingResultData)
                }
                return START_NOT_STICKY
            }
            RuntimeBus.update { it.copy(message = "无法启动游戏，请手动打开") }
        }
        startCaptureSafely(resultCode, resultData)
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        runCatching {
            getSystemService(android.hardware.display.DisplayManager::class.java)
                .unregisterDisplayListener(displayListener)
        }
        captureHandler.removeCallbacksAndMessages(null)
        runCatching { imageReader?.close() }
        runCatching { virtualDisplay?.release() }
        // setSurface(null) 是暂停路径；此处为整条链路下线，直接 stop
        runCatching { projection?.stop() }
        MowerAccessibilityService.instance?.cancelPendingGestures()
        pipeline?.close()
        pipeline = null
        farm?.close()
        farm = null
        core?.close()
        core = null
        pendingResultData = null
        captureThread.quitSafely()
        activeService = null
        MowerAccessibilityService.instance?.setBorder(BorderMode.IDLE)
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
        val (title, text) = if (state.farmMode && state.activeTaskLabel.isNotEmpty() && state.taskTotal > 0) {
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
        val key = "${state.farmMode}|${state.activeTaskLabel}|${state.taskIndex}/${state.taskTotal}|" +
            "${state.farmPhase}|${state.farmRound}/${state.maxRounds}|${state.farmSanity}|${state.stopReason}"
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

    /** 判断当前前台包名是否属于允许捕获的目标（无法探测时保守返回 true，不误挂起）。 */
    private fun isAllowedForegroundPackage(pkg: String?): Boolean {
        if (pkg.isNullOrBlank()) return true
        if (pkg == targetGamePackage) return true
        if (dev.j4ger.mower.GameLauncher.KNOWN_CLIENTS.any { it.packageName == pkg }) return true
        // 系统输入/权限弹窗或本应用自身过渡期间不误判切后台
        if (pkg == packageName || pkg == "com.android.systemui" || pkg == "com.android.permissioncontroller") {
            return true
        }
        return false
    }

    /** 统一异常兜底：回调路径抛异常时不会静默丢失。 */
    private fun startCaptureSafely(resultCode: Int, resultData: Intent?) {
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
     * 方向自适应（plan §3.4「virtualDisplay.resize() 热切换」）。
     * 由 DisplayListener 驱动，不做时间猜测。尺寸未变则跳过。
     */
    private fun adaptToDisplay() {
        if (virtualDisplay == null || imageReader == null) return
        val (w, h, rot) = currentDisplaySize()
        if (w == displayWidth && h == displayHeight) return  // 朝向未变
        displayWidth = w
        displayHeight = h
        frameWidth = w / 2
        frameHeight = h / 2
        Log.i(TAG, "display changed rot=$rot → resize ${frameWidth}×${frameHeight}")
        runCatching {
            // 重建 reader 尺寸并热挂载（不 release VirtualDisplay，遵守 plan 铁律）
            imageReader?.close()
            val reader = android.media.ImageReader.newInstance(
                frameWidth, frameHeight, android.graphics.PixelFormat.RGBA_8888, MAX_IMAGES,
            )
            imageReader = reader
            virtualDisplay?.resize(frameWidth, frameHeight, resources.displayMetrics.densityDpi)
            virtualDisplay?.surface = reader.surface
        }.onFailure { Log.e(TAG, "adaptToDisplay failed: ${it.message}") }
    }

    private fun startCapture(resultCode: Int, resultData: Intent) {
        val (w, h, rot) = currentDisplaySize()
        displayWidth = w
        displayHeight = h
        Log.i(TAG, "display: ${displayWidth}×${displayHeight} rot=$rot")
        // 同比例整数倍缩降（plan §3.4）
        frameWidth = displayWidth / 2
        frameHeight = displayHeight / 2

        val projection = projectionManager.getMediaProjection(resultCode, resultData).also {
            projection = it
        }
        projection.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
                    Log.i(TAG, "projection stopped by system/user")
                    stopSelf()
                }

                /** API 34+：捕获内容尺寸变化（单应用捕获/旋转）→ 热切换。 */
                override fun onCapturedContentResize(width: Int, height: Int) {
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

        virtualDisplay = projection.createVirtualDisplay(
            "mower-capture", frameWidth, frameHeight,
            resources.displayMetrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface, null, captureHandler,
        )

        core = MowerCore.newCore()
        // M1 回环验证开关：连续静止后点屏幕中心（面板控制，默认关）
        if (RuntimeBus.state.value.testHeartbeat) core?.enableHeartbeatTap()

        // v2 全日常引擎优先（ADR-0006）：单次装载 UiEncoder + 后台异步 PP-OCRv4；
        // 仅当 v2 模型初始化失败时才回退旧版 FarmDriver。
        if (RuntimeBus.state.value.farmMode) {
            pipeline = buildPipeline()
            if (pipeline?.available == true) {
                farm = null
                val summary = pipeline?.summary() ?: "v2"
                Log.i(TAG, "v2 PipelineDriver ready: $summary")
                RuntimeBus.log("v2 日常引擎就绪：$summary")
                RuntimeBus.update { it.copy(farmAvailable = true, assetSummary = summary) }
            } else {
                pipeline?.close()
                pipeline = null
                farm = buildFarm()
                val summary = farm?.routeBackend() ?: "none"
                Log.i(TAG, "fallback farm mode: available=${farm?.available} route=$summary")
                RuntimeBus.log("回退旧版农场：${farm?.available == true}（route=$summary）")
                RuntimeBus.update { it.copy(farmAvailable = farm?.available == true, assetSummary = summary) }
            }
        } else {
            RuntimeBus.update { it.copy(farmAvailable = true) }
        }

        // 增强：帧率建议（plan §3.5，API 31+，仅 hint）
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            runCatching {
                reader.surface.setFrameRate(
                    30f, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT,
                )
            }
        }

        // 新会话：清掉上一次的停机原因、待关注列表与失败现场留存
        failDumped = false
        failRing.clear()
        attentionNotified = false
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
                message = "帧流已建立",
                border = BorderMode.MOWING,
                targetHidden = false,
                interactive = false,
                screenW = displayWidth,
                screenH = displayHeight,
            )
        }
        // 边框只是状态指示，不能让它的失败影响建流（真机踩坑：跨线程改 View
        // 抛异常冒泡到此处的兜底 catch，把整个捕获流程 stopSelf 掉了）。
        runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.MOWING) }
            .onFailure { Log.w(TAG, "border update failed: ${it.message}") }
        captureHandler.postDelayed(pollFrame, frameIntervalMs)
        RuntimeBus.log("帧流建立：$frameWidth×$frameHeight（屏幕 $displayWidth×$displayHeight rot=$rot）")
        Log.i(TAG, "capture started: $frameWidth×$frameHeight (display $displayWidth×$displayHeight)")
    }

    /**
     * 构建 v2 全日常引擎（ADR-0006）：统一挂载 `MowerUIEncoder v1.1` + 异步 `PP-OCRv4`，
     * 消费单一 `EngineTick` 驱动任务进度、非阻塞关注项与通知刷新。
     */
    private fun buildPipeline(): dev.j4ger.mower.core.PipelineDriver? {
        val modelDir = ensureUiModelDir() ?: return null
        // Android 15 / AGP 默认 extractNativeLibs=false，先 System.loadLibrary 挂入 linker 命名空间
        runCatching { System.loadLibrary("onnxruntime") }
            .onFailure { Log.w(TAG, "System.loadLibrary(onnxruntime) failed: ${it.message}") }
        val ocrDir = ensureOcrModelDir()
        val planJson = dev.j4ger.mower.core.PipelineDriver.buildPlanJson(RuntimeBus.state.value)
        val driver = dev.j4ger.mower.core.PipelineDriver(
            ortLibPath = "libonnxruntime.so",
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

    /**
     * 构建农场驱动：优先使用 APK 内置（或外部覆盖）的 MowerUIEncoder v1.1 ONNX 模型（ADR-0005），
     * 开箱即用且不依赖手工 `.tgt` 模板；仅当模型不可用时回退旧版感知目标路径。
     */
    private fun buildFarm(): dev.j4ger.mower.core.FarmDriver? {
        val config = uniffi.mower_core.FarmConfig(
            costPerRound = FARM_SANITY_COST,
            maxRounds = RuntimeBus.state.value.maxRounds.toUInt(),
            waitTimeoutMs = FARM_BATTLE_TIMEOUT_MS,
            allowRefill = false,
            initialCount = RuntimeBus.state.value.sanityInput.toUInt(),
            stepRetryLimit = 2u,
            batchSize = RuntimeBus.state.value.batchSize.coerceAtLeast(1).toUInt(),
        )
        val onProgress: (uniffi.mower_core.FarmTick) -> Unit = { tick ->
            RuntimeBus.update {
                it.copy(
                    farmPhase = tick.phase,
                    farmRound = tick.roundsDone.toLong(),
                    farmSanity = tick.count,
                    message = tick.note,
                    lastScreen = tick.screen ?: it.lastScreen,
                    stopReason = tick.stop?.name,
                    stopHint = tick.stopHint,
                )
            }
            if (tick.cancelPending || tick.phase == "failsafe") {
                MowerAccessibilityService.instance?.cancelPendingGestures()
            }
            if (tick.stop != null) dumpFailureContext(tick)
            if (tick.phase == "failsafe" && RuntimeBus.state.value.border != BorderMode.FAIL_SAFE) {
                RuntimeBus.update { it.copy(border = BorderMode.FAIL_SAFE) }
                runCatching { MowerAccessibilityService.instance?.setBorder(BorderMode.FAIL_SAFE) }
                    .onFailure { Log.w(TAG, "failsafe border failed: ${it.message}") }
            }
            applyFrameRate(tick.frameRate)
            updateNotification()
        }

        val modelDir = ensureUiModelDir()
        if (modelDir != null) {
            // Android 15 / AGP 默认 extractNativeLibs=false，libonnxruntime.so 未解压在 lib/ 目录而是留在 base.apk；
            // 先通过 System.loadLibrary 挂入进程 linker 命名空间，再传裸 soname 给 Rust ort::init_from 即可复用。
            runCatching { System.loadLibrary("onnxruntime") }
                .onFailure { Log.w(TAG, "System.loadLibrary(onnxruntime) failed: ${it.message}") }
            val ortLib = "libonnxruntime.so"
            val ocrDir = ensureOcrModelDir()
            val shadow = RuntimeBus.state.value.uiShadowMode
            val driver = dev.j4ger.mower.core.FarmDriver.fromUiEncoder(
                task = TASK_FARM_LAST_STAGE,
                config = config,
                ortLibPath = ortLib,
                modelDir = modelDir.absolutePath,
                ocrDir = ocrDir?.absolutePath,
                shadowMode = shadow,
                dispatch = ::dispatchFarmAction,
                onProgress = onProgress,
            )
            if (driver.available) {
                Log.i(
                    TAG,
                    "使用 MowerUIEncoder 感知模型: dir=${modelDir.absolutePath} " +
                        "ocr=${ocrDir?.absolutePath ?: "off"} shadow=$shadow",
                )
                return driver
            }
            Log.w(TAG, "MowerUIEncoder 初始化失败，尝试回退旧版目标素材路径")
        }

        val targets = readTargets()
        val rules = readRules()
        if (targets.isEmpty() || rules.isNullOrBlank()) {
            Log.e(TAG, "感知模型与旧版素材均不可用（目标 ${targets.size} 个）→ 农场不可用")
            RuntimeBus.log("农场不可用：感知模型初始化失败且无旧版素材")
            return null
        }
        return dev.j4ger.mower.core.FarmDriver(
            task = TASK_FARM_1_7,
            targets = targets,
            rules = rules,
            config = config,
            dispatch = ::dispatchFarmAction,
            onProgress = onProgress,
        )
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
            dstDir
        }.onFailure {
            Log.e(TAG, "解压模型资源($subDir)失败: ${it.message}")
        }.getOrNull()
    }

    private fun processImage(image: android.media.Image) {
        val rgba = rgbaBytes(image)
        // 以帧自身尺寸为准：resize 是异步的，字段可能与实际帧不一致（真机踩坑）
        val fw = image.width
        val fh = image.height

        // 手动转储请求优先于两条处理路径（调试页 / CLI dump 命令）
        if (dumpRequested) {
            dumpRequested = false
            dumpFrame(rgba, fw, fh, framesProcessed + 1)
        }

        // v2 全日常流水线优先（ADR-0006）
        pipeline?.let { driver ->
            framesProcessed++
            rememberFrame(rgba)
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

        // 旧版农场模式兜底：T1 识别 + FSM 决策（plan §7.2）
        farm?.let { driver ->
            framesProcessed++
            // 失败现场：保留最近几帧，停机时一次性落盘（零额外拷贝，见 rememberFrame）；
            // 不再每 200 帧无上限写盘，避免长跑占满存储与阻塞捕获线程。
            rememberFrame(rgba)
            val screen = driver.onFrame(rgba, fw, fh)
            if (screen != lastReportedScreen) {
                lastReportedScreen = screen
                RuntimeBus.update { it.copy(lastScreen = screen, framesProcessed = framesProcessed) }
                RuntimeBus.log("屏幕: ${screen ?: "UNKNOWN"}")
            } else if (framesProcessed % 20L == 0L) {
                RuntimeBus.update { it.copy(framesProcessed = framesProcessed) }
            }
            if (framesProcessed % 20L == 0L) {
                Log.i(TAG, "frame #$framesProcessed ${fw}x$fh screen=${screen ?: "UNKNOWN"} phase=${driver.phase()}")
            }
            return
        }

        val core = core ?: return
        val decision = core.processFrame(rgba, fw.toUInt(), fh.toUInt())
        framesProcessed++
        val stats = decision.stats
        val actionDesc = when (val a = decision.action) {
            is Action.Tap -> {
                // 归一化坐标 → 屏幕像素（注入边界换算，管线见 lib.rs Action 契约）
                val sx = Math.round(a.x * displayWidth).toInt()
                val sy = Math.round(a.y * displayHeight).toInt()
                dispatchTap(sx, sy)
                "Tap($sx,$sy)"
            }
            Action.Back -> {
                MowerAccessibilityService.instance?.globalBack()
                "Back"
            }
            Action.DoNothing -> "DoNothing"
            is Action.Swipe -> "Swipe"
            is Action.Wait -> "Wait(${a.ms}ms)"
            Action.PauseCapture -> "PauseCapture"
        }
        RuntimeBus.update {
            it.copy(
                framesProcessed = framesProcessed,
                stillFrames = stats.stillFrames.toLong(),
                lastChangedRatio = stats.changedRatio,
                lastAction = actionDesc,
            )
        }
        if (framesProcessed % 20L == 0L || decision.action !is Action.DoNothing) {
            Log.i(
                TAG,
                "frame #$framesProcessed ratio=${"%.4f".format(stats.changedRatio)} " +
                    "still=${stats.stillFrames} → $actionDesc",
            )
        }
    }


    /**
     * 失败现场：保留最近几帧，供 FAIL_SAFE 时落盘。
     *
     * 为什么需要：前两次真机联调，每次排查都要靠"复现 + 手工 dump"——最关键的
     * 失败瞬间往往过了就再也回不来（FGO-py 的 Fuse 也是为此存最近 N 张截图）。
     * 这里只保留引用、不做拷贝：`rgbaBytes()` 本来就每帧新分配一个数组，
     * 交给 Rust 后 Kotlin 侧不再改动它，所以入队是零额外拷贝，代价只是几 MB 常驻。
     */
    private val failRing = ArrayDeque<ByteArray>()
    private var failDumped = false

    private fun rememberFrame(rgba: ByteArray) {
        failRing.addLast(rgba)
        while (failRing.size > FAIL_RING_FRAMES) failRing.removeFirst()
    }

    private fun dumpPipelineFailureContext(tick: uniffi.mower_core.EngineTick) {
        if (failDumped) return
        failDumped = true
        runCatching {
            val dir = getExternalFilesDir(null) ?: return
            val stamp = java.text.SimpleDateFormat("MMdd_HHmmss", java.util.Locale.US)
                .format(java.util.Date())
            var n = 0
            for ((i, rgba) in failRing.withIndex()) {
                dumpFrameAs(rgba, frameWidth, frameHeight, "fail_${stamp}_$i.png")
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
            Log.i(TAG, "v2 失败现场已落盘 → ${txt.absolutePath}（$n 帧）")
            RuntimeBus.log("失败现场已落盘：fail_$stamp.txt + $n 帧")
            RuntimeBus.update { it.copy(lastDumpPath = txt.absolutePath) }
        }.onFailure { Log.w(TAG, "dumpPipelineFailureContext failed: ${it.message}") }
    }

    /**
     * 停机时把现场落盘：最近几帧 + 一份文本说明（阶段/屏/原因/提示/轮数/理智）。
     *
     * 只落一次（由 [failDumped] 把关），否则 FAIL_SAFE 之后每帧都会再写一遍。
     * 文本说明比图片更重要：它把"为什么停"和"该怎么办"直接写在旁边，
     * 不必依赖人回忆当时的日志。
     */
    private fun dumpFailureContext(tick: uniffi.mower_core.FarmTick) {
        if (failDumped) return
        failDumped = true
        runCatching {
            val dir = getExternalFilesDir(null) ?: return
            val stamp = java.text.SimpleDateFormat("MMdd_HHmmss", java.util.Locale.US)
                .format(java.util.Date())
            var n = 0
            for ((i, rgba) in failRing.withIndex()) {
                dumpFrameAs(rgba, frameWidth, frameHeight, "fail_${stamp}_$i.png")
                n++
            }
            val txt = java.io.File(dir, "fail_$stamp.txt")
            txt.writeText(
                buildString {
                    appendLine("phase=${tick.phase} screen=${tick.screen ?: "UNKNOWN"}")
                    appendLine("rounds=${tick.roundsDone} count=${tick.count}")
                    appendLine("stop=${tick.stop ?: "-"}")
                    appendLine("hint=${tick.stopHint ?: "-"}")
                    appendLine("note=${tick.note}")
                    appendLine("frames=$n (最近 $FAIL_RING_FRAMES 帧)")
                },
            )
            Log.i(TAG, "失败现场已落盘 → ${txt.absolutePath}（$n 帧）")
            RuntimeBus.log("失败现场已落盘：fail_$stamp.txt + $n 帧")
            RuntimeBus.update { it.copy(lastDumpPath = txt.absolutePath) }
        }.onFailure { Log.w(TAG, "dumpFailureContext failed: ${it.message}") }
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
        }.onFailure { Log.w(TAG, "dumpFrame failed: ${it.message}") }
    }

    /** RGBA_8888 帧字节，处理 rowStride 对齐填充（不能假设 stride == width*4）。 */
    private fun rgbaBytes(image: android.media.Image): ByteArray {
        val plane = image.planes[0]
        val buffer = plane.buffer
        buffer.rewind()
        val rowStride = plane.rowStride
        val rowLen = image.width * 4
        val height = image.height
        return if (rowStride == rowLen) {
            val out = ByteArray(rowLen * height)
            buffer.get(out)
            out
        } else {
            val out = ByteArray(rowLen * height)
            var offset = 0
            for (row in 0 until height) {
                buffer.position(row * rowStride)
                buffer.get(out, offset, rowLen)
                offset += rowLen
            }
            out
        }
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
        Log.i(TAG, "pollGameReady start pkg=$gamePkg")
        var started = false
        val check = object : Runnable {
            override fun run() {
                if (started) return
                val byA11y = dev.j4ger.mower.GameLauncher.isForeground(gamePkg)
                val byAm = isForegroundViaAm(gamePkg)
                val byRotation = isLandscape()
                Log.d(TAG, "poll: a11y=$byA11y am=$byAm landscape=$byRotation pkg=$gamePkg")
                if (byA11y || byAm || byRotation) {
                    started = true
                    Log.i(TAG, "game foreground ready (a11y=$byA11y am=$byAm landscape=$byRotation)")
                    RuntimeBus.update { it.copy(message = "游戏已就绪，开始除草") }
                    RuntimeBus.log("游戏已前台就绪（a11y=$byA11y am=$byAm 横屏=$byRotation），${ORIENTATION_SETTLE_MS}ms 后建流")
                    captureHandler.postDelayed({
                        try {
                            startCaptureSafely(pendingResultCode, pendingResultData)
                        } catch (e: Exception) {
                            Log.e(TAG, "startCapture after launch failed", e)
                            RuntimeBus.update { it.copy(message = "捕获启动失败：${e.message}") }
                            stopSelf()
                        }
                    }, ORIENTATION_SETTLE_MS)
                    return
                }
                if (System.currentTimeMillis() >= deadline) {
                    started = true
                    Log.w(TAG, "game not foreground within timeout, continue anyway")
                    RuntimeBus.update { it.copy(message = "游戏未就绪，仍继续尝试") }
                    startCaptureSafely(pendingResultCode, pendingResultData)
                    return
                }
                captureHandler.postDelayed(this, 500)
            }
        }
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
     * 农场 Action 执行。Rust 输出**归一化坐标 [0,1]**（分辨率自适应管线：
     * NAV 表像素在决策层已换算），此处按当前屏幕逻辑尺寸放大注入。
     */
    private fun dispatchFarmAction(action: Action) {
        val px = { v: Double, base: Int -> Math.round(v * base).toInt() }
        when (action) {
            is Action.Tap -> dispatchTap(px(action.x, displayWidth), px(action.y, displayHeight))
            is Action.Swipe -> MowerAccessibilityService.instance?.swipe(
                px(action.x0, displayWidth), px(action.y0, displayHeight),
                px(action.x1, displayWidth), px(action.y1, displayHeight), action.ms,
            )
            Action.Back -> MowerAccessibilityService.instance?.globalBack()
            else -> Unit
        }
    }

    private fun dispatchTap(x: Int, y: Int) {
        val service = dev.j4ger.mower.accessibility.MowerAccessibilityService.instance
        if (service == null) {
            // 无障碍不可用 = 无法执行任何动作，立即停机（plan §12 失败即 FAIL_SAFE）
            Log.w(TAG, "tap($x,$y) dropped: accessibility 不可用 → 停机")
            RuntimeBus.update {
                it.copy(message = "无障碍服务不可用，已停止——请在设置中重新启用")
            }
            RuntimeBus.log("动作丢弃：无障碍不可用 → 停机（tap($x,$y)）")
            pipeline?.pause()
            farm?.pause()
            return
        }
        service.tap(x, y)
        RuntimeBus.update { it.copy(tapsDispatched = it.tapsDispatched + 1) }
    }

    /** 运行中切换心跳点击（M1 回环验证开关）。 */
    fun setHeartbeat(enabled: Boolean) {
        if (enabled) core?.enableHeartbeatTap()
    }

    /** 手动转储下一帧（调试页 / CLI dump 命令）。 */
    fun dumpNextFrame() {
        dumpRequested = true
        RuntimeBus.log("已请求转储下一帧")
    }

    /**
     * 就地重建农场驱动：指纹库 / 模板包 / 路由脚本三份输入全部重新读取。
     *
     * 采集迭代的关键路径——补一条指纹不必重装 APK，改成
     * `adb push screen_db.txt` + `mowerctl.sh reload` 即可。
     * 代价是 FSM 内部状态归零（轮数计数回退到初值）；因为决策是**按屏驱动**的，
     * 重建后它会从游戏当前所处的屏继续，不会迷路。
     */
    fun reloadFarm() {
        val v2 = pipeline
        if (v2 != null) {
            failDumped = false
            failRing.clear()
            attentionNotified = false
            val planJson = dev.j4ger.mower.core.PipelineDriver.buildPlanJson(RuntimeBus.state.value)
            if (v2.updatePlan(planJson)) {
                RuntimeBus.update {
                    it.copy(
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
                return
            }
        }
        if (farm == null) return RuntimeBus.log("热换失败：日常引擎未运行")
        // 重建即新一轮：清掉上一次的失败现场标记与留存帧，并先释放旧 ORT Session 避免内存翻倍
        failDumped = false
        failRing.clear()
        val oldFarm = farm
        farm = null
        oldFarm?.close()
        farm = buildFarm()
        Log.i(TAG, "farm reloaded → route=${farm?.routeBackend()} available=${farm?.available}")
        RuntimeBus.log("农场已重建（模型/配置重新加载，route=${farm?.routeBackend()}）")
    }

    /**
     * 读感知目标素材：**assets 先、外部目录后**（外部按名覆盖 assets，即"后者优先"）。
     *
     * 分层顺序与 ADR-0004 一致：default(assets) → device/client/overlay(外部目录)。
     * 覆盖语义在 Rust 侧按 name 完成，这里只负责按优先级排好序。
     */
    private fun readTargets(): List<uniffi.mower_core.TargetBlob> {
        val out = mutableListOf<uniffi.mower_core.TargetBlob>()
        // 1) APK 内置（default 层；通常没有，素材不入库）
        runCatching {
            assets.list("perception/targets")?.sorted()?.forEach { name ->
                runCatching { assets.open("perception/targets/$name").use { it.readBytes() } }
                    .getOrNull()
                    ?.let { out += uniffi.mower_core.TargetBlob(source = "assets", bytes = it) }
            }
        }
        // 2) 设备外部目录（overlay 层，优先级最高）
        val extDir = getExternalFilesDir(null)?.resolve("perception/targets")
        extDir?.listFiles { f -> f.isFile && f.name.endsWith(".tgt") }
            ?.sortedBy { it.name }
            ?.forEach { f ->
                runCatching { f.readBytes() }.getOrNull()
                    ?.let { out += uniffi.mower_core.TargetBlob(source = "user", bytes = it) }
            }
        if (out.isNotEmpty()) Log.i(TAG, "感知目标：${out.size} 个（${out.groupingBy { it.source }.eachCount()}）")
        return out
    }

    /** 读屏幕规则：外部 `perception/screens.rules` 优先，其次 assets。 */
    private fun readRules(): String? {
        val ext = getExternalFilesDir(null)?.resolve("perception/screens.rules")
        if (ext != null && ext.isFile) {
            val text = runCatching { ext.readText() }.getOrNull()
            if (!text.isNullOrBlank()) {
                Log.i(TAG, "屏幕规则：使用外部文件（${text.lines().count { it.isNotBlank() && !it.startsWith("#") }} 条）")
                return text
            }
        }
        return runCatching {
            assets.open("perception/screens.rules").bufferedReader().use { it.readText() }
        }.getOrNull()
    }

    // ---------- INTERACTIVE：展开即暂停（plan §4.2） ----------

    private fun enterInteractiveInternal() {
        if (!RuntimeBus.state.value.capturing || RuntimeBus.state.value.interactive) return
        captureHandler.removeCallbacks(pollFrame)
        // 帧流关断：摘掉 VirtualDisplay 的 surface（绝不 release 重建）
        runCatching { virtualDisplay?.setSurface(null) }
        MowerAccessibilityService.instance?.cancelPendingGestures()
        RuntimeBus.update {
            it.copy(interactive = true, message = "除草机已暂停——收起面板继续工作")
        }
        RuntimeBus.log("INTERACTIVE：帧流关断 + 手势取消")
        Log.i(TAG, "INTERACTIVE: frame flow off, gestures cancelled")
        scheduleAutoResume()
    }

    private fun resumeFromInteractiveInternal() {
        if (!RuntimeBus.state.value.interactive) return
        cancelAutoResume()
        runCatching { virtualDisplay?.surface = imageReader?.surface }
        core?.reset() // 强制重同步：丢弃冻结差分基线
        pipeline?.resync()
        farm?.resync() // FSM 时间基线平移到恢复时刻（暂停期间的世界不可假设）
        RuntimeBus.update { it.copy(interactive = false, message = "已恢复（重同步）") }
        RuntimeBus.log("恢复运行：surface 挂回 + 指纹重同步")
        Log.i(TAG, "resume: surface reattached, core resynced")
        captureHandler.postDelayed(pollFrame, frameIntervalMs)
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
        private const val FRAME_INTERVAL_LOW_MS = 250L   // ~4fps：导航/交互
        private const val FRAME_INTERVAL_IDLE_MS = 1000L // ~1fps：战斗等待/收工
        private const val ORIENTATION_SETTLE_MS = 1500L  // 等待游戏完成横屏切换
        private const val AUTO_RESUME_MS = 10 * 60 * 1000L
        // 农场模式参数（1-7 关卡）；最大轮数改由 RuntimeState.maxRounds 提供（UI/CLI 可调）
        private const val FARM_SANITY_COST = 6u
        private const val FARM_BATTLE_TIMEOUT_MS = 240_000uL
        /** 已注册任务 id（mower-core 任务注册表，见 farm.rs） */
        private const val TASK_FARM_1_7 = "farm_1_7"
        private const val TASK_FARM_LAST_STAGE = "farm_last_stage"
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

        /** 运行中切换心跳点击（服务未运行时仅记录开关状态，下次启动生效）。 */
        fun setHeartbeat(enabled: Boolean) {
            activeService?.setHeartbeat(enabled)
        }

        /** 手动转储下一帧（服务未运行时忽略并提示）。 */
        fun dumpNextFrame(): Boolean {
            val svc = activeService ?: return false
            svc.dumpNextFrame()
            return true
        }

        /** 热换决策路由脚本（服务未运行时忽略）。 */
        fun reloadFarm(): Boolean {
            val svc = activeService ?: return false
            svc.reloadFarm()
            return true
        }

        /** 进入 INTERACTIVE：帧流关断 + 手势取消（plan §4.2）。 */
        fun enterInteractive() {
            activeService?.enterInteractiveInternal()
        }

        /** 收起面板恢复运行：surface 挂回 + 指纹重同步。 */
        fun resumeFromInteractive() {
            activeService?.resumeFromInteractiveInternal()
        }

        @Volatile
        private var activeService: CaptureService? = null
    }
}

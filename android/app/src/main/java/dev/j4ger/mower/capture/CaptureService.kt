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
import uniffi.mower_core.Action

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

    @Volatile
    private var pipeline: dev.j4ger.mower.core.PipelineDriver? = null
    private var attentionNotified = false
    private var historyRecorded = false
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
                pipeline?.setForeground(!targetBackgrounded)
                pipeline?.resync()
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
                    pipeline?.setForeground(true)
                    pipeline?.resync()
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
                }
            } else if (connected && a11yWasDown) {
                a11yWasDown = false
                // 终态（failsafe/done）绝不可被无障碍重绑强行复活；恢复运行必须先 resync
                if (pipeline?.isTerminal() == true) {
                    Log.i(TAG, "a11y 已恢复，但引擎处于终态，保持停机")
                } else {
                    Log.i(TAG, "a11y 已恢复 → 重同步续跑")
                    RuntimeBus.update { it.copy(message = "无障碍已恢复，继续除草") }
                    RuntimeBus.log("无障碍已恢复 → 重同步续跑")
                    pipeline?.resync()
                    pipeline?.resume()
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

        // v2 全日常引擎（docs/architecture.md）：单次装载 UiEncoder v1.1 + 后台异步 PP-OCRv4
        if (RuntimeBus.state.value.farmMode) {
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
        historyRecorded = false
        dev.j4ger.mower.MowerPrefs.ensureLoaded(this)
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
        // 非日常模式下仅统计捕获帧率（纯观察不注入任何点击）
        framesProcessed++
        if (framesProcessed % 20L == 0L) {
            RuntimeBus.update { it.copy(framesProcessed = framesProcessed) }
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
            return
        }
        service.tap(x, y)
        RuntimeBus.update { it.copy(tapsDispatched = it.tapsDispatched + 1) }
    }

    /** 手动转储下一帧（调试页 / CLI dump 命令）。 */
    fun dumpNextFrame() {
        dumpRequested = true
        RuntimeBus.log("已请求转储下一帧")
    }

    /** 热更新日常计划（不重载 ONNX Session，清空失败现场并从当前屏幕续跑）。 */
    fun reloadFarm() {
        val v2 = pipeline
        if (v2 == null) {
            RuntimeBus.log("热更失败：日常引擎未运行")
            return
        }
        failDumped = false
        failRing.clear()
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
        pipeline?.resync()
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

        /** 热更新日常计划（服务未运行时忽略）。 */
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

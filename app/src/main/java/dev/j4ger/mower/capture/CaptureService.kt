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
    private var farm: dev.j4ger.mower.core.FarmDriver? = null
    private var frameWidth = 0
    private var frameHeight = 0
    private var displayWidth = 0
    private var displayHeight = 0
    private var framesProcessed = 0L
    private var screenOff = false
    private var autoResumeRunnable: Runnable? = null
    /** 当前节流间隔（plan §3.5 三档：HIGH/LOW/PAUSED 中的前两档动态切换）。 */
    @Volatile
    private var frameIntervalMs = FRAME_INTERVAL_LOW_MS

    private val pollFrame = object : Runnable {
        override fun run() {
            val reader = imageReader
            if (reader == null || projection == null) return
            // 可见性看门狗（plan §3.3，M1 简化版：锁屏即 TARGET_HIDDEN）：挂起不空转
            val interactiveNow = powerManager.isInteractive
            if (!interactiveNow && !screenOff) {
                screenOff = true
                RuntimeBus.update { it.copy(targetHidden = true, message = "屏幕熄灭——挂起中") }
                Log.i(TAG, "watchdog: screen off → suspend")
            } else if (interactiveNow && screenOff) {
                screenOff = false
                core?.reset() // 恢复一律重同步，不对暂停期间的世界做假设
                RuntimeBus.update { it.copy(targetHidden = false, message = "已恢复（重同步）") }
                Log.i(TAG, "watchdog: screen on → resync")
            }
            if (!screenOff) {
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

    override fun onCreate() {
        super.onCreate()
        projectionManager = getSystemService(MediaProjectionManager::class.java)
        powerManager = getSystemService(PowerManager::class.java)
        createNotificationChannel()
        activeService = this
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
        try {
            startCapture(resultCode, resultData)
        } catch (e: Exception) {
            Log.e(TAG, "capture setup failed", e)
            RuntimeBus.update { it.copy(capturing = false, message = "捕获启动失败：${e.message}") }
            stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        captureHandler.removeCallbacksAndMessages(null)
        runCatching { imageReader?.close() }
        runCatching { virtualDisplay?.release() }
        // setSurface(null) 是暂停路径；此处为整条链路下线，直接 stop
        runCatching { projection?.stop() }
        core?.close()
        core = null
        activeService = null
        MowerAccessibilityService.instance?.setBorder(BorderMode.IDLE)
        RuntimeBus.update {
            it.copy(
                capturing = false, interactive = false, targetHidden = false,
                border = BorderMode.IDLE, message = "已停止",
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
        val (title, text) = if (state.farmMode) {
            val phaseLabel = when (state.farmPhase) {
                "nav" -> "导航中"
                "battle" -> "战斗进行中"
                "settle" -> "结算中"
                "done" -> "已完成"
                "failsafe" -> "已停机（需人工介入）"
                else -> "准备中"
            }
            val sanity = if (state.farmSanity >= 0) state.farmSanity.toString() else "?"
            "除草机：理智 $sanity · 第 ${state.farmRound}/$FARM_MAX_ROUNDS 轮" to phaseLabel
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

    /** 刷新常驻通知（农场进度变化时调用）。 */
    private fun updateNotification() {
        runCatching {
            getSystemService(NotificationManager::class.java)
                .notify(NOTIFICATION_ID, buildNotification())
        }.onFailure { Log.w(TAG, "notification update failed: ${it.message}") }
    }

    private fun startCapture(resultCode: Int, resultData: Intent) {
        val wm = getSystemService(android.view.WindowManager::class.java)
        val bounds = wm.maximumWindowMetrics.bounds
        displayWidth = bounds.width()
        displayHeight = bounds.height()
        // 同比例整数倍缩降（plan §3.4）：1220×2656 → 610×1328，内存/带宽约降 75%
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

        // 农场模式（plan §7.2）：指纹库随 APK 打包，逐帧 T1 → FSM → Action
        if (RuntimeBus.state.value.farmMode) {
            val dbText = runCatching {
                assets.open("screen_db.txt").bufferedReader().use { it.readText() }
            }.getOrElse {
                Log.e(TAG, "指纹库缺失，农场模式降级为回环模式: ${it.message}")
                null
            }
            if (dbText != null) {
                farm = dev.j4ger.mower.core.FarmDriver(
                    dbText = dbText,
                    config = uniffi.mower_core.FarmConfig(
                        sanityCost = FARM_SANITY_COST,
                        maxRounds = FARM_MAX_ROUNDS,
                        battleTimeoutMs = FARM_BATTLE_TIMEOUT_MS,
                        allowRefill = false,
                        initialSanity = RuntimeBus.state.value.sanityInput.toUInt(),
                        stepRetryLimit = 2u,
                    ),
                    dispatch = ::dispatchFarmAction,
                    onProgress = { tick ->
                        RuntimeBus.update {
                            it.copy(
                                farmPhase = tick.phase,
                                farmRound = tick.roundsDone.toLong(),
                                farmSanity = tick.sanity,
                                message = tick.note,
                            )
                        }
                        // 阶段转移即下发帧率档位（plan §7.4：转移即下发帧率模式）
                        applyFrameRate(tick.frameRate)
                        updateNotification()
                    },
                )
                Log.i(TAG, "farm mode: available=${farm?.available}")
            }
        }

        // 增强：帧率建议（plan §3.5，API 31+，仅 hint）
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            runCatching {
                reader.surface.setFrameRate(
                    30f, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT,
                )
            }
        }

        RuntimeBus.update {
            it.copy(
                frameSize = "$frameWidth×$frameHeight",
                framesProcessed = 0,
                lastAction = "—",
                message = "帧流已建立",
                border = BorderMode.MOWING,
                targetHidden = false,
            )
        }
        MowerAccessibilityService.instance?.setBorder(BorderMode.MOWING)
        captureHandler.postDelayed(pollFrame, frameIntervalMs)
        Log.i(TAG, "capture started: $frameWidth×$frameHeight (display $displayWidth×$displayHeight)")
    }

    private fun processImage(image: android.media.Image) {
        val rgba = rgbaBytes(image)

        // 农场模式优先：T1 识别 + FSM 决策（plan §7.2）
        farm?.let { driver ->
            framesProcessed++
            val screen = driver.onFrame(rgba, frameWidth, frameHeight)
            if (framesProcessed % 20L == 0L) {
                Log.i(TAG, "frame #$framesProcessed screen=${screen ?: "UNKNOWN"} phase=${driver.phase()}")
            }
            return
        }

        val core = core ?: return
        val decision = core.processFrame(rgba, frameWidth.toUInt(), frameHeight.toUInt())
        framesProcessed++
        val stats = decision.stats
        val actionDesc = when (val a = decision.action) {
            is Action.Tap -> {
                // 帧坐标 → 屏幕坐标（半分辨率反算）
                val sx = (a.x.toLong() * displayWidth / frameWidth).toInt()
                val sy = (a.y.toLong() * displayHeight / frameHeight).toInt()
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

    /** 农场 Action 执行：帧坐标 → 屏幕坐标换算后交由无障碍注入。 */
    private fun dispatchFarmAction(action: Action) {
        when (action) {
            is Action.Tap -> {
                val sx = (action.x.toLong() * displayWidth / frameWidth).toInt()
                val sy = (action.y.toLong() * displayHeight / frameHeight).toInt()
                dispatchTap(sx, sy)
            }
            is Action.Swipe -> {
                val x0 = (action.x0.toLong() * displayWidth / frameWidth).toInt()
                val y0 = (action.y0.toLong() * displayHeight / frameHeight).toInt()
                val x1 = (action.x1.toLong() * displayWidth / frameWidth).toInt()
                val y1 = (action.y1.toLong() * displayHeight / frameHeight).toInt()
                MowerAccessibilityService.instance?.swipe(x0, y0, x1, y1, action.ms)
            }
            Action.Back -> MowerAccessibilityService.instance?.globalBack()
            else -> Unit
        }
    }

    private fun dispatchTap(x: Int, y: Int) {
        val service = dev.j4ger.mower.accessibility.MowerAccessibilityService.instance
        if (service == null) {
            Log.w(TAG, "tap($x,$y) dropped: accessibility service not connected")
            return
        }
        service.tap(x, y)
        RuntimeBus.update { it.copy(tapsDispatched = it.tapsDispatched + 1) }
    }

    /** 运行中切换心跳点击（M1 回环验证开关）。 */
    fun setHeartbeat(enabled: Boolean) {
        if (enabled) core?.enableHeartbeatTap()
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
        Log.i(TAG, "INTERACTIVE: frame flow off, gestures cancelled")
        scheduleAutoResume()
    }

    private fun resumeFromInteractiveInternal() {
        if (!RuntimeBus.state.value.interactive) return
        cancelAutoResume()
        runCatching { virtualDisplay?.surface = imageReader?.surface }
        core?.reset() // 强制重同步：丢弃冻结差分基线
        RuntimeBus.update { it.copy(interactive = false, message = "已恢复（重同步）") }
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
        val channel = NotificationChannel(
            CHANNEL_ID, "除草机运行状态",
            NotificationManager.IMPORTANCE_LOW,
        )
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    companion object {
        private const val TAG = "Mower"
        private const val CHANNEL_ID = "mower_running"
        private const val NOTIFICATION_ID = 1
        private const val MAX_IMAGES = 3
        // LOW 模式 ~4fps（plan §3.5）；战斗监视 HIGH / 挂机 PAUSED 后续按状态机转移下发
        private const val FRAME_INTERVAL_LOW_MS = 250L   // ~4fps：导航/交互
        private const val FRAME_INTERVAL_IDLE_MS = 1000L // ~1fps：战斗等待/收工
        private const val AUTO_RESUME_MS = 10 * 60 * 1000L
        // 农场模式参数（1-7 关卡）
        private const val FARM_SANITY_COST = 6u
        private const val FARM_MAX_ROUNDS = 10u
        private const val FARM_BATTLE_TIMEOUT_MS = 240_000uL
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val ACTION_STOP = "dev.j4ger.mower.capture.STOP"

        fun start(activity: android.app.Activity, resultCode: Int, resultData: Intent) {
            val intent = Intent(activity, CaptureService::class.java)
                .putExtra(EXTRA_RESULT_CODE, resultCode)
                .putExtra(EXTRA_RESULT_DATA, resultData)
            ContextCompat.startForegroundService(activity, intent)
        }

        fun stop(context: android.content.Context) {
            context.stopService(Intent(context, CaptureService::class.java))
        }

        /** 运行中切换心跳点击（服务未运行时仅记录开关状态，下次启动生效）。 */
        fun setHeartbeat(enabled: Boolean) {
            activeService?.setHeartbeat(enabled)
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

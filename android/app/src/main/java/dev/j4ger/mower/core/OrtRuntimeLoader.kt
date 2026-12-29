package dev.j4ger.mower.core

import android.content.Context
import android.util.Log
import java.io.File

/**
 * 统一的 ONNX Runtime 动态库定位与预加载器（供日常引擎与作战引擎共享）。
 *
 * 为什么先调用 `System.loadLibrary("onnxruntime")` 再解析路径：
 * - Android 15 / AGP 默认 `extractNativeLibs=false`，`.so` 直接以 16 KB 对齐方式存放在 APK 内，
 *   `nativeLibraryDir` 下可能没有展开文件；先 `System.loadLibrary` 可将其载入进程 linker 命名空间，
 *   随后 Rust `ort load-dynamic` 传 `"libonnxruntime.so"` 即可直接命中已加载句柄；
 * - 若设备或调试包已展开到 `nativeLibraryDir`，则返回绝对路径以避免部分 ROM 命名空间隔离失败。
 */
object OrtRuntimeLoader {
    private const val TAG = "Mower"
    private const val LIB_SHORT_NAME = "onnxruntime"
    private const val LIB_SO_NAME = "libonnxruntime.so"

    @Volatile
    private var preloaded = false

    fun resolveLibPath(context: Context): String {
        if (!preloaded) {
            runCatching {
                System.loadLibrary(LIB_SHORT_NAME)
                preloaded = true
            }.onFailure {
                Log.w(TAG, "System.loadLibrary($LIB_SHORT_NAME) failed: ${it.message}")
            }
        }
        val nativeDir = context.applicationContext.applicationInfo?.nativeLibraryDir
        if (!nativeDir.isNullOrBlank()) {
            val candidate = File(nativeDir, LIB_SO_NAME)
            if (candidate.isFile && candidate.canRead()) {
                return candidate.absolutePath
            }
        }
        return LIB_SO_NAME
    }
}

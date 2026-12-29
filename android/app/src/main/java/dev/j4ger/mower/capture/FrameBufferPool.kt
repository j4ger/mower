package dev.j4ger.mower.capture

import android.media.Image
import android.os.SystemClock

/**
 * 捕获帧快照（自包含帧尺寸与单调时间戳）。
 *
 * 为什么帧本身必须携带 `width`/`height` 而不能引用服务字段 `frameWidth`/`frameHeight`：
 * 旋转热切换 `adaptToDisplay()` 瞬间，环形失败缓存里可能同时存在旧方向与新方向的帧；
 * 若按当前服务字段宽高去 `Bitmap.copyPixelsFromBuffer`，会直接触发 `Buffer not large enough` 崩溃。
 */
data class CapturedFrame(
    val rgba: ByteArray,
    val width: Int,
    val height: Int,
    val monoMs: Long,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is CapturedFrame) return false
        return width == other.width && height == other.height && monoMs == other.monoMs && rgba.contentEquals(other.rgba)
    }

    override fun hashCode(): Int {
        var result = rgba.contentHashCode()
        result = 31 * result + width
        result = 31 * result + height
        result = 31 * result + monoMs.hashCode()
        return result
    }
}

/**
 * 零 GC 帧字节缓冲池（严格遵守帧铁律：绝不经过 Java `Bitmap`）。
 *
 * 为什么必须池化：
 * 1328×610 RGBA 帧单帧约 3.2MB，4fps 下不池化每秒产生 ~13MB 短命大数组，
 * 会在 ART 触发高频 Young/Concurrent Copying GC，造成帧间隔抖动与游戏掉帧。
 */
class FrameBufferPool(private val capacity: Int = DEFAULT_CAPACITY) {

    private val lock = Any()
    private val pool = ArrayDeque<ByteArray>(capacity)
    private var expectedSize = 0

    /** 从池中借用指定字节长度的缓冲；尺寸变更时自动清空旧尺寸缓存。 */
    fun acquire(byteSize: Int): ByteArray {
        synchronized(lock) {
            if (byteSize != expectedSize) {
                pool.clear()
                expectedSize = byteSize
            }
            if (pool.isNotEmpty()) {
                return pool.removeLast()
            }
        }
        return ByteArray(byteSize)
    }

    /** 归还不再被引用的帧缓冲；尺寸过期或池满时直接丢弃交由 GC 回收。 */
    fun recycle(buf: ByteArray) {
        synchronized(lock) {
            if (buf.size == expectedSize && pool.size < capacity) {
                pool.addLast(buf)
            }
        }
    }

    /** 旋转或停流时清空池内缓冲，立刻释放大数组内存。 */
    fun clear() {
        synchronized(lock) {
            pool.clear()
            expectedSize = 0
        }
    }

    /**
     * 将 `ImageReader` 产出的 `RGBA_8888` 帧零 Bitmap 拷贝到紧凑 `ByteArray`（`stride == width * 4`）。
     * 无条件处理 GPU 对齐产生的 `rowStride > width * 4` 填充字节。
     */
    fun copyRgba(
        image: Image,
        monoMs: Long = SystemClock.elapsedRealtime(),
    ): CapturedFrame {
        val plane = image.planes[0]
        val buffer = plane.buffer
        buffer.rewind()
        val width = image.width
        val height = image.height
        val rowStride = plane.rowStride
        val rowLen = width * 4
        val totalBytes = rowLen * height
        val out = acquire(totalBytes)
        try {
            if (rowStride == rowLen) {
                buffer.get(out, 0, totalBytes)
            } else {
                var dstOffset = 0
                val limit = buffer.limit()
                for (row in 0 until height) {
                    val srcPos = row * rowStride
                    if (srcPos + rowLen > limit) break
                    buffer.position(srcPos)
                    buffer.get(out, dstOffset, rowLen)
                    dstOffset += rowLen
                }
            }
        } catch (t: Throwable) {
            // 拷贝异常时立刻归还已借用缓冲，避免零 GC 池出现泄漏
            recycle(out)
            throw t
        }
        return CapturedFrame(rgba = out, width = width, height = height, monoMs = monoMs)
    }

    companion object {
        const val DEFAULT_CAPACITY = 6
    }
}

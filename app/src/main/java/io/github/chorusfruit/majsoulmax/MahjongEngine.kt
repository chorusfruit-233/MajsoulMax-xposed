package io.github.chorusfruit.majsoulmax

import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString

@Serializable
internal data class Advice(
    val heading: String,
    val context: String = "",
    val metric: String = "",
    val counts: String = "",
    val waits: String = "",
    val other: String = "",
    val note: String = "",
    val defense: String = "",
    val idle: Boolean = false,
    val invalid: Boolean = false,
) {
    companion object {
        val waiting = Advice("等待开局", note = "识别到手牌后自动分析。拖动标题可移动面板。", idle = true)
        val unavailable = Advice("助手不可用", note = "请检查安装包是否完整，使用支持的 ARM 设备重试。", invalid = true)
    }
}

internal object MahjongEngine {
    private val loaded by lazy {
        runCatching { System.loadLibrary("mahjonghelper") }
            .onFailure { Log.w(TAG, "麻将助手加载失败 · ${it.javaClass.simpleName}") }.isSuccess
    }

    @JvmStatic private external fun analyze(data: ByteArray): ByteArray?

    /** Runs on a worker thread in both the game and the settings preview. */
    fun read(data: ByteArray): Advice {
        if (!loaded) return Advice.unavailable
        return runCatching {
            json.decodeFromString<Advice>(checkNotNull(analyze(data)).decodeToString())
        }.getOrElse {
            Log.w(TAG, "麻将助手分析失败 · ${it.javaClass.simpleName}")
            Advice.unavailable
        }
    }

    fun practice(hand: String) = read(json.encodeToString(mapOf("name" to "practice", "hand" to hand)).toByteArray())
}

/** Consume events in order. Only show the newest result, never a backlog of stale prompts. */
internal class TableAssistant(modulePath: String? = null) {
    private val ui = Handler(Looper.getMainLooper())
    private val generation = AtomicLong()
    private val worker = ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, ArrayBlockingQueue(64)).apply {
        allowCoreThreadTimeOut(true)
    }
    val panel = FloatingPanel { stop() }

    init {
        // Ordered before the first event. If the module APK is inaccessible,
        // the textual advice still works.
        if (modulePath != null) worker.execute {
            runCatching { TileArt.fromModule(modulePath) }
                .onFailure { Log.w(TAG, "无法加载牌面，将使用文字提示") }
        }
    }

    @Synchronized
    fun enqueue(bytes: ByteArray) {
        if (worker.isShutdown) return
        val index = generation.incrementAndGet()
        fun schedule(data: ByteArray) = worker.execute {
            val advice = MahjongEngine.read(data)
            if (generation.get() == index) ui.post {
                if (generation.get() == index) panel.show(advice)
            }
        }
        try {
            schedule(bytes)
        } catch (_: RejectedExecutionException) {
            // Dropping even one event can invalidate the hand. Resume only from
            // a new round or a fully decoded restore.
            worker.queue.clear()
            schedule("""{"name":"sync"}""".toByteArray())
        }
    }

    @Synchronized
    fun stop() {
        generation.incrementAndGet()
        worker.shutdownNow()
        panel.detach()
    }
}

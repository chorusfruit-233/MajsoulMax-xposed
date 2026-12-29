package io.github.chorusfruit.majsoulmax

import android.app.Activity
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.concurrent.thread
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

@Serializable
internal data class Advice(
    val heading: String,
    val context: String = "",
    val metric: String = "",
    val decision: String = "",
    val reason: String = "",
    val counts: String = "",
    val waits: String = "",
    val other: String = "",
    val note: String = "",
    val defense: String = "",
    val forecast: String = "",
    val neural: String = "",
    val mortal: MortalInput? = null,
    val idle: Boolean = false,
    val invalid: Boolean = false,
    val ticket: Long = 0,
    val depth: Int = 0,
    val samples: Int = 0,
) {
    companion object {
        val waiting = Advice("等待开局", note = "识别到手牌后自动分析。拖动标题可移动面板。", idle = true)
        val unavailable = Advice("助手不可用", note = "请检查安装包是否完整，使用支持的 ARM 设备重试。", invalid = true)
    }
}

internal object MahjongEngine {
    // Go's runtime and the live table are process-wide. A replacement class
    // loader must not start a second copy of that runtime.
    @Volatile var nativeMethods = 0L
        private set

    @JvmStatic private external fun bindings(): Long
    @JvmStatic private external fun rebind(methods: Long): Boolean

    fun restore(methods: Long) {
        if (methods != 0L) {
            check(rebind(methods))
            nativeMethods = methods
        }
    }

    private val loaded by lazy {
        runCatching {
            if (nativeMethods == 0L) {
                System.loadLibrary("mahjonghelper")
                nativeMethods = bindings()
            }
        }.onFailure { Log.w(TAG, "麻将助手加载失败 · ${it.javaClass.simpleName}") }.isSuccess
    }

    fun warmUp() { loaded }

    @JvmStatic private external fun analyze(data: ByteArray, applyOnly: Boolean, neural: Boolean): ByteArray?
    @JvmStatic private external fun step(ticket: Long, micros: Int): ByteArray?
    private val search = SearchBudget(::step)

    /** Runs on a worker thread in both the game and the settings preview. */
    @JvmOverloads fun read(
        data: ByteArray,
        applyOnly: Boolean = false,
        neural: Boolean = false,
        sanmaWins: Boolean = false,
    ): Advice {
        if (!loaded) return Advice.unavailable
        return runCatching {
            val result = analyze(data, applyOnly, neural)
            if (applyOnly) return Advice.waiting
            val advice = json.decodeFromString<Advice>(checkNotNull(result).decodeToString())
            if (advice.mortal?.sanmaWinOffer != true) advice
            else if (sanmaWins) advice.copy(neural = "")
            else advice.copy(mortal = null)
        }.getOrElse {
            Log.w(TAG, "麻将助手分析失败 · ${it.javaClass.simpleName}")
            Advice.unavailable
        }
    }

    fun refine(first: Advice, deadline: Long, current: () -> Boolean): Advice? {
        if (first.ticket == 0L) return null
        return runCatching { search.finish(first, deadline, current) }
            .onFailure { Log.w(TAG, "深搜已停止，保留首条建议 · ${it.javaClass.simpleName}") }
            .getOrNull()
    }

    fun practice(hand: String, neural: Boolean = false, sanma: Boolean = false) =
        read(buildJsonObject {
            put("name", "practice")
            put("hand", hand)
            put("players", if (sanma) 3 else 4)
        }.toString().encodeToByteArray(), neural = neural)
}

/**
 * Only a completed layer may replace the initial advice. Measured layer
 * time reflects the current device, scheduling pressure and throttling.
 * Native calls yield after at most one short slice plus an in-flight draw.
 */
internal class SearchBudget(
    private val advance: (Long, Int) -> ByteArray?,
    private val now: () -> Long = System::nanoTime,
) {
    fun finish(first: Advice, deadline: Long, current: () -> Boolean): Advice? {
        var ticket = first.ticket
        var best: Advice? = null
        var layerStart = now()
        try {
            while (ticket != 0L && current()) {
                val remaining = (deadline - now()) / 1000L
                if (remaining <= 0) break
                val bytes = advance(ticket, minOf(remaining, 2000L).toInt()) ?: return null
                if (bytes.isEmpty()) continue
                val result = json.decodeFromString<Advice>(bytes.decodeToString())
                val end = now()
                val previous = best ?: first
                val wider = result.depth == previous.depth && result.samples > previous.samples
                if (end > deadline || (result.depth <= previous.depth && !wider) ||
                    (result.ticket != 0L && result.ticket != ticket)) break
                ticket = result.ticket
                best = result
                // Deeper steps can get cheaper as paths reach tenpai. Never
                // stop those based on an expensive earlier layer. Once at
                // the wall, estimate the cost of another equal-sized batch.
                val elapsed = end - layerStart
                if (wider && deadline - end < elapsed + elapsed / 4) break
                layerStart = end
            }
        } finally {
            if (ticket != 0L) advance(ticket, 0)
        }
        return if (current()) best?.copy(ticket = 0L) else null
    }
}

/** Consume events in order. Only show the newest result, never a backlog of stale prompts. */
internal class TableAssistant(
    private val modulePath: String? = null,
    private var neuralMode: Boolean = false,
    private var sanmaWins: Boolean = false,
) {
    private val ui = Handler(Looper.getMainLooper())
    private val generation = AtomicLong()
    private val lifecycle = AtomicLong()
    @Volatile private var visible = false
    // A late reconnect can deliver over 140 draws and discards in a burst.
    // Keep the same bounded action capacity as the private restore feed.
    private val worker = ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, ArrayBlockingQueue(1024)).apply {
        allowCoreThreadTimeOut(true)
    }
    // Inference is independent of state updates. Keep at most the latest
    // waiting decision when another draw arrives during session startup.
    private val policy = ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, ArrayBlockingQueue(1),
        ThreadPoolExecutor.DiscardOldestPolicy()).apply { allowCoreThreadTimeOut(true) }
    val panel = FloatingPanel { stop() }
    private var tiles: Thread? = null

    init {
        modulePath?.let { path ->
            // Never queue the first hand behind PNG decoding. Text remains
            // readable until the complete, immutable tile set is available.
            worker.execute { MahjongEngine.warmUp() }
            tiles = thread(name = "MajsoulMax-Tiles", priority = Thread.MIN_PRIORITY) {
                runCatching { TileArt.fromModule(path) }
                    .onSuccess { ui.post { if (!worker.isShutdown) panel.refreshTiles() } }
                    .onFailure { Log.w(TAG, "无法加载牌面，将使用文字提示") }
            }
        }
    }

    fun attach(activity: Activity) {
        visible = true
        panel.attach(activity)
    }

    fun detach() {
        visible = false
        lifecycle.incrementAndGet()
        panel.detach()
    }

    @Synchronized
    fun changeMode(enabled: Boolean, wins: Boolean) {
        if (worker.isShutdown || (neuralMode == enabled && sanmaWins == wins)) return
        neuralMode = enabled
        sanmaWins = wins
        // Re-evaluate after all already queued actions. Never replay the last draw.
        enqueue("""{"name":"refresh"}""".toByteArray())
    }

    @Synchronized
    fun enqueue(bytes: ByteArray) {
        if (worker.isShutdown) return
        val index = generation.incrementAndGet()
        val neural = neuralMode
        val wins = sanmaWins
        // Queueing time counts against the budget. Stale events still
        // advance the table in order but do not start a new analysis.
        val deadline = System.nanoTime() + 80_000_000L
        fun schedule(data: ByteArray) = worker.execute {
            val advice = MahjongEngine.read(data, applyOnly = generation.get() != index, neural = neural, sanmaWins = wins)
            if (generation.get() != index) return@execute
            ui.post {
                if (generation.get() == index) panel.show(advice)
            }
            advice.mortal?.let { input ->
                policy.execute {
                    if (generation.get() == index) {
                        val decision = modulePath?.let { Mortal.fromModule(it, input) }
                        ui.post { if (generation.get() == index) panel.showMortal(decision) }
                    }
                }
            }
            val epoch = lifecycle.get()
            fun current() = visible && lifecycle.get() == epoch && generation.get() == index
            val refined = MahjongEngine.refine(advice, deadline, ::current)
            if (refined != null && current()) ui.post {
                if (current()) panel.show(refined, preserveScroll = true)
            }
        }
        try {
            schedule(bytes)
        } catch (_: RejectedExecutionException) {
            // Dropping even one event can invalidate the hand. Resume only from
            // a new round or a fully decoded restore.
            worker.queue.clear()
            worker.execute { MahjongEngine.read("""{"name":"sync"}""".toByteArray(), applyOnly = true) }
            // The triggering event itself can be the new round or restore.
            schedule(bytes)
        }
    }

    @Synchronized
    fun stop(drain: Boolean = false) {
        generation.incrementAndGet()
        // Only a code handoff drains already accepted actions. None of them
        // may issue suggestions or launch another policy job after retirement.
        if (drain) worker.shutdown() else worker.shutdownNow()
        policy.shutdownNow()
        tiles?.interrupt()
        ui.removeCallbacksAndMessages(null)
        detach()
    }

    val stopped get() = worker.isTerminated && policy.isTerminated && tiles?.isAlive != true

    fun awaitStop() {
        check(worker.awaitTermination(5, TimeUnit.SECONDS))
        check(policy.awaitTermination(5, TimeUnit.SECONDS))
        tiles?.join(5000)
        check(tiles?.isAlive != true)
        ui.removeCallbacksAndMessages(null)
    }
}

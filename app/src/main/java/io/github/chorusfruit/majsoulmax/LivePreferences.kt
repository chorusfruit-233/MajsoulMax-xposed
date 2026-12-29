package io.github.chorusfruit.majsoulmax

import android.content.SharedPreferences
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/** Preference edits do not request code reloads. Owned by one module generation. */
internal class LivePreferences(
    private val preferences: SharedPreferences?,
    private val defaults: () -> Snapshot,
    private val apply: (Snapshot) -> Unit,
) : SharedPreferences.OnSharedPreferenceChangeListener {
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val sequence = AtomicLong()
    @Volatile private var applied: String? = null

    private fun decode(raw: String?): Snapshot {
        if (raw == null) return defaults()
        require(raw.toByteArray().size <= 384 * 1024)
        val value = json.decodeFromString<Snapshot>(raw)
        require(value.catalog.character.isNotEmpty() && value.catalog.skin.isNotEmpty())
        return value.copy(config = value.config.checked())
    }

    // Subscribe before reading so an edit during cold start cannot be missed.
    fun start() {
        runCatching { preferences?.registerOnSharedPreferenceChangeListener(this) }
            .onFailure { Log.w(TAG, "框架不支持实时配置监听") }
        val raw = runCatching { preferences?.getString(SNAPSHOT, null) }.getOrNull()
        val value = runCatching { decode(raw) }.onFailure { Log.w(TAG, "配置无效，使用内置配置") }.getOrNull()
        apply(value ?: defaults())
        if (value != null) applied = raw
    }

    @Synchronized
    fun stop() {
        sequence.incrementAndGet()
        runCatching { preferences?.unregisterOnSharedPreferenceChangeListener(this) }
        worker.shutdownNow()
        main.removeCallbacksAndMessages(null)
    }

    fun awaitStop() {
        check(worker.awaitTermination(5, TimeUnit.SECONDS))
        main.removeCallbacksAndMessages(null)
    }

    @Synchronized
    override fun onSharedPreferenceChanged(prefs: SharedPreferences, key: String?) {
        if (worker.isShutdown || (key != null && key != SNAPSHOT)) return
        val ticket = sequence.incrementAndGet()
        worker.execute {
            if (sequence.get() != ticket) return@execute
            runCatching {
                val raw = prefs.getString(SNAPSHOT, null)
                if (raw == applied) return@execute
                val value = decode(raw)
                main.post {
                    if (sequence.get() == ticket && raw != applied) {
                        runCatching { apply(value) }
                            .onSuccess { applied = raw }
                            .onFailure { Log.w(TAG, "实时更新失败，保留原配置") }
                    }
                }
            }.onFailure { Log.w(TAG, "已忽略无效的配置更新") }
        }
    }
}

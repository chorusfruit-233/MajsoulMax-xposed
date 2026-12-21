package io.github.chorusfruit.majsoulmax

import android.content.SharedPreferences
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

/** API 102 live configuration. A module code reload would retire our JNI and Lua callbacks. */
internal class LivePreferences(
    private val preferences: SharedPreferences?,
    private val defaults: () -> Snapshot,
    private val apply: (Snapshot) -> Unit,
) : SharedPreferences.OnSharedPreferenceChangeListener {
    private val main = Handler(Looper.getMainLooper())
    private val worker = CoroutineScope(SupervisorJob() + Dispatchers.Default)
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

    override fun onSharedPreferenceChanged(prefs: SharedPreferences, key: String?) {
        if (key != null && key != SNAPSHOT) return
        val ticket = sequence.incrementAndGet()
        worker.launch {
            if (sequence.get() != ticket) return@launch
            runCatching {
                val raw = prefs.getString(SNAPSHOT, null)
                if (raw == applied) return@launch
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

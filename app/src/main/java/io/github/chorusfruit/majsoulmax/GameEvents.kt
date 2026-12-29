package io.github.chorusfruit.majsoulmax

import android.app.Activity
import android.app.AlertDialog
import android.app.Application
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.widget.Toast
import androidx.core.content.edit
import java.lang.ref.WeakReference
import java.net.HttpURLConnection
import java.net.Proxy
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.serialization.encodeToString

/** Delivery is ordered, bounded and never blocks Unity's render thread. */
internal class LocalHelper(private val settings: Settings) {
    private val url = settings.endpoint().toURL()
    private val queue = ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, ArrayBlockingQueue(64)).apply {
        allowCoreThreadTimeOut(true)
    }
    private val warned = AtomicBoolean()

    fun enqueue(data: ByteArray) {
        if (!settings.helperSwitch || data.size > MAX_EVENT) return
        try {
            queue.execute {
                runCatching { post(data) }.onFailure {
                    if (!warned.getAndSet(true)) Log.w(TAG, "本机助手不可用，请检查地址和协议")
                }
            }
        } catch (_: RejectedExecutionException) {
            if (!warned.getAndSet(true)) Log.w(TAG, "助手队列已满")
        }
    }

    val stopped get() = queue.isTerminated

    fun awaitStop() {
        check(queue.awaitTermination(5, TimeUnit.SECONDS))
    }

    fun stop() {
        queue.shutdownNow()
    }

    internal fun post(data: ByteArray) {
        if (queue.isShutdown) return
        check(settings.helperSwitch && data.size <= MAX_EVENT)
        val connection = url.openConnection(Proxy.NO_PROXY) as HttpURLConnection
        try {
            connection.instanceFollowRedirects = false
            connection.requestMethod = "POST"
            connection.connectTimeout = 1500
            connection.readTimeout = 2000
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(data.size)
            connection.outputStream.use { it.write(data) }
            check(connection.responseCode in 200..299)
        } finally {
            connection.disconnect()
        }
    }

    companion object { const val MAX_EVENT = 256 * 1024 }
}

internal class GameEvents(private val app: Application, private var snapshot: Snapshot, private val modulePath: String? = null) :
    Application.ActivityLifecycleCallbacks {
    private val settings get() = snapshot.config.settings
    private var assistant = if (settings.panelSwitch) TableAssistant(modulePath, settings.neuralMode, settings.sanmaWins) else null
    private var helper = if (settings.helperSwitch) LocalHelper(settings) else null
    private val main = Handler(Looper.getMainLooper())
    private val local by lazy { app.getSharedPreferences("io.github.chorusfruit.majsoulmax.choices", Context.MODE_PRIVATE) }
    private var current = WeakReference<Activity>(null)
    private var record: AlertDialog? = null
    private var retired = false
    // A feature may have been toggled off immediately before an APK upgrade.
    private val closingPanels = mutableListOf<TableAssistant>()
    private val closingHelpers = mutableListOf<LocalHelper>()

    init {
        // Also track the foreground activity while features are disabled.
        app.registerActivityLifecycleCallbacks(this)
    }

    // Only Android/host objects leave this generation. No view, listener,
    // coroutine, model or module-defined value is handed to the next loader.
    fun save(state: MutableMap<String, Any>) {
        state["app"] = app
        current.get()?.let { state["activity"] = it }
        assistant?.let { state["panel"] = it.panel.savePosition() }
    }

    fun restore(state: Map<*, *>) {
        val position = state["panel"] as? Bundle
        assistant?.let { active ->
            if (position != null) active.panel.restorePosition(position)
            if (position?.getBoolean("closed") == true) {
                active.stop()
            } else {
                val action = if (position != null) "refresh" else "reset"
                active.enqueue("""{"name":"$action"}""".toByteArray())
            }
        }
        (state["activity"] as? Activity)?.takeUnless { it.isDestroyed || it.isFinishing }?.let(::onActivityResumed)
    }

    fun retire() {
        retired = true
        app.unregisterActivityLifecycleCallbacks(this)
        main.removeCallbacksAndMessages(null)
        record?.dismiss()
        record = null
        current.clear()
        assistant?.stop(drain = true)
        helper?.stop()
    }

    fun awaitStop() {
        assistant?.awaitStop()
        helper?.awaitStop()
        closingPanels.forEach { it.awaitStop() }
        closingHelpers.forEach { it.awaitStop() }
        Mortal.release()
    }

    // Called on the main thread. Leave the existing assistant, scroll
    // position, in-flight analysis and current hand alone on unrelated edits.
    fun update(next: Snapshot) {
        val before = settings
        snapshot = next
        if (before.panelSwitch != settings.panelSwitch) {
            closingPanels.removeAll { it.stopped }
            assistant?.let { it.stop(); closingPanels.add(it) }
            assistant = if (settings.panelSwitch) TableAssistant(modulePath, settings.neuralMode, settings.sanmaWins).also { active ->
                // Do not resume an old native hand after missing game events.
                active.enqueue("""{"name":"reset"}""".toByteArray())
                current.get()?.takeUnless { it.isFinishing || it.isDestroyed }?.let(active::attach)
            } else null
        } else if (before.neuralMode != settings.neuralMode || before.sanmaWins != settings.sanmaWins) {
            assistant?.changeMode(settings.neuralMode, settings.sanmaWins)
        }
        if (before.helperSwitch != settings.helperSwitch || before.apiUrl != settings.apiUrl ||
            before.sendAction != settings.sendAction || before.sendMethod != settings.sendMethod) {
            closingHelpers.removeAll { it.stopped }
            helper?.let { it.stop(); closingHelpers.add(it) }
            helper = if (settings.helperSwitch) LocalHelper(settings) else null
        }
    }

    fun withLocalChoices(value: Snapshot = snapshot): Config {
        val config = value.config
        if (!config.settings.rememberChoices || local.getString("revision", "") != value.revision) return config
        return runCatching {
            config.copy(profile = json.decodeFromString<Profile>(checkNotNull(local.getString("profile", null)))).checked()
        }.getOrDefault(config)
    }

    fun accept(kind: Int, data: ByteArray) {
        if (retired) return
        when (kind) {
            1 -> helper?.enqueue(data)
            2 -> if (settings.modSwitch && settings.rememberChoices && data.size <= MAX_CONFIG_BYTES) {
                runCatching {
                    val profile = json.decodeFromString<Profile>(data.decodeToString()).normalized()
                    local.edit {
                        putString("revision", snapshot.revision)
                        putString("profile", json.encodeToString(profile))
                    }
                }.onFailure { Log.w(TAG, "已忽略无效的装扮选择") }
            }
            3 -> if (settings.modSwitch && settings.showRecords && data.size <= 8192) {
                main.post { if (settings.modSwitch && settings.showRecords) showRecord(data.decodeToString()) }
            }
            4 -> if (data.size <= 160) status(data.decodeToString())
            5 -> if (data.size <= LocalHelper.MAX_EVENT) assistant?.enqueue(data)
        }
    }

    fun status(message: String) {
        Log.i(TAG, message)
        if (assistant != null && (message == "当前框架未启用原生模块接口" || message == "没有找到兼容的 ToLua 消息接口")) {
            main.post { assistant?.panel?.show(Advice("未接入游戏", note = message, idle = true)) }
        }
        if (settings.showStatus) main.post { Toast.makeText(app, "雀魂 Max · $message", Toast.LENGTH_SHORT).show() }
    }

    private fun showRecord(text: String) {
        val activity = current.get() ?: return
        if (activity.isDestroyed || activity.isFinishing) return
        record?.dismiss()
        record = AlertDialog.Builder(activity)
            .setTitle("牌谱视角 · 仅本机")
            .setMessage(text)
            .setNegativeButton("关闭", null)
            .setPositiveButton("复制") { _, _ ->
                activity.getSystemService(ClipboardManager::class.java)
                    .setPrimaryClip(ClipData.newPlainText("牌谱", text))
            }.show().apply { setOnDismissListener { if (record === it) record = null } }
    }

    override fun onActivityResumed(activity: Activity) {
        if (retired) return
        current = WeakReference(activity)
        assistant?.attach(activity)
    }

    override fun onActivityPaused(activity: Activity) {
        if (current.get() === activity) {
            assistant?.detach()
            current.clear()
        }
    }
    override fun onActivityCreated(activity: Activity, state: Bundle?) = Unit
    override fun onActivityStarted(activity: Activity) = Unit
    override fun onActivityStopped(activity: Activity) = Unit
    override fun onActivitySaveInstanceState(activity: Activity, state: Bundle) = Unit
    override fun onActivityDestroyed(activity: Activity) = onActivityPaused(activity)
}

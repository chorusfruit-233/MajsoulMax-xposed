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

    internal fun post(data: ByteArray) {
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

internal class GameEvents(private val app: Application, private val snapshot: Snapshot, modulePath: String? = null) :
    Application.ActivityLifecycleCallbacks {
    private val settings = snapshot.config.settings
    private val assistant = if (settings.panelSwitch) TableAssistant(modulePath) else null
    private val helper = if (settings.helperSwitch) LocalHelper(settings) else null
    private val main = Handler(Looper.getMainLooper())
    private val local by lazy { app.getSharedPreferences("io.github.chorusfruit.majsoulmax.choices", Context.MODE_PRIVATE) }
    private var current = WeakReference<Activity>(null)

    init {
        if (assistant != null || settings.modSwitch && settings.showRecords) app.registerActivityLifecycleCallbacks(this)
    }

    fun withLocalChoices(): Config {
        val config = snapshot.config
        if (!settings.rememberChoices || local.getString("revision", "") != snapshot.revision) return config
        return runCatching {
            config.copy(profile = json.decodeFromString<Profile>(checkNotNull(local.getString("profile", null)))).checked()
        }.getOrDefault(config)
    }

    fun accept(kind: Int, data: ByteArray) {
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
                main.post { showRecord(data.decodeToString()) }
            }
            4 -> if (data.size <= 160) status(data.decodeToString())
            5 -> if (data.size <= LocalHelper.MAX_EVENT) assistant?.enqueue(data)
        }
    }

    fun status(message: String) {
        Log.i(TAG, message)
        if (assistant != null && (message == "当前框架未启用原生模块接口" || message == "没有找到兼容的 ToLua 消息接口")) {
            main.post { assistant.panel.show(Advice("未接入游戏", note = message, idle = true)) }
        }
        if (settings.showStatus) main.post { Toast.makeText(app, "雀魂 Max · $message", Toast.LENGTH_SHORT).show() }
    }

    private fun showRecord(text: String) {
        val activity = current.get() ?: return
        if (activity.isDestroyed || activity.isFinishing) return
        AlertDialog.Builder(activity)
            .setTitle("牌谱视角 · 仅本机")
            .setMessage(text)
            .setNegativeButton("关闭", null)
            .setPositiveButton("复制") { _, _ ->
                activity.getSystemService(ClipboardManager::class.java)
                    .setPrimaryClip(ClipData.newPlainText("牌谱", text))
            }.show()
    }

    override fun onActivityResumed(activity: Activity) {
        current = WeakReference(activity)
        assistant?.panel?.attach(activity)
    }

    override fun onActivityPaused(activity: Activity) {
        if (current.get() === activity) {
            assistant?.panel?.detach()
            current.clear()
        }
    }
    override fun onActivityCreated(activity: Activity, state: Bundle?) = Unit
    override fun onActivityStarted(activity: Activity) = Unit
    override fun onActivityStopped(activity: Activity) = Unit
    override fun onActivitySaveInstanceState(activity: Activity, state: Bundle) = Unit
    override fun onActivityDestroyed(activity: Activity) = onActivityPaused(activity)
}

package io.github.chorusfruit.majsoulmax

import android.app.Application
import android.content.Context
import android.content.SharedPreferences
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.edit
import io.github.libxposed.service.XposedService
import io.github.libxposed.service.XposedServiceHelper
import java.util.UUID
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

fun bundled(read: (String) -> String): Snapshot {
    val settings = read("settings.json")
    val config = Config(json.decodeFromString(settings), json.decodeFromString(read("settings.mod.json")))
    val version = json.parseToJsonElement(settings).jsonObject.getValue("liqiVersion").jsonPrimitive.content
    return Snapshot(config.checked(), Catalog.parse(version, read("max_data.yaml")), "bundled-$version")
}

data class Framework(
    val name: String = "",
    val api: Int = 0,
    val scope: Set<String> = emptySet(),
    val running: Set<String> = emptySet(),
    val synced: Boolean = false,
)

// RemotePreferences applies edits to its in-memory map before asking the remote
// service to commit. A cached value by itself can't confirm a previous write.
internal fun SharedPreferences.syncSnapshot(payload: String, confirmed: Boolean): Boolean =
    (confirmed && getString(SNAPSHOT, null) == payload) ||
        edit().putString(SNAPSHOT, payload).commit()

class MaxApp : Application(), XposedServiceHelper.OnServiceListener {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val lock = Mutex()
    private val local by lazy { getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE) }
    private var service: XposedService? = null
    private val defaults by lazy {
        bundled { assets.open(it).readLimited(MAX_CATALOG_BYTES).decodeToString() }
    }

    internal val wardrobeNames by lazy {
        val data = assets.open("wardrobe_names.json").readLimited(MAX_CATALOG_BYTES)
        json.decodeFromString<WardrobeNames>(data.decodeToString(throwOnInvalidSequence = true))
    }

    var snapshot by mutableStateOf<Snapshot?>(null)
        private set
    var draft by mutableStateOf(Config())
    var framework by mutableStateOf(Framework())
        private set
    var updating by mutableStateOf(false)
        private set
    var message by mutableStateOf("")
    var initializationError by mutableStateOf(false)
        private set

    override fun onCreate() {
        super.onCreate()
        scope.launch {
            runCatching {
                val restored = withContext(Dispatchers.IO) {
                    TileArt.load { assets.open(it) }
                    wardrobeNames // Warm the offline name index off the UI thread, including on upgrades.
                    val stored = local.getString(SNAPSHOT, null)
                    if (stored == null) defaults else json.decodeFromString<Snapshot>(stored).let {
                        it.copy(config = it.config.checked())
                    }
                }
                snapshot = restored
                draft = restored.config
                refresh()
                if (restored.config.settings.autoUpdate &&
                    System.currentTimeMillis() - local.getLong("lastCheck", 0) >= TimeUnit.HOURS.toMillis(24)) {
                    updateCatalog()
                }
            }.onFailure {
                initializationError = true
                message = "读取配置失败，请重置后再导入备份"
            }
        }
        XposedServiceHelper.registerListener(this)
    }

    override fun onServiceBind(service: XposedService) {
        scope.launch {
            if (this@MaxApp.service !== service) framework = Framework()
            this@MaxApp.service = service
            refresh()
        }
    }

    override fun onServiceDied(service: XposedService) {
        scope.launch {
            if (this@MaxApp.service === service) {
                this@MaxApp.service = null
                framework = Framework()
            }
        }
    }

    fun refresh() {
        scope.launch {
            lock.withLock { sync() }
        }
    }

    private suspend fun sync() {
        val active = service ?: return
        val value = snapshot ?: return
        val confirmed = framework.synced
        val state = withContext(Dispatchers.IO) {
            runCatching {
                val api = active.apiVersion
                val running = runCatching { active.runningTargets.map { it.processName }.toSet() }.getOrDefault(emptySet())
                val bound = active.scope.toSet()
                val ok = api >= 102 && runCatching {
                    val prefs = active.getRemotePreferences(PREFERENCES)
                    val payload = json.encodeToString(value)
                    prefs.syncSnapshot(payload, confirmed)
                }.getOrDefault(false)
                Framework(active.frameworkName, api, bound, running, ok)
            }.getOrDefault(Framework())
        }
        if (service === active) framework = state
    }

    fun save() {
        val copy = draft
        scope.launch {
            lock.withLock {
                runCatching {
                    val config = copy.checked()
                    persist(Snapshot(config, checkNotNull(snapshot).catalog, UUID.randomUUID().toString()))
                    if (draft == copy) draft = config
                    message = when {
                        framework.synced -> "已同步，重启游戏后应用"
                        framework.api == 0 -> "已保存到本机，等待框架连接"
                        else -> "已保存到本机，同步失败。请检查框架后刷新状态"
                    }
                }.onFailure { message = it.message ?: "保存失败" }
            }
        }
    }

    private suspend fun persist(value: Snapshot) {
        withContext(Dispatchers.IO) {
            check(local.edit().putString(SNAPSHOT, json.encodeToString(value)).commit()) { "本机存储写入失败" }
        }
        snapshot = value
        framework = framework.copy(synced = false)
        sync()
    }

    fun reset() {
        scope.launch {
            lock.withLock {
                runCatching {
                    val fresh = withContext(Dispatchers.IO) { defaults.copy(revision = UUID.randomUUID().toString()) }
                    persist(fresh)
                    draft = fresh.config
                    initializationError = false
                    message = "已恢复内置配置和索引"
                }.onFailure { message = "无法恢复内置配置" }
            }
        }
    }

    fun updateCatalog() {
        if (updating) return
        val current = snapshot ?: return
        updating = true
        scope.launch {
            try {
                val next = withContext(Dispatchers.IO) { Updates.latest(current.catalog.version) }
                lock.withLock {
                    if (next != null && snapshot?.catalog == current.catalog) {
                        persist(checkNotNull(snapshot).copy(catalog = next))
                        message = "索引已更新至 ${next.version}，重启游戏后应用"
                    } else {
                        message = "资源索引已是最新版本"
                    }
                    local.edit { putLong("lastCheck", System.currentTimeMillis()) }
                }
            } catch (_: Exception) {
                message = "暂时无法更新，继续使用原有资源索引"
            } finally {
                updating = false
            }
        }
    }
}

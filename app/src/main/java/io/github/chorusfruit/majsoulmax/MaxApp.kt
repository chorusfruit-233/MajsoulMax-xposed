package io.github.chorusfruit.majsoulmax

import android.app.Application
import android.content.Context
import android.content.SharedPreferences
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.edit
import io.github.libxposed.service.HookedTarget
import io.github.libxposed.service.HotReloadResult
import io.github.libxposed.service.XposedService
import io.github.libxposed.service.XposedServiceHelper
import java.util.UUID
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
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

internal fun HookedTarget.State?.canReload() = this == HookedTarget.State.STALE || this == HookedTarget.State.FAILED

data class Framework(
    val name: String = "",
    val api: Int = 0,
    val scope: Set<String> = emptySet(),
    val targets: Map<String, HookedTarget.State> = emptyMap(),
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
        private set
    var reviewingImport by mutableStateOf(false)
        private set
    var saveFailed by mutableStateOf(false)
        private set
    private var pending: Job? = null
    private var editNumber = 0L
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

    // Updates normally trigger autoHotReload in the framework. Offer an
    // explicit retry only for running, scoped main processes on old code.
    fun reload(pkg: String) {
        val active = service ?: return
        if (pkg !in clients || pkg !in framework.scope || framework.api < 102) return
        scope.launch {
            val submitted = withContext(Dispatchers.IO) {
                runCatching {
                    val target = active.runningTargets.singleOrNull { it.processName == pkg && it.state.canReload() }
                        ?: return@runCatching false
                    active.hotReloadModule(target, null) { _, result ->
                        scope.launch callback@{
                            if (service !== active) return@callback
                            message = when (result.status()) {
                                HotReloadResult.Status.SUCCEEDED -> "模块已热重载"
                                HotReloadResult.Status.PROCESS_DIED -> "游戏已退出，启动后会加载新版"
                                HotReloadResult.Status.IN_PROGRESS -> "正在热重载，请稍后刷新"
                                HotReloadResult.Status.UNSUPPORTED -> "框架暂不支持热重载，请重启游戏"
                                HotReloadResult.Status.FAILED -> if (result.message() == null)
                                    "旧模块无法交接，请重启一次游戏" else "热重载失败，请检查框架日志或重启游戏"
                            }
                            refresh()
                        }
                    }
                    true
                }.getOrDefault(false)
            }
            if (service === active) {
                if (!submitted) message = "未提交热重载，请确认游戏进程状态"
                refresh()
            }
        }
    }

    private suspend fun sync() {
        val active = service ?: return
        val value = snapshot ?: return
        val confirmed = framework.synced
        val state = withContext(Dispatchers.IO) {
            runCatching {
                val api = active.apiVersion
                val targets = runCatching {
                    active.runningTargets.filter { it.processName in clients }.associate { it.processName to it.state }
                }.getOrDefault(emptyMap())
                val bound = active.scope.toSet()
                val ok = api >= 102 && runCatching {
                    val prefs = active.getRemotePreferences(PREFERENCES)
                    val payload = json.encodeToString(value)
                    prefs.syncSnapshot(payload, confirmed)
                }.getOrDefault(false)
                Framework(active.frameworkName, api, bound, targets, ok)
            }.getOrDefault(Framework())
        }
        if (service === active) framework = state
    }

    fun edit(value: Config, imported: Boolean = false) {
        pending?.cancel()
        pending = null
        editNumber++
        draft = value
        saveFailed = false
        reviewingImport = (imported || reviewingImport) && value != snapshot?.config
        if (reviewingImport) return
        pending = scope.launch {
            delay(300)
            pending = null
            save(automatic = true)
        }
    }

    fun discard() {
        pending?.cancel()
        pending = null
        editNumber++
        draft = checkNotNull(snapshot).config
        saveFailed = false
        reviewingImport = false
    }

    fun flush() {
        if (pending != null) save(automatic = true)
    }

    fun save(automatic: Boolean = false) {
        pending?.cancel()
        pending = null
        val number = editNumber
        val copy = draft
        // A clean manual save means "reapply", overriding local selections.
        val reapply = !automatic && copy == snapshot?.config
        scope.launch {
            lock.withLock {
                if (number != editNumber || automatic && reviewingImport) return@withLock
                runCatching {
                    val previous = checkNotNull(snapshot)
                    val config = copy.checked()
                    if (config != previous.config || reapply) {
                        val revision = if (reapply || config.profile != previous.config.profile) {
                            UUID.randomUUID().toString()
                        } else previous.revision
                        persist(previous.copy(config = config, revision = revision))
                    }
                    if (number != editNumber) return@withLock
                    draft = config
                    reviewingImport = false
                    saveFailed = false
                    if (!automatic) message = when {
                        framework.synced -> "已同步，游戏将自动读取新配置"
                        framework.api == 0 -> "已保存到本机，等待框架连接"
                        else -> "已保存到本机，同步失败。请检查框架后刷新状态"
                    }
                }.onFailure {
                    if (number == editNumber) {
                        saveFailed = true
                        message = when {
                            runCatching { copy.settings.endpoint() }.isFailure -> "未保存，请检查「牌局」中的本机地址"
                            else -> it.message ?: "保存失败，请重试"
                        }
                    }
                }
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
        pending?.cancel()
        pending = null
        val number = ++editNumber
        scope.launch {
            lock.withLock {
                runCatching {
                    val fresh = withContext(Dispatchers.IO) { defaults.copy(revision = UUID.randomUUID().toString()) }
                    persist(fresh)
                    if (number == editNumber) {
                        draft = fresh.config
                        reviewingImport = false
                        saveFailed = false
                    }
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
                        message = "索引已更新至 ${next.version}"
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

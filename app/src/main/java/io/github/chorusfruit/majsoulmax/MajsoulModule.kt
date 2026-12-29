package io.github.chorusfruit.majsoulmax

import android.app.Application
import android.app.Instrumentation
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.util.Log
import io.github.libxposed.api.XposedModule
import io.github.libxposed.api.XposedModuleInterface.HotReloadedParam
import io.github.libxposed.api.XposedModuleInterface.HotReloadingParam
import io.github.libxposed.api.XposedModuleInterface.ModuleLoadedParam
import io.github.libxposed.api.XposedModuleInterface.PackageReadyParam
import java.util.concurrent.FutureTask
import java.util.zip.ZipFile
import kotlinx.serialization.encodeToString

class MajsoulModule : XposedModule() {
    private var process: String? = null
    @Volatile private var changes: LivePreferences? = null
    private var events: GameEvents? = null
    private var port = 0L
    private var helperCrc = -1L

    override fun onModuleLoaded(param: ModuleLoadedParam) {
        if (!param.isSystemServer) process = param.processName
    }

    override fun onPackageReady(param: PackageReadyParam) {
        val name = param.packageName
        if (!param.isFirstPackage || name != process || name !in clients || apiVersion < 102) return
        val create = Instrumentation::class.java.getDeclaredMethod("callApplicationOnCreate", Application::class.java)
        hook(create).setId("majsoulmax.application").intercept { chain ->
            val app = chain.getArg(0) as Application
            if (app.packageName == name && changes == null) {
                runCatching { initialize(app, null) }.onFailure {
                    log(Log.WARN, TAG, "Module inactive: ${it.javaClass.simpleName}")
                }
            }
            chain.proceed()
        }
    }

    // API 102 can invoke both callbacks on a framework worker. Lifecycle and
    // window changes must finish on Android's main thread before we return.
    private fun <T> onMain(action: () -> T): T {
        if (Looper.myLooper() === Looper.getMainLooper()) return action()
        val task = FutureTask(action)
        check(Handler(Looper.getMainLooper()).post(task))
        return task.get()
    }

    override fun onHotReloading(param: HotReloadingParam): Boolean {
        if (process !in clients || changes == null) return false
        val state = HashMap<String, Any>()
        val old = onMain {
            val target = checkNotNull(events)
            target.save(state)
            state["port"] = port
            state["versions"] = NativeBridge.saveVersions()
            state["helperCrc"] = helperCrc
            state["engine"] = MahjongEngine.nativeMethods
            // Let the framework validate the host-only state before teardown.
            param.setSavedInstanceState(state)
            if (!NativeBridge.retire(port)) return@onMain null
            val listener = checkNotNull(changes)
            listener.stop()
            target.retire()
            changes = null
            events = null
            listener to target
        } ?: return false
        old.first.awaitStop()
        old.second.awaitStop()
        // A first warm-up can finish while previously accepted draws drain.
        if (state["engine"] != MahjongEngine.nativeMethods) {
            state["engine"] = MahjongEngine.nativeMethods
            param.setSavedInstanceState(state)
        }
        return true
    }

    override fun onHotReloaded(param: HotReloadedParam) {
        // Application.onCreate is not replayed. Its one-shot hook is obsolete.
        param.oldHookHandles.forEach { it.unhook() }
        check(!param.isSystemServer && param.processName in clients)
        process = param.processName
        val state = param.savedInstanceState as Map<*, *>
        val app = state["app"] as Application
        check(app.packageName == process)
        onMain { initialize(app, state) }
    }

    private fun initialize(app: Application, saved: Map<*, *>?) {
        // LSPosed has no API for removing a library notification. Load its tiny
        // process shim once. The bridge, Lua bundle and models come from this APK.
        port = if (saved == null) {
            System.loadLibrary("majsoulmax")
            NativeBridge.bootstrap()
        } else saved["port"] as Long
        check(port != 0L) { "框架未提供原生模块接口" }
        System.loadLibrary("maxruntime")
        if (saved != null) {
            NativeBridge.restoreVersions(saved["versions"] as IntArray)
            MahjongEngine.restore(saved["engine"] as Long)
        }
        val path = moduleApplicationInfo.sourceDir
        val abis = if (Process.is64Bit()) Build.SUPPORTED_64_BIT_ABIS else Build.SUPPORTED_32_BIT_ABIS
        val packagedCrc = runCatching {
            ZipFile(path).use { apk ->
                abis.firstNotNullOfOrNull { apk.getEntry("lib/$it/libmahjonghelper.so")?.crc }
            }
        }.getOrNull() ?: -1L
        helperCrc = if (MahjongEngine.nativeMethods == 0L) packagedCrc else saved?.get("helperCrc") as? Long ?: -1L
        val prefs = runCatching { getRemotePreferences(PREFERENCES) }.getOrNull()
        val listener = LivePreferences(prefs, defaults = {
            ZipFile(path).use { apk ->
                bundled { asset ->
                    apk.getInputStream(apk.getEntry("assets/$asset")).use { it.readLimited(MAX_CATALOG_BYTES).decodeToString() }
                }
            }
        }) { snapshot ->
            val target = events ?: GameEvents(app, snapshot, path).also { events = it }
            val config = target.withLocalChoices(snapshot)
            val data = json.encodeToString(snapshot.copy(config = config)).toByteArray()
            NativeBridge.publish(target, snapshot, data)
        }
        try {
            listener.start()
            if (saved != null) checkNotNull(events).restore(saved)
            check(NativeBridge.connect(port)) { "原生回调未连接" }
            changes = listener
        } catch (failure: Throwable) {
            listener.stop()
            events?.retire()
            events = null
            NativeBridge.abort()
            throw failure
        }
        val version = BuildConfig.VERSION_NAME
        if (saved != null) {
            val note = if (helperCrc != packagedCrc) " · 传统引擎将在下次启动时更新" else ""
            events?.status("已热重载 $version$note")
        }
        val action = if (saved == null) "loaded" else "hot reloaded"
        log(Log.INFO, TAG, "API 102 · ${app.packageName} · pid=${Process.myPid()} · $action $version")
    }
}

internal const val TAG = "MajsoulMax"

// Callbacks from an in-flight frame must not use the new HTTP destination
// or wardrobe revision. A continuously enabled panel still needs every draw.
internal class EventVersions {
    var current = 0
        private set
    private var panelSince = 0

    fun save() = intArrayOf(current, panelSince)

    fun restore(state: IntArray) {
        current = state[0]
        panelSince = state[1]
    }

    fun advance(panel: Boolean) {
        current++
        if (!panel) panelSince = 0 else if (panelSince == 0) panelSince = current
    }

    fun accepts(kind: Int, version: Int): Boolean = if (kind == 5) {
        panelSince != 0 && version in panelSince..current
    } else version == current
}

internal object NativeBridge {
    private var events: GameEvents? = null
    private val versions = EventVersions()

    @JvmStatic
    @Synchronized
    fun publish(target: GameEvents, snapshot: Snapshot, payload: ByteArray) {
        val next = versions.current + 1
        if (!configure(payload, next)) {
            target.status("当前框架未启用原生模块接口")
            error("Native configuration rejected")
        }
        target.update(snapshot)
        versions.advance(snapshot.config.settings.panelSwitch)
        events = target
    }

    fun saveVersions() = versions.save()
    fun restoreVersions(saved: IntArray) = versions.restore(saved)

    // Never hold the onEvent monitor while waiting for an in-flight Lua call.
    fun retire(port: Long): Boolean {
        if (!disconnect(port)) return false
        events = null
        return true
    }

    @JvmStatic external fun bootstrap(): Long
    @JvmStatic external fun connect(port: Long): Boolean
    @JvmStatic external fun abort()
    @JvmStatic private external fun disconnect(port: Long): Boolean
    @JvmStatic private external fun configure(payload: ByteArray, generation: Int): Boolean

    @Synchronized
    @JvmStatic
    private fun onEvent(kind: Int, data: ByteArray, version: Int) {
        if (versions.accepts(kind, version)) events?.accept(kind, data)
    }
}

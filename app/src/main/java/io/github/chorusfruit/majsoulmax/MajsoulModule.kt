package io.github.chorusfruit.majsoulmax

import android.app.Application
import android.app.Instrumentation
import android.util.Log
import io.github.libxposed.api.XposedModule
import io.github.libxposed.api.XposedModuleInterface.ModuleLoadedParam
import io.github.libxposed.api.XposedModuleInterface.PackageReadyParam
import java.util.zip.ZipFile
import kotlinx.serialization.encodeToString

class MajsoulModule : XposedModule() {
    private var process: String? = null
    // SharedPreferences only guarantees a weak reference to its listeners.
    private var changes: LivePreferences? = null

    override fun onModuleLoaded(param: ModuleLoadedParam) {
        if (!param.isSystemServer) process = param.processName
    }

    override fun onPackageReady(param: PackageReadyParam) {
        val name = param.packageName
        if (!param.isFirstPackage || name != process || name !in clients || apiVersion < 102) return
        // Application is available here, before UnityPlayer starts loading native libraries.
        val create = Instrumentation::class.java.getDeclaredMethod("callApplicationOnCreate", Application::class.java)
        hook(create).setId("majsoulmax.application").intercept { chain ->
            val app = chain.getArg(0) as Application
            if (app.packageName == name) {
                runCatching { initialize(app) }.onFailure {
                    log(Log.WARN, TAG, "Module inactive: ${it.javaClass.simpleName}")
                }
            }
            chain.proceed()
        }
    }

    private fun initialize(app: Application) {
        if (changes != null) return
        // The native library must be present when Unity starts, including
        // when the first enabled feature will arrive from a later edit.
        System.loadLibrary("majsoulmax")
        val path = moduleApplicationInfo.sourceDir
        val prefs = runCatching { getRemotePreferences(PREFERENCES) }.getOrNull()
        var events: GameEvents? = null
        changes = LivePreferences(prefs, defaults = {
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
            log(Log.INFO, TAG, "API 102 · ${app.packageName} · ${snapshot.catalog.version}")
        }.also { it.start() }
    }
}

internal const val TAG = "MajsoulMax"

// Callbacks from an in-flight frame must not use the new HTTP destination
// or wardrobe revision. A continuously enabled panel still needs every draw.
internal class EventVersions {
    var current = 0
        private set
    private var panelSince = 0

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

    @JvmStatic private external fun configure(payload: ByteArray, generation: Int): Boolean

    @Synchronized
    @JvmStatic
    private fun onEvent(kind: Int, data: ByteArray, version: Int) {
        if (versions.accepts(kind, version)) events?.accept(kind, data)
    }
}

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
        val raw = runCatching { getRemotePreferences(PREFERENCES).getString(SNAPSHOT, null) }.getOrNull()
        val snapshot = if (raw == null) {
            ZipFile(moduleApplicationInfo.sourceDir).use { apk ->
                bundled { asset -> apk.getInputStream(apk.getEntry("assets/$asset")).readLimited(MAX_CATALOG_BYTES).decodeToString() }
            }
        } else {
            json.decodeFromString<Snapshot>(raw)
        }
        val settings = snapshot.config.settings
        if (!settings.active) return
        System.loadLibrary("majsoulmax")
        val events = GameEvents(app, snapshot, moduleApplicationInfo.sourceDir)
        val config = events.withLocalChoices().checked()
        val data = json.encodeToString(snapshot.copy(config = config)).toByteArray()
        NativeBridge.start(events, data)
        log(Log.INFO, TAG, "API 102 · ${app.packageName} · ${snapshot.catalog.version}")
    }
}

internal const val TAG = "MajsoulMax"

internal object NativeBridge {
    @Volatile private var events: GameEvents? = null

    @Synchronized
    fun start(target: GameEvents, payload: ByteArray) {
        if (events != null) return
        events = target
        if (!configure(payload)) {
            events = null
            target.status("当前框架未启用原生模块接口")
        }
    }

    @JvmStatic private external fun configure(payload: ByteArray): Boolean

    @JvmStatic
    private fun onEvent(kind: Int, data: ByteArray) {
        events?.accept(kind, data)
    }
}

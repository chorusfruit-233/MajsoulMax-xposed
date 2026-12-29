package io.github.chorusfruit.majsoulmax

import android.app.Application
import android.app.Instrumentation
import android.content.SharedPreferences
import io.github.libxposed.service.HookedTarget
import io.github.libxposed.api.XposedModuleInterface.HotReloadingParam
import io.github.libxposed.api.XposedInterface
import io.github.libxposed.api.XposedModuleInterface.ModuleLoadedParam
import io.github.libxposed.api.XposedModuleInterface.PackageReadyParam
import java.lang.reflect.Proxy
import org.junit.Assert.*
import org.junit.Test

/** Use the actual API 102 interfaces without starting a framework or a game process. */
class ModuleTest {
    private inline fun <reified T> stub(crossinline call: (String, Array<out Any?>) -> Any?) =
        Proxy.newProxyInstance(T::class.java.classLoader, arrayOf(T::class.java)) { _, method, args ->
            call(method.name, args ?: emptyArray())
        } as T

    @Test fun oldFramesCanOnlyAdvanceAnUninterruptedPrivatePanel() {
        val versions = EventVersions()
        versions.advance(panel = true)
        versions.advance(panel = true)
        for (kind in 1..4) {
            assertFalse(versions.accepts(kind, 1))
            assertTrue(versions.accepts(kind, 2))
        }
        assertTrue(versions.accepts(5, 1))
        assertFalse(versions.accepts(5, 3))
        versions.advance(panel = false)
        assertFalse(versions.accepts(5, 2))
        versions.advance(panel = true)
        assertFalse(versions.accepts(5, 2))
        assertFalse(versions.accepts(5, 3))
        assertTrue(versions.accepts(5, 4))
    }

    @Test fun codeUpdatesKeepOnlyContinuousPrivateVersions() {
        val old = EventVersions()
        old.advance(true)
        old.advance(true)
        val next = EventVersions()
        next.restore(old.save())
        next.advance(true)
        assertTrue(next.accepts(5, 1))
        assertTrue(next.accepts(5, 2))
        for (kind in 1..4) assertFalse(next.accepts(kind, 2))
        assertTrue(next.accepts(2, 3))
        next.advance(false)
        next.advance(true)
        assertFalse(next.accepts(5, 3))
    }

    @Test fun reloadRequiresInitializedGameAndOutdatedTarget() {
        assertTrue(HookedTarget.State.STALE.canReload())
        assertTrue(HookedTarget.State.FAILED.canReload())
        assertFalse(HookedTarget.State.RELOADING.canReload())
        assertFalse(HookedTarget.State.UP_TO_DATE.canReload())
        assertFalse(null.canReload())
        assertFalse(MajsoulModule().onHotReloading(stub<HotReloadingParam> { method, _ -> error(method) }))
    }

    @Test fun failedRemoteWriteIsRetriedEvenIfCached() {
        var commits = 0
        var cache: String? = null
        lateinit var editor: SharedPreferences.Editor
        editor = stub { method, args ->
            when (method) {
                "putString" -> {
                    assertEquals(SNAPSHOT, args[0])
                    cache = args[1] as String
                    editor
                }
                "commit" -> ++commits > 1
                else -> error(method)
            }
        }
        val prefs = stub<SharedPreferences> { method, _ ->
            when (method) {
                "getString" -> cache
                "edit" -> editor
                else -> error(method)
            }
        }
        val first = prefs.syncSnapshot("a", false)
        assertFalse(first)
        assertEquals("a", cache)
        assertTrue(prefs.syncSnapshot("a", first))
        assertTrue(prefs.syncSnapshot("a", true))
        assertEquals(2, commits)
        assertTrue(prefs.syncSnapshot("b", true))
        assertEquals(3, commits)
    }

    @Test fun onlyFirstPackageInSupportedMainProcessesIsHooked() {
        val hooked = mutableListOf<String>()
        fun launch(pkg: String, process: String, first: Boolean = true, system: Boolean = false) {
            val entry = MajsoulModule()
            lateinit var builder: XposedInterface.HookBuilder
            builder = stub { method, args ->
                when (method) {
                    "setId" -> {
                        assertEquals("majsoulmax.application", args.single())
                        builder
                    }
                    "intercept" -> {
                        assertTrue(args[0] is XposedInterface.Hooker)
                        hooked.add(pkg)
                        stub<XposedInterface.HookHandle> { _, _ -> null }
                    }
                    else -> error(method)
                }
            }
            val framework = stub<XposedInterface> { method, args ->
                assertEquals("hook", method)
                assertEquals(Instrumentation::class.java.getDeclaredMethod("callApplicationOnCreate", Application::class.java),
                    args.single())
                builder
            }
            entry.attachFramework(framework) {}
            entry.onModuleLoaded(stub<ModuleLoadedParam> { method, _ ->
                when (method) {
                    "getProcessName" -> process
                    "isSystemServer" -> system
                    else -> error(method)
                }
            })
            entry.onPackageReady(stub<PackageReadyParam> { method, _ ->
                when (method) {
                    "getPackageName" -> pkg
                    "isFirstPackage" -> first
                    else -> error(method)
                }
            })
        }
        launch("android", "android", system = true)
        launch("unrelated", "unrelated")
        for (pkg in clients.keys) {
            launch(pkg, "$pkg:remote")
            launch(pkg, pkg, first = false)
            launch(pkg, pkg, system = true)
            launch(pkg, pkg)
        }
        assertEquals(clients.keys.toList(), hooked)
    }
}

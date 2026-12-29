package io.github.chorusfruit.majsoulmax

import com.sun.net.httpserver.HttpServer
import java.io.File
import java.io.ByteArrayInputStream
import java.net.InetSocketAddress
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.serialization.encodeToString
import org.junit.Assert.*
import org.junit.Test

class ConfigTest {
    private fun asset(name: String) = File("src/main/assets/$name").readText()
    private val defaults by lazy { bundled(::asset) }

    @Test fun officialPackageAndScopeAreConsistent() {
        val base = File("src/main/resources/META-INF/xposed")
        assertEquals(clients.keys.toList(), File(base, "scope.list").readLines())
        assertEquals("com.soulgamechst.majsoul", clients.keys.first())
        val metadata = File(base, "module.prop").readLines()
        assertTrue(metadata.containsAll(listOf("minApiVersion=102", "targetApiVersion=102", "staticScope=true")))
    }

    @Test fun allBundledCharactersHaveSkinsAndRoundTrip() {
        val data = defaults.catalog
        assertTrue(data.character.size >= 123)
        assertTrue(data.skin.size >= 504)
        data.character.forEach {
            assertTrue(defaultSkin(it) in data.skin)
            assertTrue(defaults.config.profile.skin(it) in data.skin)
        }
        assertEquals(400101, defaultSkin(200001))
        assertEquals(40012501, defaultSkin(20000125))
        assertEquals(defaults, json.decodeFromString<Snapshot>(json.encodeToString(defaults)))
        assertFalse(defaults.config.settings.helperSwitch)
        assertFalse(defaults.config.settings.panelSwitch)
        assertFalse(defaults.config.settings.neuralMode)
    }

    @Test fun floatingPanelIsIndependentOfTheLegacyHelperAndWardrobe() {
        val old = json.decodeFromString<Settings>("""{"modSwitch":false,"helperSwitch":false}""")
        assertFalse(old.panelSwitch)
        assertFalse(old.neuralMode)
        assertFalse(old.sanmaWins)
        assertFalse(old.copy(neuralMode = true).active)
        assertFalse(old.active)
        val panel = old.copy(panelSwitch = true, neuralMode = true, sanmaWins = true, sendMethod = emptyList(), sendAction = emptyList())
        assertTrue(panel.active)
        val restored = defaults.config.importData(json.encodeToString(Config(settings = panel)))
        assertEquals(panel, restored.settings)
        assertFalse(restored.settings.helperSwitch)
    }

    @Test fun truncatedOrMalformedDataIsRejected() {
        val original = asset("max_data.yaml")
        for (raw in listOf("", "- 123", "character:\n- x", "bad:\n$original",
                original.substringBefore("endings:"), original.replaceFirst("- 200001", "- 200002"),
                original.replace("emoji:", "emoji:\n  - 10"), original.replaceFirst("- 400101", "- 111"))) {
            assertTrue(runCatching { Catalog.parse("test", raw) }.isFailure)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayInputStream(ByteArray(512)).readLimited(511)
        }
    }

    @Test fun legacyImportDoesNotCarrySecretsOrEnableNetworking() {
        val config = defaults.config
        val imported = config.importData("""{"helperSwitch":true,"autoUpdate":true,"githubToken":"private","proxyAddr":"ignored"}""")
        assertFalse(imported.settings.helperSwitch)
        assertFalse(imported.settings.autoUpdate)
        assertFalse(json.encodeToString(imported).contains("private"))
        assertEquals(config.profile, imported.profile)
        val mod = config.importData("""{"mainChar":20000125,"nickname":"月","presetIndex":99}""")
        assertEquals(40012501, mod.profile.skin(mod.profile.mainChar))
        assertEquals(0, mod.profile.presetIndex)
        assertEquals("月", mod.profile.nickname)
        assertEquals(mod, config.importData(json.encodeToString(mod)))
        assertThrows(IllegalStateException::class.java) { config.importData("""{"other":12}""") }
    }

    @Test fun partialBackupPreservesOtherSectionAndRejectsUnknownFieldsAlone() {
        val config = defaults.config.copy(settings = Settings(modSwitch = false))
        val mod = config.importData("""{"profile":{"nickname":"鹿"}}""")
        assertEquals(config.settings, mod.settings)
        val updated = mod.importData("""{"settings":{"sendAction":["ActionNoTile","ActionNoTile"]}}""")
        assertEquals(mod.profile, updated.profile)
        assertEquals(listOf("ActionNoTile"), updated.settings.sendAction)
        assertThrows(IllegalArgumentException::class.java) { mod.importData("""{"profile":{"typo":1}}""") }
        assertThrows(IllegalArgumentException::class.java) { mod.importData("""{"settings":{}}""") }
    }

    @Test fun malformedPresetsAndUnknownActionsAreRejected() {
        val p = Profile(viewsPresets = listOf(listOf(Slot(5, 22, 1, listOf(3, 3)), Slot(0, 1, 0, listOf(1)))))
        val normalized = p.normalized()
        assertEquals(10, normalized.viewsPresets.size)
        assertEquals(listOf(Slot(5, 0, 1, listOf(3)), Slot(0, 1)), normalized.viewsPresets[0])
        assertThrows(IllegalArgumentException::class.java) {
            p.copy(viewsPresets = listOf(listOf(Slot(1), Slot(1)))).normalized()
        }
        assertThrows(IllegalArgumentException::class.java) {
            p.copy(randomCharPool = listOf(listOf(200001, 400202))).normalized()
        }
        assertThrows(IllegalArgumentException::class.java) { Config(Settings(sendAction = listOf("ReqLogin"))).checked() }
    }

    @Test fun endpointMustBeLoopback() {
        assertEquals("/majsoul", defaults.config.settings.endpoint().path)
        for (url in listOf("http://localhost:12121/majsoul", "http://localhost:12121/", "https://127.0.0.1:4", "http://[::1]:9999/")) {
            assertNotNull(Settings(apiUrl = url).endpoint())
        }
        for (url in listOf("https://example.org:1", "http://127.1:1", "ftp://localhost:1",
                "https://localhost:2@other.test", "http://localhost:80/?q=x", "http://127.0.0.1:65536",
                "http://127.0.0.1:80/path", "http://localhost.evil.test:80/", "http://127.0.0.1")) {
            assertTrue(url, runCatching { Settings(apiUrl = url).endpoint() }.isFailure)
        }
    }

    @Test fun helperPostsUtf8AndNeverFollowsRedirects() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val count = AtomicInteger(0)
        val body = """{"tile":"一"}""".toByteArray()
        server.createContext("/majsoul") { exchange ->
            val valid = exchange.requestMethod == "POST" && exchange.requestBody.readBytes().contentEquals(body)
            val n = count.incrementAndGet()
            if (n == 2) exchange.responseHeaders.add("Location", "/majsoul")
            exchange.sendResponseHeaders(if (!valid) 400 else if (n == 2) 302 else 200, -1)
            exchange.close()
        }
        server.start()
        try {
            val helper = LocalHelper(Settings(helperSwitch = true, apiUrl = "http://127.0.0.1:${server.address.port}/majsoul"))
            helper.post(body)
            assertThrows(IllegalStateException::class.java) { helper.post(body) }
            assertThrows(IllegalStateException::class.java) { LocalHelper(Settings()).post(body) }
            assertEquals(2, count.get())
        } finally { server.stop(0) }
    }

    @Test fun updateVerifiesDigestBeforeReplacingCatalog() {
        val data = asset("max_data.yaml").toByteArray()
        val digest = MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
        val metadata = """{"tag_name":"next","assets":[{"name":"max_data.yaml","digest":"sha256:$digest"}]}""".toByteArray()
        assertNull(Updates.latest("next") { _, _ -> metadata })
        assertEquals(defaults.catalog.copy(version = "next"), Updates.latest("old") { url, _ ->
            if (url.endsWith("latest")) metadata else data
        })
        assertThrows(IllegalArgumentException::class.java) {
            Updates.latest("old") { url, _ -> if (url.endsWith("latest")) metadata else data + 10.toByte() }
        }
    }
}

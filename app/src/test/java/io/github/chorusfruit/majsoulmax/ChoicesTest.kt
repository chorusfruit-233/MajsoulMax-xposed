package io.github.chorusfruit.majsoulmax

import android.app.Application
import androidx.test.core.app.ApplicationProvider
import kotlinx.serialization.encodeToString
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ChoicesTest {
    @Test fun choicesFollowThePublishedRevisionAndIgnoreInvalidUpdates() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val shipped = bundled { app.assets.open(it).bufferedReader().use { stream -> stream.readText() } }
        val settings = shipped.config.settings.copy(showRecords = false)
        val saved = shipped.copy(config = shipped.config.copy(settings = settings))
        val local = saved.config.profile.copy(nickname = "本机", mainChar = 20000125)
        val events = GameEvents(app, saved)
        events.accept(2, json.encodeToString(local).toByteArray())
        events.accept(2, """{"mainChar":-1}""".toByteArray())
        events.accept(2, ByteArray(MAX_CONFIG_BYTES + 1))
        assertEquals(local, GameEvents(app, saved).withLocalChoices().profile)
        assertEquals(saved.config, GameEvents(app, saved.copy(revision = "reapplied")).withLocalChoices())
        val disabled = saved.copy(config = saved.config.copy(settings = settings.copy(rememberChoices = false)))
        val ignored = GameEvents(app, disabled)
        assertEquals(disabled.config, ignored.withLocalChoices())
        ignored.accept(2, json.encodeToString(local.copy(nickname = "略过")).toByteArray())
        assertEquals(local, GameEvents(app, saved).withLocalChoices().profile)
    }
}

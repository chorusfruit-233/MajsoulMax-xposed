package io.github.chorusfruit.majsoulmax

import android.graphics.Rect
import android.graphics.Region
import android.os.Looper
import android.text.Spanned
import android.text.style.ReplacementSpan
import android.view.MotionEvent
import android.view.View
import android.view.SurfaceView
import android.view.ViewGroup
import android.view.ViewTreeObserver
import android.widget.TextView
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.core.view.descendants
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import kotlinx.serialization.encodeToString
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config as RoboConfig
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@RoboConfig(sdk = [35], qualifiers = "zh-rCN-w390dp-h840dp-xhdpi")
class FloatingPanelTest {
    @get:Rule val compose = createAndroidComposeRule<MainActivity>()
    private val root get() = compose.activity.window.decorView as ViewGroup
    private fun text(value: String) = root.descendants.filterIsInstance<TextView>().firstOrNull { it.text.toString() == value }
    private fun control(name: String) = root.descendants.first { it.contentDescription == name }

    private fun waitFor(check: () -> Boolean) {
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            check()
        }
        compose.waitForIdle()
    }

    private fun ready(): MaxApp {
        val app = compose.activity.application as MaxApp
        waitFor { app.snapshot != null }
        return app
    }

    private fun artworkCount(text: CharSequence) =
        (text as Spanned).getSpans(0, text.length, ReplacementSpan::class.java).size

    @Test fun allTilesRenderAndKeepAccessibleNames() {
        ready()
        assertEquals(37, TileArt.codes.distinct().size)
        val names = TileArt.codes.map(TileArt::name)
        assertEquals(37, names.distinct().size)
        assertEquals("赤五筒", TileArt.name("0p"))
        assertEquals("白板", TileArt.name("5z"))
        for (code in TileArt.codes) {
            val tile = checkNotNull(TileArt[code])
            assertEquals(150, tile.width)
            assertEquals(216, tile.height)
        }
        val line = names.joinToString(" ")
        val tiles = TileArt.inline(line, 40)
        assertEquals(line, tiles.toString())
        assertEquals(37, artworkCount(tiles))
        assertEquals(3, artworkCount(TileArt.inline("用四索赤五索吃 → 打 红中", 40)))
    }

    @Test fun tilePickerCountsRedFivesAndValidatesHandSize() {
        ready()
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("选牌").performScrollTo().performClick()
        compose.onNodeWithText("已选 14 张").assertExists()
        compose.onNodeWithContentDescription("移除红中").performClick()
        compose.onNodeWithText("已选 13 张").assertExists()
        compose.onNodeWithText("使用手牌").assertIsEnabled()
        compose.onNodeWithContentDescription("加入赤五万").performClick()
        compose.onNodeWithText("已选 14 张").assertExists()
        compose.onNodeWithText("清空").performClick()
        compose.onNodeWithText("使用手牌").assertIsNotEnabled()
        compose.onNodeWithContentDescription("加入赤五万").performClick()
        compose.onNodeWithContentDescription("加入赤五万").assertIsNotEnabled()
        repeat(3) { compose.onNodeWithContentDescription("加入五万").performClick() }
        compose.onNodeWithContentDescription("加入五万").assertIsNotEnabled()
        compose.onNodeWithText("示例").performClick()
        compose.onNodeWithContentDescription("移除红中").performClick()
        compose.onNodeWithText("使用手牌").performClick()
        compose.onNodeWithContentDescription("红中").assertDoesNotExist()
    }

    @Test fun settingsPreviewRunsNativeAnalysisWithoutAFrameworkOrHttp() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        // Exercise the production Kotlin -> JNI -> Go -> Kotlin path.
        assertTrue(MahjongEngine.practice("123m").invalid)
        assertEquals("打 红中", MahjongEngine.practice("123m456p678s55z34m7z").heading)
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("试算并预览悬浮窗").performScrollTo().performClick()
        waitFor { text("打 红中") != null }
        compose.runOnIdle {
            assertNotNull(text("打 红中")!!.compoundDrawables[0])
            assertEquals(2, artworkCount(text("二万×3  五万×4")!!.text))
            assertNotNull(text("进张   2 种 · 7 枚"))
            assertNotNull(text("建议立直"))
            assertNotNull(text("暗听无役，立直后可荣和"))
            assertFalse(app.draft.settings.panelSwitch)
            assertFalse(app.draft.settings.helperSwitch)
            control("关闭面板").performClick()
            assertNull(text("打 红中"))
        }
        compose.onNodeWithText("麻将助手悬浮窗").performScrollTo().performClick()
        compose.runOnIdle {
            assertTrue(app.draft.settings.panelSwitch)
            assertFalse(app.draft.settings.helperSwitch)
        }
    }

    @Test fun winAdviceAndGameOfferRemainDistinctWhenCollapsed() {
        val app = ready()
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("三麻和牌判断（实验）").assertDoesNotExist()
        compose.onNodeWithText("神经网络分析").performScrollTo().performClick()
        compose.onNodeWithText("三麻和牌判断（实验）").performScrollTo().performClick()
        val panel = FloatingPanel(preview = true)
        val input = MortalInput("{}", List(46) { if (it == 43) "荣和" else "" }, List(37) { false })
        compose.runOnIdle {
            assertTrue(app.draft.settings.sanmaWins)
            panel.show(Advice("可荣和", mortal = input))
            panel.attach(compose.activity)
            panel.showMortal("跳过荣和")
            assertNotNull(text("Mortal-S42 · 跳过荣和"))
            assertNotNull(text("可荣和"))
            control("收起面板").performClick()
            assertNotNull(text("●  跳过荣和"))
            panel.show(Advice("可自摸"))
            assertNull(text("●  跳过荣和"))
            assertNotNull(text("●  可自摸"))
            panel.detach()
        }
    }

    @Test fun sanmaPreviewUsesDedicatedModel() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("神经网络分析").performScrollTo().performClick()
        compose.onNodeWithText("三麻").performScrollTo().performClick()
        compose.onNodeWithText("选牌").performScrollTo().performClick()
        compose.onNodeWithContentDescription("加入二万").assertDoesNotExist()
        compose.onNodeWithContentDescription("加入赤五万").assertDoesNotExist()
        compose.onNodeWithText("取消").performScrollTo().performClick()
        compose.onNodeWithText("模型示例").performScrollTo().performClick()
        waitFor { text("Mortal 三麻 · 拔北") != null }
        compose.runOnIdle { control("关闭面板").performClick() }
    }

    @Test fun neuralSwitchRunsModelExampleWithoutEnablingTheGameOrHttp() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("神经网络分析").performScrollTo().performClick()
        compose.onNodeWithText("模型示例").performScrollTo().performClick()
        waitFor { text("轻量模型 · 5 摸预计降 1.01 向听") != null }
        waitFor {
            root.descendants.filterIsInstance<TextView>().any { it.text.startsWith("Mortal-S42 · 打 ") }
        }
        compose.runOnIdle {
            assertTrue(app.draft.settings.neuralMode)
            assertFalse(app.draft.settings.panelSwitch)
            assertFalse(app.draft.settings.helperSwitch)
            assertNotNull(text("打 西风"))
        }
        compose.onNodeWithText("神经网络分析").performScrollTo().performClick()
        waitFor { text("轻量模型 · 5 摸预计降 1.01 向听") == null }
        compose.runOnIdle {
            assertFalse(app.draft.settings.neuralMode)
            assertNotNull(text("●  离线试算  ·  东家"))
            control("关闭面板").performClick()
        }
    }

    @Test fun liveModeSwitchReusesTheCurrentHandAndPanel() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        val base = app.snapshot!!.copy(config = Config(settings = Settings(modSwitch = false, panelSwitch = true)))
        val neural = base.copy(config = base.config.copy(settings = base.config.settings.copy(neuralMode = true)))
        val events = GameEvents(app, base)
        val start = """{"name":"start","players":4,"self":0,"dealer":0,
            "tiles":["1m","2m","3m","4m","5m","6m","7m","8m","2p","4p","6p","5s","6s","8s"]}"""
        compose.runOnIdle {
            events.onActivityResumed(compose.activity)
            events.accept(5, start.toByteArray())
        }
        waitFor { text("打 八索") != null }
        val title = compose.runOnIdle {
            events.update(neural)
            checkNotNull(text("●  麻将助手  ·  东一局"))
        }
        waitFor { text("轻量模型 · 5 摸预计降 1.35 向听") != null }
        compose.runOnIdle {
            assertSame(title, text("●  麻将助手  ·  东一局"))
            events.update(base)
        }
        waitFor { text("轻量模型 · 5 摸预计降 1.35 向听") == null }
        compose.runOnIdle {
            assertSame(title, text("●  麻将助手  ·  东一局"))
            assertNotNull(text("打 八索"))
            events.update(base.copy(config = Config()))
        }
    }

    @Test fun riichiDecisionFollowsTheDiscardInBothPanelSizes() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val dama = MahjongEngine.practice("1122334455667m7z")
        assertEquals("建议暗听", dama.decision)
        assertTrue(dama.reason.contains("满贯"))
        val partial = MahjongEngine.practice("11233456789m333p")
        val panel = FloatingPanel(preview = true)
        compose.runOnIdle {
            panel.show(dama)
            panel.attach(compose.activity)
            assertNotNull(text(dama.decision))
            assertNotNull(text(dama.reason))
            assertNotNull(text(dama.note))
            control("收起面板").performClick()
            assertNotNull(text("●  建议暗听 · 打 红中")!!.compoundDrawables[0])
            panel.show(partial)
            assertNull(text("●  建议暗听 · 打 红中"))
            text("●  建议立直 · 打 一万")!!.performClick()
            assertNotNull(text("建议立直"))
            assertEquals(1, artworkCount(text("暗听可荣和  三万×2")!!.text))
            assertNull(text(dama.reason))
            panel.show(Advice("已立直"))
            assertNull(text("建议立直"))
            assertNull(text(partial.reason))
            panel.detach()
        }
    }

    @Test fun nativeForecastAndLegalWaitsReachThePanel() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val forecast = MahjongEngine.practice("2357m7789p469s157z")
        assertEquals("3 向听", forecast.metric)
        assertEquals("8 种 · 27 枚", forecast.counts)
        assertEquals("两摸内降低向听数 约 48.1%", forecast.note)
        val partial = MahjongEngine.practice("23m456p678s55s#234p")
        val panel = FloatingPanel(preview = true)
        compose.runOnIdle {
            panel.show(forecast)
            panel.attach(compose.activity)
            assertNotNull(text(forecast.note))
            assertEquals(8, artworkCount(text(forecast.waits)!!.text))
            panel.show(partial)
            assertNull(text(forecast.note))
            assertNotNull(text("片听 · 仅列有役待牌"))
            assertEquals(1, artworkCount(text("四万×4")!!.text))
            panel.detach()
        }
    }

    @Test fun nativeRefinementReplacesForecastAndRejectsObsoleteTickets() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val stale = MahjongEngine.practice("2357m7789p469s157z")
        val first = MahjongEngine.practice("12345678m246p568s")
        assertEquals(2, first.depth)
        assertTrue(stale.ticket > 0L && first.ticket != stale.ticket)
        val deadline = System.nanoTime() + 5_000_000_000L
        assertNull(MahjongEngine.refine(stale, deadline) { true })
        val final = checkNotNull(MahjongEngine.refine(first, deadline) { true })
        assertEquals(17, final.depth)
        assertEquals("已推演至流局 · 512 组", final.forecast)
        assertTrue(final.note.contains("自摸约"))
        assertEquals(512, final.samples)
        assertEquals(0L, final.ticket)
        val panel = FloatingPanel(preview = true)
        compose.runOnIdle {
            panel.show(first)
            panel.attach(compose.activity)
            assertNotNull(text(first.note))
            panel.show(final, preserveScroll = true)
            assertNull(text(first.note))
            assertNotNull(text(final.note))
            assertNotNull(text(final.forecast))
            assertNotNull(text(final.heading)!!.compoundDrawables[0])
            panel.detach()
        }
    }

    @Test fun practiceScreenUpdatesTheAttachedPanelAfterSearching() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("输入牌谱").performScrollTo().performClick()
        compose.onNodeWithText("手牌").performTextReplacement("12345678m246p568s")
        compose.onNodeWithText("试算并预览悬浮窗").performScrollTo().performClick()
        waitFor {
            root.descendants.filterIsInstance<TextView>().any { it.text.contains("摸内听牌约") }
        }
        compose.runOnIdle {
            assertNotNull(text("打 八索"))
            control("关闭面板").performClick()
            assertNull(text("打 八索"))
        }
    }

    @Test fun nextSeatCanDrawEighteenTimesIncludingTheLastTile() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val start = """{"name":"start","self":1,"players":4,"dealer":0,"left":69,
            "tiles":["1m","2m","3m","4m","5m","6m","7m","8m","2p","4p","6p","5s","6s"]}"""
        val first = MahjongEngine.read(start.toByteArray())
        val result = checkNotNull(MahjongEngine.refine(first, System.nanoTime() + 5_000_000_000L) { true })
        assertEquals(18, result.depth)
        assertEquals("已推演至流局 · 512 组", result.forecast)
        val last = MahjongEngine.read("""{"name":"draw","seat":1,"tile":"8s","left":0}""".toByteArray())
        assertEquals("已无后续自摸", last.forecast)
        assertEquals(0, last.depth)
        assertEquals(0L, last.ticket)
        MahjongEngine.read("""{"name":"end"}""".toByteArray())
    }

    @Test fun newerRoundWinsAgainstQueuedSearch() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val assistant = TableAssistant()
        val start = """{"name":"start","self":0,"players":4,"dealer":0,"left":69,
            "tiles":["1m","2m","3m","4m","5m","6m","7m","8m","2p","4p","6p","5s","6s","8s"]}""".toByteArray()
        compose.runOnIdle {
            assistant.attach(compose.activity)
            assistant.enqueue(start)
        }
        waitFor { text("打 八索") != null }
        compose.runOnIdle {
            assistant.enqueue("""{"name":"discard","seat":0,"tile":"8s"}""".toByteArray())
            assistant.enqueue("""{"name":"draw","seat":0,"tile":"7s","left":60}""".toByteArray())
            assistant.enqueue("""{"name":"end"}""".toByteArray())
        }
        waitFor { text("●  本局结束") != null }
        compose.runOnIdle {
            assertNull(text("打 八索"))
            assistant.stop()
        }
    }

    @Test fun reconnectRestoresEastThreeWithPonAndContinuesOnTheNextDraw() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val assistant = TableAssistant()
        val restore = """{"name":"restore","snapshot":{"self":0,"dealer":2,"seat":3,"left":10,
            "tiles":["1m","2m","3m","3m","4m","7m","6p","8p","5s","5s"],"doras":["8p"],
            "table":[{"river":["1z","6z","6z","2z"],"melds":[{"mode":1,
                "tiles":["3s","3s","3s"],"froms":[0,2,0]}]},
                {"river":["4s","4z","5z"],"riichi":true},{"river":["1p","2p"]},{"river":["9s"]}]}}"""
        compose.runOnIdle {
            assistant.attach(compose.activity)
            assistant.enqueue("""{"name":"sync"}""".toByteArray())
        }
        waitFor { text("●  等待重新同步") != null }
        compose.runOnIdle { assistant.enqueue(restore.toByteArray()) }
        waitFor { text("●  麻将助手  ·  东三局") != null && text("1 向听") != null }
        compose.runOnIdle {
            assertNull(text("●  等待重新同步"))
            val draw = """{"name":"draw","step":121,"seat":0,"tile":"7p","left":9}""".toByteArray()
            repeat(150) { assistant.enqueue(draw) }
        }
        waitFor { text("打 一万") != null }
        compose.runOnIdle {
            assertNull(text("建议立直"))
            assistant.enqueue("""{"name":"discard","step":122,"seat":0,"tile":"1m"}""".toByteArray())
        }
        waitFor { text("打 一万") == null && text("●  麻将助手  ·  东三局") != null }
        compose.runOnIdle { assistant.stop() }
    }

    @Test fun repeatedDisconnectsResumeTheSamePanelWithoutAnotherDeal() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val assistant = TableAssistant()
        fun send(row: String) = assistant.enqueue(row.toByteArray())
        compose.runOnIdle {
            assistant.attach(compose.activity)
            send("""{"name":"start","self":1,"players":4,"dealer":0,"step":10,"left":69,
                "tiles":["1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","3m","4m"]}""")
            send("""{"name":"discard","seat":0,"tile":"9p"}""")
            send("""{"name":"recovering"}""")
        }
        waitFor { text("●  等待重新同步") != null }
        compose.runOnIdle {
            send("""{"name":"restore","step":13,"actions":[{"name":"draw","seat":1,"step":12,"tile":"7z","left":68}]}""")
        }
        waitFor { text("打 红中") != null }
        repeat(2) {
            compose.runOnIdle { send("""{"name":"recovering"}""") }
            waitFor { text("●  等待重新同步") != null }
            compose.runOnIdle { send("""{"name":"resume","since":13,"step":13}""") }
            waitFor { text("打 红中") != null }
        }
        compose.runOnIdle {
            send("""{"name":"recovering"}""")
            send("""{"name":"restore","actions":[{"name":"discard","seat":1,"tile":"7z"},
                {"name":"draw","seat":2,"left":67}]}""")
        }
        waitFor { text("打 红中") == null && text("●  麻将助手  ·  东一局") != null }
        compose.runOnIdle {
            assertNull(text("●  等待重新同步"))
            assistant.stop()
        }
    }

    @Test fun sanmaNorthAndLateReplacementAfterReconnect() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        ready()
        val assistant = TableAssistant()
        fun send(event: String) = assistant.enqueue(event.toByteArray())
        compose.runOnIdle {
            assistant.attach(compose.activity)
            send("""{"name":"start","players":3,"self":0,"dealer":0,"left":54,
                "tiles":["1p","2p","3p","4p","5p","6p","3s","4s","6s","7s","8s","5z","5z","4z"],
                "canNorth":true}""")
        }
        waitFor { text("建议拔北") != null }
        compose.runOnIdle {
            assertNotNull(text("建议拔北")!!.compoundDrawables[0])
            assertNull(text("打 北风"))
            send("""{"name":"recovering"}""")
            send("""{"name":"recovering","since":21,"step":23}""")
            send("""{"name":"draw","step":22,"seat":0,"tile":"7z","left":53}""")
        }
        waitFor { text("●  等待重新同步") != null }
        compose.runOnIdle {
            send("""{"name":"restore","since":21,"step":23,"actions":[{"name":"north","step":21,"seat":0}]}""")
        }
        waitFor { text("打 红中") != null }
        compose.runOnIdle {
            assertNull(text("建议拔北"))
            assertNull(text("●  等待重新同步"))
            send("""{"name":"end"}""")
        }
        waitFor { text("●  本局结束") != null }
        compose.runOnIdle { assistant.stop() }
    }

    @Test fun livePreferencesEnablePreserveAndStopAnAlreadyRunningPanel() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        val cold = app.snapshot!!.copy(config = Config(settings = Settings(modSwitch = false)))
        val on = cold.copy(config = cold.config.copy(settings = cold.config.settings.copy(panelSwitch = true)))
        val prefs = app.getSharedPreferences("remote-test", 0)
        val events = GameEvents(app, cold)
        val applied = mutableListOf<Snapshot>()
        val listener = LivePreferences(prefs, { cold }) {
            assertEquals(Looper.getMainLooper(), Looper.myLooper())
            applied.add(it)
            events.update(it)
        }
        fun send(value: Snapshot) = assertTrue(prefs.syncSnapshot(json.encodeToString(value), false))
        compose.runOnIdle {
            events.onActivityResumed(compose.activity)
            listener.start()
            assertNull(text("●  等待开局"))
            send(on)
        }
        waitFor { text("●  等待开局") != null }
        compose.runOnIdle {
            val start = """{"name":"start","self":0,"players":4,"dealer":0,
                "tiles":["1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","3m","4m","7z"]}"""
            events.accept(5, start.toByteArray())
        }
        waitFor { text("打 红中") != null }
        val edited = on.copy(config = on.config.copy(profile = on.config.profile.copy(nickname = "新装扮")))
        val heading = compose.runOnIdle {
            val heading = checkNotNull(text("打 红中"))
            prefs.edit().putString("unrelated", "ignored").commit()
            send(on)
            prefs.edit().putString(SNAPSHOT, "{").commit()
            send(edited)
            heading
        }
        waitFor { applied.last() == edited }
        compose.runOnIdle {
            assertSame(heading, text("打 红中"))
            assertEquals(listOf(cold, on, edited), applied)
            send(cold)
        }
        waitFor { text("打 红中") == null }
        compose.runOnIdle { send(on) }
        waitFor { text("●  等待开局") != null }
        compose.runOnIdle {
            assertNull(text("打 红中"))
            assertEquals(1, root.descendants.filterIsInstance<TextView>().count { it.text == "●  等待开局" })
            prefs.edit().remove(SNAPSHOT).commit()
        }
        waitFor { applied.last() == cold && text("●  等待开局") == null }
        compose.runOnIdle {
            listener.stop()
            events.retire()
            send(on)
        }
        listener.awaitStop()
        events.awaitStop()
        compose.runOnIdle {
            assertNull(text("●  等待开局"))
        }
    }

    @Test fun moduleReplacementReattachesOnceAndReusesTheLiveHand() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        val snapshot = app.snapshot!!.copy(config = Config(settings = Settings(modSwitch = false, panelSwitch = true)))
        var live = GameEvents(app, snapshot)
        compose.runOnIdle {
            live.onActivityResumed(compose.activity)
            live.accept(5, """{"name":"start","self":0,"players":4,"dealer":0,
                "tiles":["1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","3m","4m","7z"]}""".toByteArray())
        }
        repeat(3) {
            waitFor { text("打 红中") != null }
            val state = hashMapOf<String, Any>()
            val old = live
            compose.runOnIdle {
                assertEquals(1, root.descendants.count { it.contentDescription == "关闭面板" })
                old.save(state)
                old.retire()
                assertNull(text("打 红中"))
                old.onActivityResumed(compose.activity)
                old.accept(5, """{"name":"reset"}""".toByteArray())
                assertNull(text("●  等待开局"))
            }
            old.awaitStop()
            compose.runOnIdle {
                live = GameEvents(app, snapshot)
                live.restore(state)
            }
        }
        waitFor { text("打 红中") != null }
        compose.runOnIdle { live.retire() }
        live.awaitStop()
    }

    @Test fun panelOnlyReceivesPrivateEventsAndFollowsTheForegroundWindow() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val app = ready()
        val config = Config(settings = Settings(modSwitch = false, panelSwitch = true, showRecords = false))
        val events = GameEvents(app, app.snapshot!!.copy(config = config))
        val start = """{"name":"start","self":1,"players":4,"dealer":0,"wind":0,
            "tiles":["1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","3m","4m"]}""".toByteArray()
        compose.runOnIdle {
            events.onActivityResumed(compose.activity)
            events.onActivityResumed(compose.activity)
            assertNotNull(text("●  等待开局"))
            events.accept(1, start)
            assertNull(text("听牌"))
            events.accept(5, start)
            events.accept(5, """{"name":"draw","seat":1,"tile":"7z"}""".toByteArray())
        }
        waitFor { text("打 红中") != null }
        compose.runOnIdle {
            assertNotNull(text("打 红中")!!.compoundDrawables[0])
            assertEquals(2, artworkCount(text("二万×3  五万×4")!!.text))
            assertNotNull(text("建议立直"))
            events.onActivityPaused(compose.activity)
            assertNull(text("打 红中"))
            events.onActivityResumed(compose.activity)
            assertNotNull(text("打 红中"))
            events.accept(5, """{"name":"end"}""".toByteArray())
        }
        waitFor { text("●  本局结束") != null }
        compose.runOnIdle {
            text("●  本局结束")!!.performClick()
            control("关闭面板").performClick()
            events.onActivityResumed(compose.activity)
            assertNull(text("本局结束"))
            app.unregisterActivityLifecycleCallbacks(events)
        }
    }

    // Dispatch through the decor, so a second drag must hit the panel at
    // its new location. A SurfaceView's transparent region is recomputed
    // during layout. Merely changing View.x/y would leave the last region.
    @Test
    @GraphicsMode(GraphicsMode.Mode.NATIVE)
    @RoboConfig(sdk = [35], qualifiers = "zh-rCN-w800dp-h390dp-land-xhdpi")
    fun dragUpdatesLayoutAndSurfaceRegionAcrossTheGameWindow() {
        ready()
        val panel = FloatingPanel()
        val surface = SurfaceView(compose.activity)
        val seen = Rect()
        lateinit var box: View
        val listener = ViewTreeObserver.OnGlobalLayoutListener {
            val transparent = Region(0, 0, root.width, root.height)
            box.gatherTransparentRegion(transparent)
            val covered = Region(0, 0, root.width, root.height)
            covered.op(transparent, Region.Op.DIFFERENCE)
            seen.set(covered.bounds)
        }
        compose.runOnIdle {
            root.addView(surface, ViewGroup.LayoutParams(-1, -1))
            panel.show(Advice("打 八索", metric = "2 向听"))
            panel.attach(compose.activity)
            box = root.getChildAt(root.childCount - 1)
            root.viewTreeObserver.addOnGlobalLayoutListener(listener)
        }
        fun checkVisible() {
            compose.waitForIdle()
            compose.runOnIdle {
                val visible = Rect()
                assertTrue(box.getGlobalVisibleRect(visible))
                assertTrue("surface mask $seen misses panel $visible", seen.contains(visible))
                assertEquals(box.width, visible.width())
                assertEquals(box.height, visible.height())
                assertEquals(box.x, box.left.toFloat(), 0f)
                assertEquals(box.y, box.top.toFloat(), 0f)
            }
        }
        fun drag(toX: Float, toY: Float) {
            compose.runOnIdle {
                val handle = text("●  麻将助手") ?: text("●  打 八索")!!
                val origin = Rect()
                assertTrue(handle.getGlobalVisibleRect(origin))
                val x = origin.exactCenterX()
                val y = origin.exactCenterY()
                fun send(action: Int, px: Float, py: Float) {
                    val e = MotionEvent.obtain(10, 20, action, px, py, 0)
                    try {
                        assertTrue(root.dispatchTouchEvent(e))
                    } finally {
                        e.recycle()
                    }
                }
                send(MotionEvent.ACTION_DOWN, x, y)
                send(MotionEvent.ACTION_MOVE, toX, toY)
                send(MotionEvent.ACTION_UP, toX, toY)
            }
            checkVisible()
        }
        // Seed the mask at the initial position. Only a new layout may
        // refresh it after each subsequent drag.
        compose.runOnIdle {
            listener.onGlobalLayout()
            assertFalse(seen.isEmpty)
        }
        val w = root.width.toFloat()
        val h = root.height.toFloat()
        drag(w, h)
        assertTrue("panel at ${box.left},${box.top} on $w x $h", box.right > w * 0.8f && box.bottom > h * 0.8f)
        compose.runOnIdle {
            panel.show(Advice("打 八索", waits = "一万 二万 三万", note = "更新建议"), preserveScroll = true)
        }
        checkVisible()
        assertTrue("panel at ${box.left},${box.top} on $w x $h", box.right > w * 0.8f && box.bottom > h * 0.8f)
        compose.runOnIdle { control("收起面板").performClick() }
        checkVisible()
        drag(w, 0f)
        assertTrue(box.right > w * 0.8f && box.top < h * 0.2f)
        drag(0f, h)
        assertTrue(box.left < w * 0.2f && box.bottom > h * 0.8f)
        drag(0f, 0f)
        assertTrue(box.left < w * 0.2f && box.top < h * 0.2f)
        compose.runOnIdle { text("●  打 八索")!!.performClick() }
        checkVisible()
        drag(w / 2, h / 2)
        assertTrue(box.left < w / 2 && box.right > w / 2)
        compose.runOnIdle {
            root.viewTreeObserver.removeOnGlobalLayoutListener(listener)
            panel.detach()
            root.removeView(surface)
        }
    }

    @Test fun dragClampCollapseAndClose() {
        ready()
        val panel = FloatingPanel()
        val before = root.childCount
        compose.runOnIdle {
            panel.show(Advice("打 红中", context = "南一局", metric = "听牌"))
            panel.attach(compose.activity)
        }
        compose.waitForIdle()
        compose.runOnIdle {
            assertEquals(before + 1, root.childCount)
            val box = root.getChildAt(before)
            assertTrue(box.width in 1 until root.width && box.height in 1 until root.height)
            val handle = text("●  麻将助手  ·  南一局")!!
            fun touch(action: Int, pos: Float) {
                val e = MotionEvent.obtain(10, 20, action, pos, pos, 0)
                handle.dispatchTouchEvent(e)
                e.recycle()
            }
            val initial = box.x
            touch(MotionEvent.ACTION_DOWN, 20f)
            touch(MotionEvent.ACTION_MOVE, 5000f)
            touch(MotionEvent.ACTION_UP, 5000f)
            assertTrue(box.x > initial)
            assertTrue(box.x + box.width <= root.width && box.y + box.height <= root.height)
            assertTrue(control("收起面板").performClick())
            assertEquals(View.GONE, control("关闭面板").visibility)
            assertNotNull(text("●  打 红中")!!.compoundDrawables[0])
        }
        compose.waitForIdle()
        compose.runOnIdle {
            val box = root.getChildAt(before)
            assertTrue(box.x + box.width <= root.width && box.y + box.height <= root.height)
            text("●  打 红中")!!.performClick()
            assertEquals(View.VISIBLE, control("关闭面板").visibility)
            control("关闭面板").performClick()
            panel.attach(compose.activity)
            assertEquals(before, root.childCount)
        }
    }
}

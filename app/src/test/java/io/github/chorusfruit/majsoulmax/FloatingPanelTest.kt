package io.github.chorusfruit.majsoulmax

import android.os.Looper
import android.text.Spanned
import android.text.style.ReplacementSpan
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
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
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w390dp-h840dp-xhdpi")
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

package io.github.chorusfruit.majsoulmax

import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w390dp-h840dp-xhdpi")
class MortalTest {
    private fun recommend(input: MortalInput) = Mortal.recommend(input) {
        RuntimeEnvironment.getApplication().assets.open(Mortal.ASSET).use(Mortal::read)
    }

    @Test fun offlineDecisionsUseRealWeights() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        for ((hand, expected) in mapOf(
            "5699m149p1s344566z" to "打 一筒",
            "12334m456p678s557z" to "立直 · 打 红中",
            "12345678m246p568s" to "打 八索",
            "234067m789p246s44z" to "立直 · 打 六索",
        )) {
            val input = checkNotNull(MahjongEngine.practice(hand, true).mortal)
            assertEquals(expected, recommend(input))
            assertNull(recommend(input.copy(replay = "{}")))
            assertNull(recommend(input.copy(labels = List(46) { "" })))
            assertNull(MahjongEngine.practice(hand).mortal)
        }
        assertNull(MahjongEngine.practice("12345678m246p56s", true).mortal)
    }

    @Test fun realDrawAfterReconnectAndOfferedChi() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true)
        val start = """{"name":"start","self":1,"players":4,"step":1,"dealer":0,
            "scores":[26000,25000,25000,24000],"doras":["6p"],
            "tiles":["2m","3m","4m","4m","5m","6p","7p","8p","6s","7s","8s","5z","5z"]}"""
        val discard = """{"name":"discard","seat":0,"tile":"1m","step":2,"calls":["2m|3m"]}"""
        assertNull(event(start).mortal)
        val chi = checkNotNull(event(discard).mortal)
        assertEquals("用二万三万吃", chi.labels[38])
        assertTrue(recommend(chi) in listOf("用二万三万吃", "跳过"))
        assertNull(event("""{"name":"recovering"}""").mortal)
        val draw = """{"name":"draw","seat":1,"tile":"7z","step":3,"noRiichi":true}"""
        val next = checkNotNull(event("""{"name":"restore","actions":[$discard,$draw],"step":3}""").mortal)
        assertTrue(checkNotNull(recommend(next)).startsWith("打 "))
        assertEquals(next, event("""{"name":"refresh"}""").mortal)
        assertNull(event("""{"name":"reset"}""").mortal)
    }
}

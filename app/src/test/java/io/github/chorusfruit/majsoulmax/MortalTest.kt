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
        RuntimeEnvironment.getApplication().assets.open(input.model.asset).use { Mortal.read(it, input.model) }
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

    @Test fun sanmaPracticeSwitchesPolicyAndRejectsWrongShape() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val hand = "123456p34678s55z4z"
        val input = checkNotNull(MahjongEngine.practice(hand, true, sanma = true).mortal)
        assertEquals(PolicyModel.SANMA, input.model)
        assertEquals(44, input.labels.size)
        assertEquals("拔北", recommend(input))
        assertNull(recommend(input.copy(players = 4)))
        assertTrue(MahjongEngine.practice("12345678m246p568s", true, sanma = true).invalid)
        assertNull(MahjongEngine.practice("123456p34678s55z", true, sanma = true).mortal)
        val four = checkNotNull(MahjongEngine.practice("5699m149p1s344566z", true).mortal)
        assertEquals("打 一筒", recommend(four))
        assertEquals("拔北", recommend(input))
    }

    @Test fun sanmaReplaysBothNorthDrawsAndPonAfterReconnect() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true).mortal
        val start = """{"name":"start","self":0,"players":3,"step":1,"dealer":0,
            "scores":[35000,35000,35000],"doras":["9m"],"canNorth":true,
            "tiles":["1p","2p","3p","4p","0p","6p","3s","4s","6s","7s","8s","5z","5z","4z"]}"""
        assertEquals("拔北", recommend(checkNotNull(event(start))))
        assertNull(event("""{"name":"north","seat":0,"step":2}"""))
        val draw = checkNotNull(event("""{"name":"draw","seat":0,"tile":"2z","step":3,"noRiichi":true}"""))
        assertTrue(checkNotNull(recommend(draw)).startsWith("打 "))
        assertNull(event("""{"name":"recovering"}"""))
        val next = checkNotNull(event("""{"name":"restore","actions":[
            {"name":"discard","seat":0,"tile":"2z","step":4,"tsumogiri":true},
            {"name":"draw","seat":1,"step":5},
            {"name":"north","seat":1,"step":6},
            {"name":"draw","seat":1,"step":7},
            {"name":"discard","seat":1,"tile":"5z","step":8,"calls":["5z|5z"]}],"step":8}"""))
        assertEquals("", next.labels[38])
        assertEquals("碰 白板", next.labels[39])
        assertTrue(recommend(next) in listOf("碰 白板", "跳过"))
        assertNull(event("""{"name":"reset"}"""))
    }

    @Test fun sanmaRiichiAndNorthRespectGameOffers() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true).mortal
        val start = """{"name":"start","self":0,"players":3,"step":1,"dealer":0,
            "scores":[35000,35000,35000],"doras":["9m"],"riichiTiles":["7z"],
            "tiles":["1p","2p","3p","4p","5p","6p","3s","4s","6s","7s","8s","5z","5z","7z"]}"""
        val input = checkNotNull(event(start))
        // Isolate the second inference pass with a single legal riichi discard.
        val labels = input.labels.mapIndexed { i, label -> if (i == 37 || i == 33) label else "" }
        assertEquals("立直 · 打 红中", recommend(input.copy(labels = labels)))
        event("""{"name":"discard","seat":0,"tile":"7z","step":2,"riichi":true}""")
        event("""{"name":"draw","seat":1,"step":3}""")
        event("""{"name":"discard","seat":1,"tile":"1m","step":4}""")
        event("""{"name":"draw","seat":2,"step":5}""")
        event("""{"name":"discard","seat":2,"tile":"9s","step":6}""")
        val north = checkNotNull(event("""{"name":"draw","seat":0,"tile":"4z","step":7,"canNorth":true}"""))
        assertEquals("拔北", north.labels[38])
        assertEquals("", north.labels[37])
        assertEquals("拔北", recommend(north))
        assertNull(event("""{"name":"reset"}"""))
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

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

    @Test fun replacementReopensEvenTheSamePolicyType() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        val input = checkNotNull(MahjongEngine.practice("123456p34678s55z4z", true, sanma = true).mortal)
        var reads = 0
        repeat(3) {
            Mortal.release()
            Mortal.release()
            assertEquals("拔北", Mortal.recommend(input) {
                reads++
                RuntimeEnvironment.getApplication().assets.open(input.model.asset).use { Mortal.read(it, input.model) }
            })
            assertEquals("拔北", Mortal.recommend(input) { error("session should be reused") })
        }
        assertEquals(3, reads)
        Mortal.release()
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

    @Test fun fourPlayerWinsAreScoredAlongsideLegalAlternatives() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true)
        val setup = """"players":4,"dealer":0,"scores":[25000,25000,25000,25000],"doras":["9p"]"""
        val tiles = """"1m","2m","3m","4p","5p","6p","6s","7s","8s","5z","5z","5z","4m""""
        val start = """{"name":"start","self":0,"players":4,"dealer":3,"wind":1,"step":1,
            "scores":[25000,25000,25000,25000],"doras":["9p"],"tiles":[$tiles]}"""
        val discard = """{"name":"discard","seat":3,"tile":"4m","step":2,"tsumogiri":true,"ron":true}"""
        assertNull(event(start).mortal)
        val ron = checkNotNull(event(discard).mortal)
        assertEquals(PolicyModel.S42, ron.model)
        assertEquals("荣和", recommend(ron))
        assertNull(recommend(ron.copy(labels = ron.labels.toMutableList().apply { set(43, "自摸") })))
        assertNull(event("""{"name":"recovering"}""").mortal)
        val restored = event("""{"name":"restore","actions":[$start,$discard],"step":2}""")
        assertEquals("荣和", recommend(checkNotNull(restored.mortal)))

        // Same hand and offer in South 4. The small win leaves us last.
        event(start.replace("25000,25000,25000,25000", "5000,25000,30000,40000"))
        assertEquals("跳过荣和", recommend(checkNotNull(event(discard).mortal)))

        val dealer = """{"name":"start","self":0,$setup,"step":1,"tiles":[$tiles,"4m"],"tsumo":true,"noRiichi":true}"""
        val tsumo = checkNotNull(event(dealer).mortal)
        assertEquals("自摸", recommend(tsumo))
        assertEquals("放弃自摸 · 打 四万", tsumo.describe(3))
        assertEquals("", tsumo.labels.last())
        assertNull(MahjongEngine.read(dealer.toByteArray(), neural = false).mortal)

        // Invalid ron packet on a non-winning tile must not become a pass.
        event(start)
        val bad = event(discard.replace("4m", "9s"))
        assertEquals("可荣和", bad.heading)
        assertNull(recommend(checkNotNull(bad.mortal)))
        event("""{"name":"reset"}""")
    }

    @Test fun sanmaWinsRequireOptInAndReuseTheJointPolicy() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String, wins: Boolean) = MahjongEngine.read(s.toByteArray(), neural = true, sanmaWins = wins)
        val tiles = """"1p","2p","3p","4p","5p","6p","6s","7s","8s","5z","5z","5z","4s""""
        val start = """{"name":"start","self":1,"players":3,"dealer":0,"step":1,
            "scores":[35000,35000,35000],"doras":["9m"],"tiles":[$tiles]}"""
        val discard = """{"name":"discard","seat":0,"tile":"4s","step":2,"ron":true}"""
        val refresh = """{"name":"refresh"}"""
        event(start, false)
        val gameOnly = event(discard, false)
        assertEquals("可荣和", gameOnly.heading)
        assertNull(gameOnly.mortal)
        val ron = checkNotNull(event(refresh, true).mortal)
        assertEquals(PolicyModel.SANMA, ron.model)
        assertTrue(ron.sanmaWinOffer)
        assertEquals("三麻和牌（实验）", ron.title)
        Mortal.release()
        assertEquals("荣和", recommend(ron))
        assertNull(recommend(ron.copy(labels = ron.labels.toMutableList().apply { set(41, "自摸") })))
        assertNull(event(refresh, false).mortal)
        val draw = """{"name":"draw","seat":1,"tile":"4s","step":3,"tsumo":true,"noRiichi":true}"""
        val tsumo = checkNotNull(event(draw, true).mortal)
        assertTrue(tsumo.sanmaWinOffer)
        assertEquals(ron.model, tsumo.model)
        assertEquals("自摸", Mortal.recommend(tsumo) { error("joint session must be reused") })
        assertNull(event(refresh, false).mortal)
        val normal = checkNotNull(MahjongEngine.practice("123456p34678s55z4z", true, sanma = true).mortal)
        assertFalse(normal.sanmaWinOffer)
        assertEquals(ron.model, normal.model)
        assertEquals("Mortal 三麻", normal.title)
        assertEquals("拔北", Mortal.recommend(normal) { error("joint session must be reused") })
        event("""{"name":"reset"}""", false)
    }

    @Test fun sanmaKokushiTsumoSurvivesNorthAndRiichiOffers() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        // Public prefix of South 3 in the paired run. The old policy cut
        // nine of souzu instead of taking a 24,000-point self-draw.
        val data = checkNotNull(javaClass.getResourceAsStream("/sanma/kokushi.json"))
            .bufferedReader().use { it.readText() }
        val labels = MutableList(44) { "" }
        for (i in listOf(0, 8, 9, 17, 18, 26) + (27..33)) labels[i] = "切牌"
        labels[26] = "打 九索"
        labels[37] = "立直"
        labels[38] = "拔北"
        labels[41] = "自摸"
        val offer = MortalInput(data, labels.toList(), List(37) { labels[it].isNotEmpty() }, players = 3)
        assertEquals("自摸", recommend(offer))
        labels[41] = ""
        assertEquals("打 九索", recommend(offer.copy(labels = labels)))
        Mortal.release()
    }

    @Test fun sanmaKokushiRonRequiresTheActualGameOffer() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun read(s: String) = MahjongEngine.read(s.toByteArray(), neural = true, sanmaWins = true)
        read("""{"name":"reset"}""")
        read("""{"name":"start","self":1,"players":3,"dealer":0,"step":1,
            "scores":[35000,35000,35000],"doras":["8p"],
            "tiles":["1m","9m","1p","9p","1s","9s","1z","2z","3z","4z","5z","6z","7z"]}""")
        val ron = checkNotNull(read("""{"name":"discard","seat":0,"tile":"5z","step":2,"ron":true}""").mortal)
        assertEquals("荣和", recommend(ron))
        assertNull(recommend(ron.copy(labels = ron.labels.toMutableList().apply { set(41, "自摸") })))
        read("""{"name":"reset"}""")
    }

    @Test fun sanmaPracticeUsesTheUpgradedPolicy() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        // Same hand and East indicator. The test.18 policy discards West.
        val input = checkNotNull(MahjongEngine.practice("19m1234678p2345s3z", true, sanma = true).mortal)
        assertEquals("打 九万", recommend(input))
        Mortal.release()
        assertEquals("打 九万", recommend(input))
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

    @Test fun sanmaValueHonorPonDependsOnTheHandAndTheGameOffer() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true).mortal
        fun offer(start: String): MortalInput {
            event("""{"name":"reset"}""")
            event(start)
            val discard = """{"name":"discard","seat":2,"tile":"3z","step":2,"calls":["3z|3z"]}"""
            return checkNotNull(event(discard)).also {
                assertEquals("碰 西风", it.labels[39])
                assertEquals("跳过", it.labels[43])
            }
        }
        // West is our seat wind in both cases. Opening guarantees a yaku.
        val advance = offer("""{"name":"start","self":1,"players":3,"step":1,"dealer":2,
            "wind":1,"honba":1,"kyotaku":1,"scores":[53050,34350,16600],"doras":["1p"],
            "tiles":["3z","1s","3z","4z","5p","8s","7z","3p","8p","4z","7p","6s","5z"]}""")
        assertEquals("碰 西风", recommend(advance))
        assertEquals("碰 西风", recommend(checkNotNull(event("""{"name":"refresh"}"""))))
        val restricted = advance.labels.toMutableList().apply { set(39, "") }
        assertEquals("跳过", recommend(advance.copy(labels = restricted)))
        val closed = offer("""{"name":"start","self":1,"players":3,"step":1,"dealer":2,
            "scores":[38000,41000,26000],"doras":["8s"],
            "tiles":["1z","4z","3z","9p","1p","9p","2s","5s","1p","2z","0s","8p","3z"]}""")
        assertEquals("跳过", recommend(closed))
        event("""{"name":"reset"}""")
    }

    @Test fun sanmaRiichiKeepsLockedNorthPairUntilTheWhiteDragonRon() {
        assumeTrue(System.getProperty("os.name") == "Linux")
        // Wall 4005676. West declares on seven pairs, waiting on White.
        // Drawing 4s cannot turn either held North into an extraction.
        fun event(s: String) = MahjongEngine.read(s.toByteArray(), neural = true, sanmaWins = true)
        event("""{"name":"reset"}""")
        event("""{"name":"start","self":2,"players":3,"step":1,"dealer":0,"honba":1,
            "scores":[37000,34000,34000],"doras":["4p"],
            "tiles":["1s","1s","7z","2s","7z","9m","8p","5z","2s","4z","4z","9p","9m"]}""")
        event("""{"name":"discard","seat":0,"tile":"2z","step":2}""")
        event("""{"name":"draw","seat":1,"step":3}""")
        event("""{"name":"discard","seat":1,"tile":"3z","step":4}""")
        event("""{"name":"draw","seat":2,"tile":"8p","step":5}""")
        event("""{"name":"discard","seat":2,"tile":"9p","step":6,"riichi":true}""")
        event("""{"name":"draw","seat":0,"step":7}""")
        event("""{"name":"discard","seat":0,"tile":"3z","step":8}""")
        event("""{"name":"draw","seat":1,"step":9}""")
        event("""{"name":"discard","seat":1,"tile":"9p","step":10}""")
        val drawn = event("""{"name":"draw","seat":2,"tile":"4s","step":11,"canNorth":true}""")
        assertEquals("摸切 四索", drawn.heading)
        assertNull(drawn.mortal)
        event("""{"name":"discard","seat":2,"tile":"4s","step":12,"tsumogiri":true}""")
        event("""{"name":"draw","seat":0,"step":13}""")
        val win = event("""{"name":"discard","seat":0,"tile":"5z","step":14,"ron":true}""")
        assertEquals("可荣和", win.heading)
        assertEquals("荣和", recommend(checkNotNull(win.mortal)))
        event("""{"name":"reset"}""")
        Mortal.release()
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

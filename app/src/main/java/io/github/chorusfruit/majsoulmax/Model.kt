package io.github.chorusfruit.majsoulmax

import java.net.URI
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject

val json = Json {
    ignoreUnknownKeys = true
    encodeDefaults = true
}

const val MAX_CONFIG_BYTES = 128 * 1024
const val MAX_CATALOG_BYTES = 192 * 1024
const val PREFERENCES = "majsoulmax"
const val SNAPSHOT = "snapshot"

val clients = linkedMapOf(
    "com.soulgamechst.majsoul" to "雀魂麻將 · 官网",
    "com.YoStarJP.MajSoul" to "雀魂 · 日服",
    "com.YoStarEN.MahjongSoul" to "Mahjong Soul · 国际服",
)

val methods = linkedMapOf(
    ".lq.Lobby.login" to "登录时的玩家 ID",
    ".lq.Lobby.oauth2Login" to "第三方登录时的玩家 ID",
    ".lq.Lobby.fetchFriendList" to "好友数量",
    ".lq.FastTest.authGame" to "座位顺序与规则",
    ".lq.NotifyPlayerLoadGameReady" to "准备状态",
    ".lq.ActionPrototype" to "对局动作",
    ".lq.Lobby.fetchGameRecordList" to "牌谱列表摘要",
    ".lq.FastTest.syncGame" to "重连动作",
)
val actions = linkedMapOf(
    "ActionNewRound" to "开局", "ActionDealTile" to "摸牌",
    "ActionAnGangAddGang" to "暗杠与加杠", "ActionChiPengGang" to "吃碰杠",
    "ActionNoTile" to "荒牌", "ActionHule" to "和牌", "ActionBaBei" to "拔北",
    "ActionLiuJu" to "流局", "ActionUnveilTile" to "翻牌",
    "ActionHuleXueZhanMid" to "血战和牌", "ActionGangResult" to "杠结算",
    "ActionRevealTile" to "亮牌", "ActionChangeTile" to "换牌",
    "ActionSelectGap" to "定缺", "ActionLiqi" to "立直",
    "ActionDiscardTile" to "打牌", "ActionHuleXueZhanEnd" to "血战结束",
    "ActionNewCard" to "新卡", "ActionGangResultEnd" to "杠结算结束",
)

@Serializable
data class Settings(
    val modSwitch: Boolean = true,
    val helperSwitch: Boolean = false,
    val panelSwitch: Boolean = false,
    val neuralMode: Boolean = false,
    val sanmaWins: Boolean = false,
    val autoUpdate: Boolean = false,
    val apiUrl: String = "http://127.0.0.1:12121/majsoul",
    val sendMethod: List<String> = methods.keys.toList(),
    val sendAction: List<String> = actions.keys.toList(),
    val showStatus: Boolean = true,
    val showRecords: Boolean = true,
    val rememberChoices: Boolean = true,
) {
    val active: Boolean get() = modSwitch || panelSwitch || helperSwitch

    fun endpoint(): URI {
        val u = URI(apiUrl)
        require(u.scheme in listOf("http", "https") && u.host in listOf("localhost", "127.0.0.1", "[::1]") &&
            u.port in 1..65535 && u.userInfo == null && u.query == null && u.fragment == null &&
            u.rawPath in listOf("", "/", "/majsoul")) { "助手地址须为本机 HTTP(S)，含端口号和 / 或 /majsoul" }
        return u
    }
}

@Serializable
data class Slot(
    val slot: Int,
    @SerialName("item_id") val item: Int = 0,
    val type: Int = 0,
    @SerialName("item_id_list") val pool: List<Int> = emptyList(),
) {
    fun normalized(): Slot {
        require(slot in 0..255 && type in 0..1 && item >= 0 && pool.all { it > 0 }) { "装扮槽数据无效" }
        return if (type == 0) copy(pool = emptyList()) else copy(item = 0, pool = pool.distinct())
    }
}

@Serializable
data class Profile(
    val mainChar: Int = 200001,
    val charSkin: Map<Int, Int> = emptyMap(),
    val nickname: String = "",
    val starCharacter: List<Int> = emptyList(),
    val hiddenCharacters: List<Int> = emptyList(),
    val hintSwitch: Boolean = true,
    val title: Int = 0,
    val loadingBg: List<Int> = emptyList(),
    val emojiSwitch: Boolean = false,
    val viewsPresets: List<List<Slot>> = List(10) { emptyList() },
    val presetIndex: Int = 0,
    val showServer: Boolean = true,
    val antiNicknameCensorship: Boolean = true,
    val randomCharSwitch: Boolean = false,
    val randomCharPool: List<List<Int>> = emptyList(),
    val verified: Int = 0,
) {
    fun skin(id: Int) = charSkin[id] ?: defaultSkin(id)

    fun normalized(): Profile {
        defaultSkin(mainChar)
        require(nickname.length <= 64 && nickname.none(Char::isISOControl)) { "昵称过长或含控制字符" }
        require(title >= 0 && verified >= 0 && loadingBg.all { it > 0 }) { "称号、标识或背景无效" }
        require(viewsPresets.size <= 10) { "最多支持 10 套装扮" }
        val presets = List(10) { i ->
            val list = viewsPresets.getOrNull(i).orEmpty()
            require(list.distinctBy { it.slot }.size == list.size) { "同一套装扮存在重复槽位" }
            list.map(Slot::normalized)
        }
        require(charSkin.all { (id, skin) -> validSkin(id, skin) } &&
            randomCharPool.all { it.size == 2 && validSkin(it[0], it[1]) }) { "所选皮肤与角色不匹配" }
        (starCharacter + hiddenCharacters).forEach(::defaultSkin)
        return copy(
            viewsPresets = presets, presetIndex = presetIndex.takeIf { it in presets.indices } ?: 0,
            starCharacter = starCharacter.distinct(), hiddenCharacters = hiddenCharacters.distinct(),
            randomCharPool = randomCharPool.distinct(), loadingBg = loadingBg.distinct(),
        )
    }
}

fun defaultSkin(id: Int): Int {
    val digits = id.toString()
    require(digits.length in listOf(6, 8) && digits.startsWith("2000")) { "角色无效" }
    return ("40" + digits.drop(4) + "01").toInt()
}

fun validSkin(id: Int, skin: Int) = defaultSkin(id) / 100 == skin / 100

@Serializable
data class Config(val settings: Settings = Settings(), val profile: Profile = Profile()) {
    fun checked(): Config {
        settings.endpoint()
        require(settings.sendMethod.all(methods::containsKey) && settings.sendAction.all(actions::containsKey)) {
            "配置包含不支持的助手事件"
        }
        val result = copy(
            settings = settings.copy(sendMethod = settings.sendMethod.distinct(), sendAction = settings.sendAction.distinct()),
            profile = profile.normalized(),
        )
        require(json.encodeToString(result).toByteArray().size <= MAX_CONFIG_BYTES) { "配置过大" }
        return result
    }

    // A file cannot silently enable forwarding or scheduled downloads.
    fun importData(raw: String): Config {
        require(raw.toByteArray().size <= MAX_CONFIG_BYTES) { "配置过大" }
        val root = json.parseToJsonElement(raw).jsonObject
        val updated = when {
            "profile" in root || "settings" in root -> {
                val importedProfile = root["profile"]?.jsonObject
                val importedSettings = root["settings"]?.jsonObject
                require(importedProfile == null || importedProfile.keys.any { it in profileKeys }) { "装扮配置无效" }
                require(importedSettings == null || importedSettings.keys.any { it in settingsKeys }) { "模块配置无效" }
                val parsed = json.decodeFromString<Config>(raw)
                Config(if (importedSettings == null) settings else parsed.settings,
                    if (importedProfile == null) profile else parsed.profile)
            }
            root.keys.any { it in profileKeys } -> copy(profile = json.decodeFromString(raw))
            root.keys.any { it in settingsKeys } -> copy(settings = json.decodeFromString(raw))
            else -> error("未识别的配置文件")
        }
        return updated.copy(settings = updated.settings.copy(
            helperSwitch = settings.helperSwitch && updated.settings.helperSwitch,
            autoUpdate = settings.autoUpdate && updated.settings.autoUpdate,
        )).checked()
    }

    companion object {
        private val profileKeys by lazy { json.parseToJsonElement(json.encodeToString(Profile())).jsonObject.keys }
        private val settingsKeys by lazy { json.parseToJsonElement(json.encodeToString(Settings())).jsonObject.keys }
    }
}

@Serializable
data class Snapshot(val config: Config, val catalog: Catalog, val revision: String)

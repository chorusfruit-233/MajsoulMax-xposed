package io.github.chorusfruit.majsoulmax

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

@Serializable
data class Catalog(
    val version: String,
    val character: List<Int>,
    val skin: List<Int>,
    val title: List<Int>,
    val item: List<Int>,
    @SerialName("loading_image") val loadingImage: List<Int>,
    val emoji: Map<Int, List<Int>>,
    val endings: List<Int>,
) {
    companion object {
        // Only the seven integer sections emitted by MajsoulData are valid here.
        fun parse(version: String, source: String): Catalog {
            require(source.toByteArray().size <= MAX_CATALOG_BYTES) { "资源索引过大" }
            val sections = mutableMapOf<String, MutableList<Int>>()
            val emoji = mutableMapOf<Int, MutableList<Int>>()
            var section = ""
            var target: MutableList<Int>? = null
            val expected = setOf("character", "skin", "title", "item", "loading_image", "emoji", "endings")
            source.lineSequence().forEachIndexed { index, raw ->
                val line = raw.trim()
                fun bad(): Nothing = error("资源索引第 ${index + 1} 行格式错误")
                when {
                    line.isEmpty() || line.startsWith('#') -> Unit
                    line.startsWith("- ") -> {
                        val id = line.drop(2).toIntOrNull() ?: bad()
                        if (id < 0 || id == 0 && section != "emoji") bad()
                        target?.add(id) ?: bad()
                    }
                    line.endsWith(':') && !raw.startsWith(' ') -> {
                        section = line.dropLast(1)
                        if (section !in expected || section in sections) bad()
                        sections[section] = mutableListOf()
                        target = if (section == "emoji") null else sections[section]
                    }
                    section == "emoji" && line.endsWith(':') && raw.startsWith("  ") -> {
                        val id = line.dropLast(1).toIntOrNull() ?: bad()
                        if (id in emoji) bad()
                        target = mutableListOf<Int>().also { emoji[id] = it }
                    }
                    else -> bad()
                }
            }
            require(sections.keys == expected && emoji.isNotEmpty() && emoji.values.none { it.isEmpty() }) {
                "资源索引不完整"
            }
            fun values(name: String) = sections.getValue(name).also {
                require(it.isNotEmpty() && it.distinct().size == it.size) { "资源列表 $name 为空或存在重复" }
            }
            val characters = values("character")
            val skins = values("skin").toSet()
            require(characters.all { defaultSkin(it) in skins } && characters.containsAll(emoji.keys)) {
                "角色、皮肤或表情索引不匹配"
            }
            return Catalog(version, characters, skins.toList(), values("title"), values("item"),
                values("loading_image"), emoji, values("endings"))
        }
    }
}

fun InputStream.readLimited(limit: Int): ByteArray = use { input ->
    val output = ByteArrayOutputStream()
    val buffer = ByteArray(8192)
    while (true) {
        val n = input.read(buffer)
        if (n == -1) break
        require(output.size() + n <= limit) { "文件超过大小上限" }
        output.write(buffer, 0, n)
    }
    output.toByteArray()
}

object Updates {
    private const val REPO = "Avenshy/MajsoulData"
    private const val RELEASE = "https://api.github.com/repos/$REPO/releases/latest"

    private fun download(source: String, limit: Int): ByteArray {
        val connection = URL(source).openConnection() as HttpURLConnection
        try {
            connection.connectTimeout = 10_000
            connection.readTimeout = 15_000
            connection.setRequestProperty("User-Agent", "MajsoulMax-Android")
            check(connection.responseCode == 200) { "下载失败 (HTTP ${connection.responseCode})" }
            check(connection.url.protocol == "https") { "下载地址不安全" }
            return connection.inputStream.readLimited(limit)
        } finally {
            connection.disconnect()
        }
    }

    fun latest(current: String, fetch: (String, Int) -> ByteArray = ::download): Catalog? {
        val release = json.parseToJsonElement(fetch(RELEASE, MAX_CATALOG_BYTES).decodeToString()).jsonObject
        val tag = release.getValue("tag_name").jsonPrimitive.content
        if (tag == current) return null
        require(tag.matches(Regex("[a-zA-Z0-9._-]{1,64}"))) { "版本标记无效" }
        val asset = release.getValue("assets").jsonArray.map { it.jsonObject }
            .single { it.getValue("name").jsonPrimitive.content == "max_data.yaml" }
        val bytes = fetch("https://github.com/$REPO/releases/download/$tag/max_data.yaml", MAX_CATALOG_BYTES)
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        require(asset["digest"]?.jsonPrimitive?.content == "sha256:$sha") { "资源索引校验失败" }
        return Catalog.parse(tag, bytes.decodeToString(throwOnInvalidSequence = true))
    }
}

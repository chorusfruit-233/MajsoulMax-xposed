package io.github.chorusfruit.majsoulmax

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// Settings-only data. Keep names out of the backup and the snapshot sent to the game.
@Serializable
internal data class WardrobeNames(
    val character: Map<Int, String>,
    val characterAliases: Map<Int, String>,
    val skin: Map<Int, String>,
    val title: Map<Int, String>,
    @SerialName("loading_image") val loadingImage: Map<Int, String>,
    val backgrounds: List<Int>,
    val item: Map<Int, String>,
    val itemSlots: Map<Int, Int>,
) {
    fun itemsFor(slot: Int, catalog: Catalog): List<Int> =
        catalog.item.filter { itemSlots[it] == slot }

    fun backgroundsFor(catalog: Catalog): List<Int> {
        val allowed = catalog.loadingImage.toSet()
        return backgrounds.filter { it in allowed } + catalog.loadingImage
    }

    // Use the same ownership rule as Profile so search results always pass validation.
    fun skinOptions(catalog: Catalog): Map<Int, SkinOption> {
        val owners = catalog.character.filter { it in character }.associateBy { defaultSkin(it) / 100 }
        return buildMap {
            for (id in catalog.skin) {
                val owner = owners[id / 100] ?: continue
                val label = skin[id] ?: continue
                val name = "${character.getValue(owner)} · $label"
                put(id, SkinOption(owner, NamedChoice(id, name, characterAliases[owner].orEmpty())))
            }
        }
    }

    fun missingNames(catalog: Catalog): Boolean =
        catalog.character.any { it !in character } || catalog.skin.any { it !in skin } ||
            catalog.title.any { it !in title } || catalog.loadingImage.any { it !in loadingImage } ||
            catalog.item.any { it !in item || itemSlots[it] !in slotNames }
}

internal val slotNames = linkedMapOf(
    0 to "立直棒", 1 to "和牌特效", 2 to "立直特效", 3 to "手部装扮",
    4 to "立直音乐", 5 to "头像框", 6 to "桌布", 7 to "牌背",
    8 to "大厅背景", 9 to "大厅音乐", 10 to "鸣牌指示", 13 to "牌面",
)
internal val badgeNames = mapOf(0 to "无标识", 1 to "主播", 2 to "Pro")
internal const val UNNAMED = "名称待更新"

internal fun Map<Int, String>.label(id: Int): String =
    get(id) ?: if (id == 0) "不使用" else UNNAMED

internal fun selectionSummary(selected: List<Int>, names: Map<Int, String>): String {
    val labels = selected.map(names::label).distinct()
    return when (labels.size) {
        0 -> "未选择"
        1 -> labels.first()
        2 -> labels.joinToString("、")
        else -> "${labels.first()} 等 ${labels.size} 项"
    }
}

internal data class SkinOption(val character: Int, val choice: NamedChoice)

internal data class NamedChoice(val id: Int, val name: String, val aliases: String) {
    fun matches(terms: List<String>): Boolean = terms.all {
        name.contains(it, ignoreCase = true) || aliases.contains(it, ignoreCase = true)
    }
}

internal fun List<NamedChoice>.search(query: String, extras: List<NamedChoice> = emptyList()): List<NamedChoice> {
    if (query.isBlank()) return this
    val terms = query.split(' ', '　').filter { it.isNotBlank() }
    return (this + extras).filter { it.matches(terms) }
}

// Several unlock items can refer to the same illustration. Prefer existing choices so
// opening or confirming a picker never rewrites an imported selection to a different ID.
internal fun namedChoices(
    ids: List<Int>,
    selected: List<Int>,
    names: Map<Int, String>,
    aliases: Map<Int, String> = emptyMap(),
): List<NamedChoice> = (selected + ids.filter { it in names || it == 0 })
    .distinctBy(names::label)
    .map { NamedChoice(it, names.label(it), aliases[it].orEmpty()) }

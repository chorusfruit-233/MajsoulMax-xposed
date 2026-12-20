package io.github.chorusfruit.majsoulmax

import java.io.File
import kotlinx.serialization.encodeToString
import org.junit.Assert.*
import org.junit.Test

class WardrobeNamesTest {
    private fun asset(name: String) = File("src/main/assets/$name").readText()
    private val shipped by lazy { bundled(::asset) }
    private val names by lazy { json.decodeFromString<WardrobeNames>(asset("wardrobe_names.json")) }

    @Test fun bundledNamesCoverEverySelectableResource() {
        val catalog = shipped.catalog
        assertFalse(names.missingNames(catalog))
        assertTrue(asset("wardrobe_names.json").toByteArray().size <= MAX_CATALOG_BYTES)
        for ((ids, labels) in listOf(
            catalog.character to names.character, catalog.skin to names.skin, catalog.title to names.title,
            catalog.loadingImage to names.loadingImage, catalog.item to names.item,
        )) {
            assertEquals(ids.toSet(), labels.keys)
            labels.forEach { (id, label) ->
                assertTrue(label.isNotBlank() && label != UNNAMED && !label.contains(id.toString()))
                assertFalse(label.all(Char::isDigit))
            }
        }
        assertEquals(catalog.character.size, names.character.values.distinct().size)
        for (character in catalog.character) {
            assertEquals("初始装扮", names.skin[defaultSkin(character)])
            val skins = catalog.skin.filter { validSkin(character, it) }
            assertEquals(skins.size, skins.map(names.skin::label).distinct().size)
        }
        val options = names.skinOptions(catalog)
        assertEquals(catalog.skin.toSet() - setOf(400000, 400001), options.keys)
        for ((skin, option) in options) {
            assertTrue(validSkin(option.character, skin))
            assertEquals(skin, option.choice.id)
        }
        assertEquals("四象战冠军 · 春季", names.title[600090])
        assertEquals("四象战冠军 · 夏季", names.title[600091])
        assertEquals("一姬", names.character[200001])
        assertEquals("海滩派对", names.skin[400103])
        assertEquals("诗乃", names.character[20000125])
        assertEquals("绀碧之界", names.skin[40012503])
        assertEquals(catalog.item.toSet(), names.itemSlots.keys)
        assertEquals(slotNames.keys, names.itemSlots.values.toSet())
        shipped.config.profile.viewsPresets.flatten().forEach { slot ->
            val valid = names.itemsFor(slot.slot, catalog)
            assertTrue(valid.containsAll(slot.pool))
            if (slot.item != 0) assertTrue(slot.item in valid)
        }
        assertFalse(json.encodeToString(shipped).contains("一姬"))
    }

    @Test fun commonNamesAndForeignAliasesCanBeSearchedWithoutIds() {
        val choices = namedChoices(shipped.catalog.character, emptyList(), names.character, names.characterAliases)
        fun match(query: String) = choices.search(query).map { it.name }
        assertEquals(listOf("一姬"), match(" 一姬 "))
        assertEquals(listOf("一姬"), match("ICHihime"))
        assertEquals(listOf("诗乃"), match("詩乃"))
        assertTrue(match("200001").isEmpty())
        assertEquals("一姬、诗乃", selectionSummary(listOf(200001, 20000125), names.character))
        assertEquals("无标识", selectionSummary(listOf(0), badgeNames))
        assertEquals("不使用", selectionSummary(listOf(0), names.item))
    }

    @Test fun unnamedSelectionsSurviveImportButNeverExposeResourceNumbers() {
        val config = shipped.config.importData("""{"mainChar":20000999,"charSkin":{"20000999":40099902}}""")
        val profile = config.profile
        val current = profile.mainChar
        assertEquals(20000999, current)
        assertEquals(40099902, profile.skin(current))
        assertEquals(UNNAMED, names.character.label(current))
        assertEquals(UNNAMED, names.skin.label(profile.skin(current)))
        assertEquals(UNNAMED, selectionSummary(listOf(current), names.character))
        val updated = shipped.catalog.copy(character = shipped.catalog.character + current)
        assertTrue(names.missingNames(updated))
        assertFalse(namedChoices(updated.character, emptyList(), names.character).any { it.id == current })
        assertEquals(UNNAMED, namedChoices(updated.character, listOf(current), names.character).first().name)
        assertEquals(config, shipped.config.importData(json.encodeToString(config)))
    }

    @Test fun duplicateImageLabelsPreserveExistingSelections() {
        val available = namedChoices(names.backgroundsFor(shipped.catalog), emptyList(), names.loadingImage)
        assertEquals(names.backgrounds.toSet(), available.map { it.id }.toSet())
        assertEquals(221201, available.single { it.name == "圣诞惊喜-2022" }.id)
        val versions = listOf(221201, 307225, 307425)
        val option = namedChoices(versions, listOf(307425), names.loadingImage).single()
        assertEquals(307425, option.id)
        assertEquals("圣诞惊喜-2022", option.name)
    }
}

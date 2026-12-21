package io.github.chorusfruit.majsoulmax

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties

@Composable
private fun Picker(
    label: String,
    ids: List<Int>,
    selected: List<Int>,
    names: Map<Int, String>,
    multiple: Boolean = false,
    note: String = "",
    aliases: Map<Int, String> = emptyMap(),
    searchOnly: List<NamedChoice> = emptyList(),
    changed: (List<Int>) -> Unit,
) {
    var open by rememberSaveable { mutableStateOf(false) }
    Row(
        Modifier.fillMaxWidth().clickable(role = Role.Button) { open = true }
            .heightIn(min = 56.dp).padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Column(Modifier.weight(1f)) {
            Text(label, fontWeight = FontWeight.Medium)
            if (note.isNotEmpty()) Caption(note, Modifier.padding(top = 3.dp))
        }
        val summary = if (!multiple && selected.isEmpty()) "选择类别" else selectionSummary(selected, names)
        Text(summary, Modifier.weight(1.5f), textAlign = TextAlign.End,
            maxLines = 2, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.primary)
        Text("›", color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    if (!open) return

    var filter by rememberSaveable { mutableStateOf("") }
    var pending by rememberSaveable { mutableStateOf(selected) }
    val choices = remember(ids, selected, names, aliases) { namedChoices(ids, selected, names, aliases) }
    val visible = remember(choices, searchOnly, filter) {
        choices.search(filter, searchOnly)
    }
    val checkedNames = pending.mapTo(mutableSetOf(), names::label)
    AlertDialog(
        properties = DialogProperties(usePlatformDefaultWidth = false),
        modifier = Modifier.widthIn(max = 520.dp).padding(horizontal = 20.dp),
        containerColor = MaterialTheme.colorScheme.surface,
        onDismissRequest = { open = false },
        title = {
            Text(when {
                multiple -> "$label · 已选 ${checkedNames.size} 项"
                selected.isEmpty() -> "选择装扮类别"
                else -> "选择$label"
            })
        },
        text = {
            Column {
                if (choices.size > 3 || aliases.isNotEmpty()) {
                    OutlinedTextField(
                        value = filter, onValueChange = { filter = it },
                        modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp),
                        singleLine = true,
                        label = { Text(if (searchOnly.isEmpty()) "搜索名称" else "搜索角色或皮肤") },
                        leadingIcon = { Icon(Icons.Outlined.Search, null) },
                        trailingIcon = {
                            if (filter.isNotEmpty()) IconButton(onClick = { filter = "" }) {
                                Icon(Icons.Outlined.Close, "清除搜索")
                            }
                        },
                    )
                }
                if (visible.isEmpty()) Caption(
                    if (filter.isBlank()) "暂无可选内容" else "没有匹配的名称，试试更短的关键词",
                    Modifier.padding(vertical = 16.dp),
                )
                key(filter) {
                    LazyColumn(Modifier.fillMaxWidth().heightIn(max = 288.dp)) {
                        items(visible, key = { it.id }) { choice ->
                            val checked = choice.name in checkedNames
                            val action = if (multiple) {
                                Modifier.toggleable(checked, role = Role.Checkbox) { add ->
                                    pending = if (add) pending + choice.id
                                        else pending.filterNot { names.label(it) == choice.name }
                                }
                            } else {
                                Modifier.selectable(checked, role = Role.RadioButton) {
                                    changed(listOf(choice.id))
                                    open = false
                                }
                            }
                            Row(Modifier.fillMaxWidth().then(action).heightIn(min = 48.dp),
                                verticalAlignment = Alignment.CenterVertically) {
                                if (multiple) Checkbox(checked, null) else RadioButton(checked, null)
                                Text(choice.name, Modifier.padding(start = 14.dp, top = 8.dp, bottom = 8.dp),
                                    color = if (checked) MaterialTheme.colorScheme.primary else LocalContentColor.current)
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            if (multiple) TextButton(onClick = { changed(pending); open = false }) { Text("确定") }
        },
        dismissButton = {
            Row {
                if (multiple) TextButton(onClick = { pending = emptyList() }) { Text("清空") }
                TextButton(onClick = { open = false }) { Text("取消") }
            }
        },
    )
}

@Composable
internal fun Wardrobe(app: MaxApp, catalog: Catalog) {
    val p = app.draft.profile
    val names = app.wardrobeNames
    val main = p.mainChar
    val skin = p.skin(main)
    val skinOptions = remember(catalog, names) { names.skinOptions(catalog) }
    val allSkins = remember(skinOptions) { skinOptions.values.map { it.choice } }
    val backgrounds = remember(catalog, names) { names.backgroundsFor(catalog) }
    val skins = remember(main, catalog) { catalog.skin.filter { validSkin(main, it) } }
    fun set(next: Profile) { app.edit(app.draft.copy(profile = next)) }
    if (remember(catalog, names) { names.missingNames(catalog) }) {
        Caption("部分新装扮尚无名称，已暂时隐藏。更新应用后即可查看，已保存的选择不受影响。")
    }
    Section("我的角色") {
        Picker("主角色", catalog.character, listOf(main), names.character,
            aliases = names.characterAliases, searchOnly = allSkins) {
            val choice = it.single()
            val owner = skinOptions[choice]?.character
            if (owner == null) set(p.copy(mainChar = choice))
            else set(p.copy(mainChar = owner, charSkin = p.charSkin + (owner to choice)))
        }
        Picker("当前皮肤", skins, listOf(skin), names.skin,
            aliases = skins.associateWith { names.character.label(main) }) {
            set(p.copy(charSkin = p.charSkin + (main to it.single())))
        }
        DividerLine()
        Picker("星标角色", catalog.character, p.starCharacter, names.character, multiple = true,
            note = "按选择顺序排列", aliases = names.characterAliases) {
            set(p.copy(starCharacter = it))
        }
        Picker("隐藏角色", catalog.character, p.hiddenCharacters, names.character, multiple = true,
            aliases = names.characterAliases) { set(p.copy(hiddenCharacters = it)) }
        Toggle("额外表情", p.emojiSwitch, "仅改变本地表情列表") { set(p.copy(emojiSwitch = it)) }
    }
    Section("对局随机角色") {
        Toggle("开局时随机选择", p.randomCharSwitch, "没有候选时使用主角色") { set(p.copy(randomCharSwitch = it)) }
        p.randomCharPool.forEach { pair ->
            Line(names.character.label(pair[0]), names.skin.label(pair[1])) {
                TextButton(onClick = { set(p.copy(randomCharPool = p.randomCharPool - listOf(pair))) }) { Text("移除") }
            }
        }
        val pair = listOf(main, skin)
        TextButton(enabled = pair !in p.randomCharPool,
            onClick = { set(p.copy(randomCharPool = p.randomCharPool + listOf(pair))) }) {
            Text("加入当前角色与皮肤")
        }
    }
    Section("本地资料") {
        OutlinedTextField(value = p.nickname, onValueChange = {
            if (it.length <= 64) set(p.copy(nickname = it))
        }, label = { Text("昵称 · 留空沿用原名") }, singleLine = true,
            modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp))
        Picker("称号", listOf(0) + catalog.title, listOf(p.title), names.title) { set(p.copy(title = it.single())) }
        Picker("加载背景", backgrounds, p.loadingBg, names.loadingImage, multiple = true) {
            set(p.copy(loadingBg = it))
        }
        Picker("本地标识", badgeNames.keys.toList(), listOf(p.verified), badgeNames) {
            set(p.copy(verified = it.single()))
        }
    }
    Presets(p, catalog, names, ::set)
    Caption("修改会自动保存，游戏下次读取相应资料时更新显示。修改装扮或点「重新应用」会覆盖游戏内记住的本地选择。")
}

@Composable
private fun Presets(profile: Profile, catalog: Catalog, names: WardrobeNames, update: (Profile) -> Unit) {
    val index = profile.presetIndex
    val slots = profile.viewsPresets[index]
    fun save(items: List<Slot>) {
        val next = profile.viewsPresets.toMutableList()
        next[index] = items
        update(profile.copy(viewsPresets = next))
    }
    val available = remember(catalog, names) { slotNames.keys.associateWith { names.itemsFor(it, catalog) } }
    Section("装扮预设 · 选中即使用") {
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            profile.viewsPresets.indices.forEach { i ->
                FilterChip(selected = i == index, onClick = { update(profile.copy(presetIndex = i)) },
                    label = { Text("第${"一二三四五六七八九十"[i]}套") })
            }
        }
        key(index) {
            if (slots.isEmpty()) Caption("这套预设还没有装扮。")
            slots.forEach { slot ->
                key(slot.slot) {
                    val random = slot.type == 1
                    val label = slotNames[slot.slot] ?: "其他装扮"
                    val items = available[slot.slot].orEmpty()
                    fun replace(item: Slot) = save(slots.map { if (it.slot == slot.slot) item else it })
                    DividerLine()
                    Picker(label, if (random) items else listOf(0) + items,
                        if (random) slot.pool else listOf(slot.item), names.item, multiple = random) {
                        replace(if (random) slot.copy(pool = it) else slot.copy(item = it.single()))
                    }
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        FilterChip(selected = random, onClick = {
                            replace(if (random) Slot(slot.slot, slot.pool.firstOrNull() ?: 0)
                                else Slot(slot.slot, type = 1, pool = listOf(slot.item).filter { it > 0 }))
                        }, label = { Text(if (random) "随机道具" else "固定道具") })
                        Spacer(Modifier.weight(1f))
                        TextButton(onClick = { save(slots - slot) }) { Text("移除装扮") }
                    }
                }
            }
            val unused = available.filter { (category, items) ->
                items.isNotEmpty() && slots.none { it.slot == category }
            }
            if (unused.isNotEmpty()) {
                Picker("添加装扮", unused.keys.toList(), emptyList(), slotNames) {
                    save(slots + Slot(it.single()))
                }
            }
        }
    }
}

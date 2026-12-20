package io.github.chorusfruit.majsoulmax

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp

@Composable
private fun Picker(
    label: String,
    ids: List<Int>,
    selected: List<Int>,
    multiple: Boolean = false,
    note: String = "",
    changed: (List<Int>) -> Unit,
) {
    var open by rememberSaveable { mutableStateOf(false) }
    val summary = when {
        selected.isEmpty() || selected == listOf(0) -> "未选择"
        selected.size > 1 -> "已选 ${selected.size} 项"
        else -> selected.first().toString()
    }
    Line(label, note, { open = true }) {
        Text("$summary  ›", color = MaterialTheme.colorScheme.primary)
    }
    if (open) {
        var filter by rememberSaveable { mutableStateOf("") }
        var pending by remember { mutableStateOf(selected) }
        val visible = remember(ids, filter) {
            (selected + ids).distinct().filter { it.toString().contains(filter.trim()) }
        }
        AlertDialog(
            onDismissRequest = { open = false },
            title = { Text(if (multiple) "$label · ${pending.size}" else label) },
            text = {
                Column {
                    OutlinedTextField(
                        value = filter, onValueChange = { filter = it.filter(Char::isDigit) },
                        modifier = Modifier.fillMaxWidth(), singleLine = true, label = { Text("搜索编号") },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    )
                    if (visible.isEmpty()) Caption("没有匹配的编号", Modifier.padding(vertical = 16.dp))
                    LazyColumn(Modifier.fillMaxWidth().heightIn(max = 320.dp)) {
                        items(visible, key = { it }) { id ->
                            val checked = id in pending
                            Row(Modifier.fillMaxWidth().clickable {
                                if (multiple) pending = if (checked) pending - id else pending + id
                                else {
                                    changed(listOf(id))
                                    open = false
                                }
                            }.heightIn(min = 48.dp), verticalAlignment = Alignment.CenterVertically) {
                                if (multiple) Checkbox(checked, null) else RadioButton(checked, null)
                                Text(if (id == 0) "不使用" else id.toString(), Modifier.padding(start = 14.dp))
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
}

@Composable
internal fun Wardrobe(app: MaxApp, catalog: Catalog) {
    val p = app.draft.profile
    val main = p.mainChar
    val skin = p.skin(main)
    fun set(next: Profile) { app.draft = app.draft.copy(profile = next) }
    Section("我的角色") {
        Picker("主角色", catalog.character, listOf(main)) {
            set(p.copy(mainChar = it.single()))
        }
        Picker("当前皮肤", catalog.skin.filter { validSkin(main, it) }, listOf(skin)) {
            set(p.copy(charSkin = p.charSkin + (main to it.single())))
        }
        DividerLine()
        Picker("星标角色", catalog.character, p.starCharacter, true, "按选择顺序排列") {
            set(p.copy(starCharacter = it))
        }
        Picker("隐藏角色", catalog.character, p.hiddenCharacters, true) { set(p.copy(hiddenCharacters = it)) }
        Toggle("额外表情", p.emojiSwitch, "仅改变本地表情列表") { set(p.copy(emojiSwitch = it)) }
    }
    Section("对局随机角色") {
        Toggle("开局时随机选择", p.randomCharSwitch, "没有候选时使用主角色") { set(p.copy(randomCharSwitch = it)) }
        p.randomCharPool.forEach { pair ->
            Line("角色 ${pair[0]}", "皮肤 ${pair[1]}") {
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
        Picker("称号", listOf(0) + catalog.title, listOf(p.title)) { set(p.copy(title = it.single())) }
        Picker("加载背景", catalog.loadingImage, p.loadingBg, true) { set(p.copy(loadingBg = it)) }
        Picker("本地标识", listOf(0, 1, 2), listOf(p.verified)) { set(p.copy(verified = it.single())) }
    }
    Presets(p, catalog, ::set)
    Caption("保存后重启游戏。重新应用这里的配置会覆盖游戏内记住的本地选择。")
}

@Composable
private fun Presets(profile: Profile, catalog: Catalog, update: (Profile) -> Unit) {
    val index = profile.presetIndex
    val slots = profile.viewsPresets[index]
    fun save(items: List<Slot>) {
        val next = profile.viewsPresets.toMutableList()
        next[index] = items
        update(profile.copy(viewsPresets = next))
    }
    var adding by rememberSaveable { mutableStateOf(false) }
    Section("装扮预设 · 选中即使用") {
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            profile.viewsPresets.indices.forEach { i ->
                FilterChip(selected = i == index, onClick = { update(profile.copy(presetIndex = i)) },
                    label = { Text("第 ${i + 1} 套") })
            }
        }
        key(index) {
            if (slots.isEmpty()) Caption("这套预设还没有装扮。")
            slots.forEach { slot ->
                key(slot.slot) {
                    val random = slot.type == 1
                    val label = if (slot.slot == 5) "头像框" else "槽位 ${slot.slot}"
                    fun replace(item: Slot) = save(slots.map { if (it.slot == slot.slot) item else it })
                    DividerLine()
                    Picker(label, catalog.item, if (random) slot.pool else listOf(slot.item), random) {
                        replace(if (random) slot.copy(pool = it) else slot.copy(item = it.single()))
                    }
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        FilterChip(selected = random, onClick = {
                            replace(if (random) Slot(slot.slot, slot.pool.firstOrNull() ?: 0)
                                else Slot(slot.slot, type = 1, pool = listOf(slot.item).filter { it > 0 }))
                        }, label = { Text(if (random) "随机道具" else "固定道具") })
                        Spacer(Modifier.weight(1f))
                        TextButton(onClick = { save(slots - slot) }) { Text("删除槽位") }
                    }
                }
            }
        }
        TextButton(onClick = { adding = true }) { Text("新增槽位") }
        if (adding) {
            var id by rememberSaveable { mutableStateOf("") }
            val number = id.toIntOrNull()
            val valid = number != null && number in 0..255 && slots.none { it.slot == number }
            AlertDialog(
                onDismissRequest = { adding = false },
                title = { Text("新增槽位") },
                text = {
                    OutlinedTextField(id, { id = it.filter(Char::isDigit).take(3) }, singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        label = { Text("未使用的编号 · 0 至 255") }, isError = id.isNotEmpty() && !valid)
                },
                confirmButton = {
                    TextButton(enabled = valid, onClick = {
                        save(slots + Slot(checkNotNull(number)))
                        adding = false
                    }) { Text("新增") }
                },
                dismissButton = { TextButton(onClick = { adding = false }) { Text("取消") } },
            )
        }
    }
}

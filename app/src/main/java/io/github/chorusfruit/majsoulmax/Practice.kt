package io.github.chorusfruit.majsoulmax

import androidx.activity.compose.LocalActivity
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val example = "1m2m3m3m4m4p5p6p6s7s8s5z5z7z".chunked(2)
private val suits = listOf("m", "p", "s")
private val keys = suits.map { suit -> (1..9).map { "$it$suit" } } +
    listOf((1..7).map { "${it}z" }, suits.map { "0$it" })

@Composable
internal fun Practice() {
    val activity = LocalActivity.current ?: return
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    var tiles by rememberSaveable { mutableStateOf(example) }
    var editing by rememberSaveable { mutableStateOf(false) }
    var typing by rememberSaveable { mutableStateOf(false) }
    var hand by rememberSaveable { mutableStateOf("") }
    var message by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var preview by remember { mutableStateOf<Advice?>(null) }
    preview?.let { result ->
        DisposableEffect(activity, result) {
            val panel = FloatingPanel(preview = true) { preview = null }
            panel.show(result)
            panel.attach(activity)
            onDispose { panel.detach() }
        }
    }
    Line("离线试算", "无需启动游戏或连接框架") {
        TextButton(onClick = {
            preview = null
            message = ""
            if (!typing) hand = tiles.joinToString("")
            typing = !typing
        }, enabled = !busy) { Text(if (typing) "切回牌面" else "输入牌谱") }
    }
    if (typing) {
        OutlinedTextField(hand, { hand = it.take(96); message = ""; preview = null }, label = { Text("手牌") },
            supportingText = { Text("万 m、筒 p、索 s、字 z，赤五用 0。副露写在 # 后。") },
            isError = message.isNotEmpty(), enabled = !busy, singleLine = true, modifier = Modifier.fillMaxWidth())
    } else {
        Row(Modifier.fillMaxWidth().clickable(enabled = !busy) {
            preview = null
            editing = true
        }.padding(vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(2.dp)) {
            tiles.forEach { Tile(it, compact = true) }
        }
    }
    if (message.isNotEmpty()) Text(message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        OutlinedButton(onClick = {
            preview = null
            message = ""
            if (typing) hand = "12334m456p678s557z" else editing = true
        }, enabled = !busy) { Text(if (typing) "填入示例" else "选牌") }
        Button(onClick = {
            focus.clearFocus()
            busy = true
            preview = null
            val input = if (typing) hand else tiles.joinToString("")
            scope.launch(Dispatchers.Main.immediate) {
                val result = withContext(Dispatchers.Default) { MahjongEngine.practice(input) }
                busy = false
                if (result.invalid) {
                    message = result.heading + "。" + result.note
                } else {
                    message = ""
                    preview = result
                }
            }
        }, enabled = (!typing || hand.isNotBlank()) && !busy, modifier = Modifier.weight(1f)) {
            Text(if (busy) "正在试算…" else "试算并预览悬浮窗")
        }
    }
    if (editing) HandDialog(tiles, { editing = false }) {
        tiles = it
        editing = false
        message = ""
    }
}

@Composable
private fun HandDialog(initial: List<String>, dismiss: () -> Unit, apply: (List<String>) -> Unit) {
    var selected by rememberSaveable { mutableStateOf(initial) }
    Dialog(onDismissRequest = dismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(Modifier.widthIn(max = 520.dp).padding(horizontal = 12.dp), shape = RoundedCornerShape(22.dp)) {
            Column(Modifier.verticalScroll(rememberScrollState()).padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(7.dp)) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("已选 ${selected.size} 张", Modifier.weight(1f), fontWeight = FontWeight.Bold)
                    TextButton(onClick = { selected = example }) { Text("示例") }
                    TextButton(onClick = { selected = emptyList() }) { Text("清空") }
                }
                repeat(2) { row ->
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        repeat(7) { column ->
                            val index = row * 7 + column
                            Tile(selected.getOrNull(index), remove = true) {
                                selected = selected.toMutableList().apply { removeAt(index) }
                            }
                        }
                    }
                }
                Caption("点上方手牌移除，点下方牌面添加。选 13 或 14 张。", Modifier.padding(vertical = 4.dp))
                keys.forEach { group ->
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                        for (tile in group) {
                            val copies = selected.count { it.replace('0', '5') == tile.replace('0', '5') }
                            Tile(tile, enabled = selected.size < 14 && copies < 4 && (tile[0] != '0' || tile !in selected)) {
                                selected = selected + tile
                            }
                        }
                        if (group.size < 9) Spacer(Modifier.weight((9 - group.size).toFloat()))
                    }
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                    TextButton(onClick = dismiss) { Text("取消") }
                    Spacer(Modifier.width(10.dp))
                    Button(onClick = { apply(selected) }, enabled = selected.size in 13..14) { Text("使用手牌") }
                }
            }
        }
    }
}

@Composable
private fun RowScope.Tile(code: String?, compact: Boolean = false, enabled: Boolean = true,
                          remove: Boolean = false, click: (() -> Unit)? = null) {
    val shape = RoundedCornerShape(if (compact) 4.dp else 7.dp)
    val modifier = Modifier.weight(1f).height(if (compact) 41.dp else 46.dp)
    if (code == null) {
        Spacer(modifier.background(MaterialTheme.colorScheme.surfaceVariant, shape))
        return
    }
    val red = code[0] == '0'
    val rank = if (red) "五" else "一二三四五六七八九"[code[0] - '1'].toString()
    val honor = code[1] == 'z'
    val suit = when (code[1]) {
        'm' -> "万"
        'p' -> "筒"
        's' -> "索"
        else -> "东南西北白发中"[code[0] - '1'].toString()
    }
    val name = if (honor) suit else (if (red) "赤" else "") + rank + suit
    val ink = when {
        red || suit == "中" -> Color(0xFFB72922)
        suit == "发" || suit == "索" -> Color(0xFF126746)
        suit == "筒" -> Color(0xFF24568B)
        else -> Color(0xFF233533)
    }
    val touch = if (click == null) Modifier else Modifier.clickable(enabled = enabled, onClick = click)
    Box(modifier.alpha(if (enabled) 1f else 0.38f)
        .background(if (red) Color(0xFFFFE6D6) else Color(0xFFFFFDF6), shape)
        .border(1.dp, if (red) Color(0xFFCD6657) else Color(0xFFBCCDC4), shape)
        .semantics { contentDescription = (if (remove) "移除" else if (click != null) "加入" else "") + name }
        .then(touch), contentAlignment = Alignment.Center) {
        Text(if (honor) suit else "$rank\n$suit", color = ink, fontWeight = FontWeight.Bold,
            lineHeight = if (compact) 15.sp else 18.sp, fontSize = if (compact) 12.sp else 15.sp,
            textAlign = TextAlign.Center, softWrap = false, maxLines = 2)
    }
}

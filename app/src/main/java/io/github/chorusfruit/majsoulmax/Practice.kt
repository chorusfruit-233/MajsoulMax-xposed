package io.github.chorusfruit.majsoulmax

import androidx.activity.compose.LocalActivity
import androidx.compose.foundation.background
import androidx.compose.foundation.Image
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
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val example = "1m2m3m3m4m4p5p6p6s7s8s5z5z7z".chunked(2)
private val neuralExample = "5m6m9m9m1p4p9p1s3z4z4z5z6z6z".chunked(2)
private val sanmaExample = "1p2p3p4p5p6p3s4s6s7s8s5z5z4z".chunked(2)
private val suits = listOf("m", "p", "s")
private val keys = suits.map { suit -> (1..9).map { "$it$suit" } } +
    listOf((1..7).map { "${it}z" }, suits.map { "0$it" })
private val sanmaKeys = keys.map { group ->
    group.filter { it.last() != 'm' || it == "1m" || it == "9m" }
}

@Composable
internal fun Practice(neuralMode: Boolean) {
    val activity = LocalActivity.current ?: return
    val focus = LocalFocusManager.current
    var sanma by rememberSaveable { mutableStateOf(false) }
    val fourTiles = rememberSaveable { mutableStateOf(example) }
    val threeTiles = rememberSaveable { mutableStateOf(sanmaExample) }
    var tiles by if (sanma) threeTiles else fourTiles
    var editing by rememberSaveable { mutableStateOf(false) }
    val fourInput = rememberSaveable { mutableStateOf("") }
    val threeInput = rememberSaveable { mutableStateOf("") }
    var hand by if (sanma) threeInput else fourInput
    val fourTyping = rememberSaveable { mutableStateOf(false) }
    val threeTyping = rememberSaveable { mutableStateOf(false) }
    var typing by if (sanma) threeTyping else fourTyping
    var message by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var preview by remember { mutableStateOf<String?>(null) }
    preview?.let { input ->
        val panel = remember(activity) { FloatingPanel(preview = true) { preview = null } }
        DisposableEffect(panel) { onDispose { panel.detach() } }
        LaunchedEffect(panel, input, neuralMode, sanma) {
            withContext(Dispatchers.Main.immediate) {
                busy = true
                val result = try {
                    withContext(Dispatchers.Default) { MahjongEngine.practice(input, neuralMode, sanma) }
                } finally {
                    busy = false
                }
                if (result.invalid) {
                    message = result.heading + "。" + result.note
                    preview = null
                    return@withContext
                }
                panel.show(result)
                panel.attach(activity)
                result.mortal?.let { request ->
                    launch(Dispatchers.Main.immediate) {
                        val decision = withContext(Dispatchers.Default) {
                            Mortal.recommend(request) {
                                activity.assets.open(request.model.asset).use { Mortal.read(it, request.model) }
                            }
                        }
                        panel.showMortal(decision)
                    }
                }
                val refined = withContext(Dispatchers.Default) {
                    MahjongEngine.refine(result, System.nanoTime() + 150_000_000L) { isActive }
                }
                if (refined != null) panel.show(refined, preserveScroll = true)
            }
        }
    }
    val model = if (sanma) PolicyModel.SANMA else PolicyModel.S42
    Line("离线试算", if (neuralMode) "${model.title} · 本机运行" else "无需启动游戏或连接框架") {
        Row {
            if (neuralMode) {
                TextButton(onClick = {
                    focus.clearFocus()
                    message = ""
                    tiles = if (sanma) sanmaExample else neuralExample
                    typing = false
                    preview = tiles.joinToString("")
                }, enabled = !busy) { Text("模型示例") }
            }
            TextButton(onClick = {
                preview = null
                message = ""
                if (!typing) hand = tiles.joinToString("")
                typing = !typing
            }, enabled = !busy) { Text(if (typing) "切回牌面" else "输入牌谱") }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        for (three in listOf(false, true)) {
            FilterChip(selected = sanma == three, enabled = !busy, onClick = {
                if (sanma != three) {
                    focus.clearFocus()
                    preview = null
                    message = ""
                    sanma = three
                }
            }, label = { Text(if (three) "三麻" else "四麻") })
        }
        if (sanma) Caption("万子只有一万和九万")
    }
    if (typing) {
        OutlinedTextField(hand, { hand = it.take(96); message = ""; preview = null }, label = { Text("手牌") },
            supportingText = { Text("万 m、筒 p、索 s、字 z，赤五用 0。副露写在 # 后。") },
            isError = message.isNotEmpty(), enabled = !busy, singleLine = true, modifier = Modifier.fillMaxWidth())
    } else {
        Row(Modifier.fillMaxWidth().background(Color(0xff174d45), RoundedCornerShape(11.dp))
            .clickable(enabled = !busy) {
            preview = null
            editing = true
        }.padding(horizontal = 5.dp, vertical = 3.dp), horizontalArrangement = Arrangement.spacedBy(1.dp)) {
            tiles.forEach { Tile(it, compact = true) }
        }
    }
    if (message.isNotEmpty()) Text(message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        OutlinedButton(onClick = {
            preview = null
            message = ""
            if (typing) {
                hand = if (sanma) "123456p34678s55z4z" else "12334m456p678s557z"
            } else editing = true
        }, enabled = !busy) { Text(if (typing) "填入示例" else "选牌") }
        Button(onClick = {
            focus.clearFocus()
            message = ""
            preview = if (typing) hand else tiles.joinToString("")
        }, enabled = (!typing || hand.isNotBlank()) && !busy, modifier = Modifier.weight(1f)) {
            Text(if (busy) "正在试算…" else "试算并预览悬浮窗")
        }
    }
    if (editing) HandDialog(tiles, sanma, { editing = false }) {
        tiles = it
        editing = false
        message = ""
    }
}

@Composable
private fun HandDialog(initial: List<String>, sanma: Boolean, dismiss: () -> Unit, apply: (List<String>) -> Unit) {
    var selected by rememberSaveable { mutableStateOf(initial) }
    Dialog(onDismissRequest = dismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(Modifier.widthIn(max = 520.dp).padding(horizontal = 12.dp), shape = RoundedCornerShape(22.dp)) {
            Column(Modifier.verticalScroll(rememberScrollState()).padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(7.dp)) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("已选 ${selected.size} 张", Modifier.weight(1f), fontWeight = FontWeight.Bold)
                    TextButton(onClick = { selected = if (sanma) sanmaExample else example }) { Text("示例") }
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
                (if (sanma) sanmaKeys else keys).forEach { group ->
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
    val name = TileArt.name(code)
    val touch = if (click == null) Modifier else Modifier.clickable(enabled = enabled, onClick = click)
    val description = (if (remove) "移除" else if (click != null) "加入" else "") + name
    Image(
        bitmap = checkNotNull(TileArt[code]).asImageBitmap(),
        contentDescription = description,
        contentScale = ContentScale.Fit,
        filterQuality = FilterQuality.Medium,
        modifier = modifier.alpha(if (enabled) 1f else 0.5f).then(touch),
    )
}

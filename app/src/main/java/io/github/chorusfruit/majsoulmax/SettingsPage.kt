package io.github.chorusfruit.majsoulmax

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString

@Composable
internal fun GamePage(app: MaxApp) {
    val p = app.draft.profile
    val s = app.draft.settings
    fun profile(new: Profile) { app.edit(app.draft.copy(profile = new)) }
    fun settings(new: Settings) { app.edit(app.draft.copy(settings = new)) }
    Section("内置麻将助手") {
        Toggle("麻将助手悬浮窗", s.panelSwitch, "比较切牌和进张，门清听牌时建议立直或暗听。") {
            settings(s.copy(panelSwitch = it))
        }
        Caption("先显示切牌建议，再按本机速度逐摸推演，算力充足时可算至流局。新牌到来时优先处理。开关自动同步。拖动标题移动面板，轻点收起或展开。",
            Modifier.padding(bottom = 10.dp))
        DividerLine()
        Toggle("神经网络分析", s.neuralMode, "四麻由 Mortal-S42 判断切牌、鸣牌和是否和牌。三麻使用本地自训模型，综合牌效、打点和放铳风险。关闭后使用传统算法。") {
            settings(s.copy(neuralMode = it))
        }
        if (s.neuralMode) {
            Caption("请在开局前开启。助手会按人数自动选择模型，牌局记录不全时保留本地牌效参考。")
            DividerLine()
            Toggle("三麻和牌判断（实验）", s.sanmaWins, "同一模型判断荣和、自摸或继续打牌，已补训国士无双等役满。仍可能建议放弃和牌，尚未证实能提高胜率。关闭时只提示可和牌。") {
                settings(s.copy(sanmaWins = it))
            }
        }
        DividerLine()
        Practice(s.neuralMode)
    }
    Caption("仅供练习。第三方辅助可能违反游戏规则，请留意账号风险。")
    Section("牌桌显示") {
        Toggle("便捷提示", p.hintSwitch, "部分场次的本地房间标签也会改变") { profile(p.copy(hintSwitch = it)) }
        DividerLine()
        Toggle("显示服务器", p.showServer, "在昵称前标注 CN、JP 或 EN") { profile(p.copy(showServer = it)) }
        DividerLine()
        Toggle("保留原昵称", p.antiNicknameCensorship, "仅在客户端显示原始昵称") {
            profile(p.copy(antiNicknameCensorship = it))
        }
        DividerLine()
        Toggle("牌谱视角", s.showRecords, "读入牌谱时显示各家链接和好友信息") { settings(s.copy(showRecords = it)) }
    }
    Section("外接助手 · HTTP") {
        Toggle("发送牌局事件", s.helperSwitch, "需另行启动本机助手。可能包含玩家 ID、座位和已显示的牌局数据。") {
            settings(s.copy(helperSwitch = it))
        }
        OutlinedTextField(s.apiUrl, { settings(s.copy(apiUrl = it.trim())) },
            label = { Text("本机地址") }, isError = runCatching { s.endpoint() }.isFailure,
            supportingText = { Text("仅支持本机地址，路径为 /majsoul 或 /") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            singleLine = true, modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp))
        Filters("消息类型", methods, s.sendMethod) { settings(s.copy(sendMethod = it)) }
        Filters("牌局动作", actions, s.sendAction) { settings(s.copy(sendAction = it)) }
    }
    Caption("外接助手只接收筛选后的数据。两种登录方式使用同一返回类型，任一启用时都会发送自己的玩家 ID。")
}

@Composable
private fun Filters(label: String, items: Map<String, String>, selected: List<String>, change: (List<String>) -> Unit) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    Line(label, onClick = { expanded = !expanded }) {
        Text("${selected.size} / ${items.size}    " + if (expanded) "收起" else "展开",
            color = MaterialTheme.colorScheme.primary)
    }
    if (expanded) {
        Row {
            TextButton(onClick = { change(items.keys.toList()) }) { Text("全选") }
            TextButton(onClick = { change(emptyList()) }) { Text("清空") }
        }
        items.forEach { (key, name) ->
            Toggle(name, key in selected, key) { change(if (it) selected + key else selected - key) }
        }
    }
}

@Composable
internal fun SettingsPage(app: MaxApp, catalog: Catalog) {
    val settings = app.draft.settings
    val scope = rememberCoroutineScope()
    var confirmReset by rememberSaveable { mutableStateOf(false) }
    val importer = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            runCatching {
                val raw = withContext(Dispatchers.IO) {
                    checkNotNull(app.contentResolver.openInputStream(uri))
                        .readLimited(MAX_CONFIG_BYTES).decodeToString(throwOnInvalidSequence = true)
                }
                app.edit(app.draft.importData(raw), imported = true)
                app.message = if (app.reviewingImport) "已载入，请检查后点「确认导入」" else "配置与当前设置相同"
            }.onFailure { app.message = "导入失败，请检查 JSON 格式、装扮选择和本机地址" }
        }
    }
    val exporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            runCatching {
                val payload = json.encodeToString(app.draft.checked()).toByteArray()
                withContext(Dispatchers.IO) {
                    checkNotNull(app.contentResolver.openOutputStream(uri, "wt")).use { it.write(payload) }
                }
                app.message = "已导出当前配置"
            }.onFailure { app.message = "导出失败，请检查配置和目标文件" }
        }
    }
    Section("模块行为") {
        Toggle("游戏内状态提示", settings.showStatus, "首次识别到兼容消息时提示") {
            app.edit(app.draft.copy(settings = settings.copy(showStatus = it)))
        }
        DividerLine()
        Toggle("记住游戏内选择", settings.rememberChoices, "按客户端保存。重新应用模块配置会覆盖这些选择。") {
            app.edit(app.draft.copy(settings = settings.copy(rememberChoices = it)))
        }
    }
    Section("资源索引") {
        Line("MajsoulData", catalog.version)
        Caption("${catalog.character.size} 个角色  ·  ${catalog.skin.size} 套皮肤  ·  ${catalog.title.size} 个称号")
        Caption("${catalog.item.size} 件装扮  ·  ${catalog.loadingImage.size} 张背景  ·  ${catalog.endings.size} 个结局",
            Modifier.padding(bottom = 8.dp))
        DividerLine()
        Toggle("自动检查更新", settings.autoUpdate, "打开设置应用时访问 GitHub，每天最多检查一次") {
            app.edit(app.draft.copy(settings = settings.copy(autoUpdate = it)))
        }
        OutlinedButton(onClick = app::updateCatalog, enabled = !app.updating, modifier = Modifier.fillMaxWidth()) {
            Text(if (app.updating) "正在检查…" else "检查资源更新")
        }
    }
    Section("配置备份") {
        Caption("支持本模块导出的 JSON 和旧版 settings.json、settings.mod.json。不会导入令牌或代理。",
            Modifier.padding(vertical = 8.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { importer.launch(arrayOf("application/json", "text/plain")) },
                modifier = Modifier.weight(1f)) { Text("导入配置") }
            OutlinedButton(onClick = { exporter.launch("majsoulmax.json") },
                modifier = Modifier.weight(1f)) { Text("导出配置") }
        }
        TextButton(onClick = { confirmReset = true }) {
            Text("恢复内置配置", color = MaterialTheme.colorScheme.error)
        }
    }
    Caption("仅适用于 Android 8.0 及以上。使用第三方模块可能违反游戏规则，请自行评估账号风险。")
    if (confirmReset) AlertDialog(
        onDismissRequest = { confirmReset = false },
        title = { Text("恢复内置配置？") },
        text = { Text("将覆盖当前设置、装扮选择和资源索引。请先导出需要保留的配置。") },
        confirmButton = { TextButton(onClick = { confirmReset = false; app.reset() }) { Text("恢复") } },
        dismissButton = { TextButton(onClick = { confirmReset = false }) { Text("取消") } },
    )
}

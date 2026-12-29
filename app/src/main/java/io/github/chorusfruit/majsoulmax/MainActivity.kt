package io.github.chorusfruit.majsoulmax

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Person
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Star
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.libxposed.service.HookedTarget

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { MaxScreen(application as MaxApp, ::finish) }
    }

    override fun onPause() {
        (application as MaxApp).flush()
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        (application as MaxApp).refresh()
    }
}

private val jade = Color(0xff115e52)
private val paper = Color(0xfff5f5f0)
private val light = lightColorScheme(
    primary = jade, onPrimary = Color.White, background = paper,
    surface = Color.White, surfaceContainer = Color.White, onSurface = Color(0xff182e2a),
    onSurfaceVariant = Color(0xff51615c), primaryContainer = Color(0xffceefe4),
    secondaryContainer = Color(0xffd3eee3), onSecondaryContainer = jade,
    outlineVariant = Color(0xffe2e8e2),
)
private val dark = darkColorScheme(
    primary = Color(0xff91dfc9), background = Color(0xff101816),
    surface = Color(0xff1a2623), surfaceContainer = Color(0xff1a2623),
    secondaryContainer = Color(0xff164e43), onSecondaryContainer = Color(0xffc6ede1),
)

@Composable
internal fun MaxScreen(app: MaxApp, exit: () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) dark else light) {
        val snackbar = remember { SnackbarHostState() }
        val banner = app.message
        LaunchedEffect(banner) {
            if (banner.isNotEmpty()) {
                snackbar.showSnackbar(banner)
                app.message = ""
            }
        }
        var tab by rememberSaveable { mutableIntStateOf(0) }
        val pages = listOf("概览" to Icons.Outlined.Home, "装扮" to Icons.Outlined.Person,
            "牌局" to Icons.Outlined.Star, "设置" to Icons.Outlined.Settings)
        val positions = pages.map { rememberScrollState() }
        val saved = app.snapshot
        val dirty = saved != null && app.draft != saved.config
        var confirmDiscard by rememberSaveable { mutableStateOf(false) }
        BackHandler(enabled = dirty) {
            if (app.reviewingImport || app.saveFailed || runCatching { app.draft.checked() }.isFailure) {
                confirmDiscard = true
            } else {
                app.flush()
                exit()
            }
        }
        if (confirmDiscard && saved != null) AlertDialog(
            onDismissRequest = { confirmDiscard = false },
            title = { Text("还有未保存的更改") },
            text = { Text("退出会丢失这次修改。可以继续编辑或放弃更改。") },
            confirmButton = {
                TextButton(onClick = { confirmDiscard = false }) { Text("继续编辑") }
            },
            dismissButton = {
                TextButton(onClick = {
                    confirmDiscard = false
                    app.discard()
                    exit()
                }) { Text("放弃并退出") }
            },
        )
        Scaffold(
            topBar = {
                Row(Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.safeDrawing.only(
                    WindowInsetsSides.Horizontal + WindowInsetsSides.Top)).padding(horizontal = 20.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Image(painterResource(R.drawable.ic_module), null, Modifier.size(36.dp))
                    Spacer(Modifier.width(10.dp))
                    Column(Modifier.weight(1f)) {
                        Text("雀魂 Max", fontSize = 22.sp, fontWeight = FontWeight.Bold)
                        if (saved != null) {
                            val status = when {
                                app.saveFailed -> "未保存，请检查配置"
                                app.reviewingImport -> "待确认导入"
                                dirty -> "正在自动保存…"
                                app.framework.synced -> "已同步至框架"
                                else -> "已存本机 · 待同步"
                            }
                            Caption(status)
                        }
                    }
                    if (dirty) Button(onClick = { app.save() }) {
                        Text(if (app.reviewingImport) "确认导入" else "立即保存")
                    }
                    else if (saved != null) TextButton(onClick = { app.save() }) { Text("重新应用") }
                }
            },
            bottomBar = {
                NavigationBar(tonalElevation = 0.dp) {
                    pages.forEachIndexed { i, (title, icon) ->
                        NavigationBarItem(tab == i, onClick = { tab = i }, icon = { Icon(icon, null) },
                            label = { Text(title) })
                    }
                }
            },
            snackbarHost = { SnackbarHost(snackbar) },
        ) { padding ->
            Box(Modifier.fillMaxSize().padding(padding), contentAlignment = Alignment.TopCenter) {
                if (saved == null) {
                    if (app.initializationError) Button(onClick = app::reset) { Text("重置配置") }
                    else CircularProgressIndicator(Modifier.padding(32.dp))
                } else key(tab) {
                    Column(
                        Modifier.widthIn(max = 680.dp).fillMaxWidth().verticalScroll(positions[tab])
                            .padding(start = 18.dp, end = 18.dp, top = 6.dp, bottom = 32.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp),
                    ) {
                        when (tab) {
                            0 -> Overview(app)
                            1 -> Wardrobe(app, saved.catalog)
                            2 -> GamePage(app)
                            3 -> SettingsPage(app, saved.catalog)
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun Section(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, Modifier.padding(start = 4.dp), fontWeight = FontWeight.SemiBold,
            color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleSmall)
        Surface(shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp, 6.dp), content = content)
        }
    }
}

@Composable
internal fun Caption(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
internal fun Line(
    label: String,
    note: String = "",
    onClick: (() -> Unit)? = null,
    end: @Composable () -> Unit = {},
) {
    val modifier = if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier
    Row(modifier.fillMaxWidth().heightIn(min = 54.dp).padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Column(Modifier.weight(1f)) {
            Text(label, fontWeight = FontWeight.Medium)
            if (note.isNotEmpty()) Caption(note, Modifier.padding(top = 3.dp))
        }
        end()
    }
}

@Composable
internal fun Toggle(label: String, value: Boolean, note: String = "", change: (Boolean) -> Unit) {
    Line(label, note, { change(!value) }) { Switch(value, onCheckedChange = change) }
}

@Composable
internal fun DividerLine() { HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant) }

@Composable
private fun Overview(app: MaxApp) {
    val framework = app.framework
    val settings = app.draft.settings
    val active = clients.keys.count { it in framework.scope }
    val (title, message) = when {
        framework.api == 0 -> "等待框架连接" to "请启用模块，勾选客户端后重新打开。"
        framework.api < 102 -> "需要 API 102" to "当前框架版本过低，请升级后重新打开。"
        !framework.synced -> "配置尚未同步" to "请检查框架是否支持远程偏好设置。"
        active == 0 -> "选择客户端" to "请在模块作用域中勾选已安装的雀魂客户端。"
        !settings.active -> "功能已关闭" to "可单独启用装扮、悬浮面板或外接助手。"
        framework.targets.any { (pkg, state) -> pkg in framework.scope && state.canReload() } ->
            "模块待更新" to "在下方「客户端作用域」点热重载。旧版无法交接时需重启一次游戏。"
        framework.targets.values.any { it == HookedTarget.State.RELOADING } ->
            "正在热重载" to "请稍后刷新状态，确认游戏已加载新版模块。"
        framework.targets.keys.any { it in clients && it in framework.scope } ->
            "已同步配置" to "已加载的客户端会自动读取更改。装扮在下次读取资料时更新。"
        else -> "已同步配置" to "已勾选 $active 个客户端。启动游戏后自动读取配置。"
    }
    Surface(shape = RoundedCornerShape(24.dp), color = jade, contentColor = Color.White) {
        Column(Modifier.fillMaxWidth().padding(22.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(if (framework.api == 0) "LIBXPOSED   /   102" else "${framework.name}   /   API ${framework.api}",
                    Modifier.weight(1f), fontSize = 12.sp, letterSpacing = 1.4.sp, color = Color(0xffbce6d5))
                Text("中", Modifier.rotate(9f).background(Color(0xfffff6e5), RoundedCornerShape(6.dp))
                    .padding(6.dp, 4.dp), color = Color(0xffc84933), fontSize = 20.sp, fontWeight = FontWeight.Bold)
            }
            Text(title, fontWeight = FontWeight.Bold, fontSize = 25.sp)
            Text(message, Modifier.padding(top = 6.dp), style = MaterialTheme.typography.bodyMedium,
                color = Color(0xffe6f8f0))
        }
    }
    Section("功能开关") {
        Toggle("本地装扮", settings.modSwitch, "仅影响本机画面，不改变账号资产。") {
            app.edit(app.draft.copy(settings = settings.copy(modSwitch = it)))
        }
        DividerLine()
        Toggle("麻将助手悬浮窗", settings.panelSwitch, "在「牌局」中开启三麻或四麻的神经网络分析，也可离线试算。") {
            app.edit(app.draft.copy(settings = settings.copy(panelSwitch = it)))
        }
        DividerLine()
        Toggle("外接助手", settings.helperSwitch, "将选定事件发送给本机另行启动的 HTTP 服务。") {
            app.edit(app.draft.copy(settings = settings.copy(helperSwitch = it)))
        }
    }
    Section("客户端作用域") {
        clients.entries.forEachIndexed { i, (pkg, label) ->
            if (i > 0) DividerLine()
            Line(label, pkg) {
                val text = when {
                    framework.targets[pkg] == HookedTarget.State.UP_TO_DATE -> "模块已更新"
                    framework.targets[pkg] == HookedTarget.State.RELOADING -> "切换中"
                    framework.targets[pkg] == HookedTarget.State.FAILED -> "切换失败"
                    framework.targets[pkg] == HookedTarget.State.STALE -> "仍在用旧版"
                    pkg in framework.scope -> "已勾选"
                    framework.api == 0 -> "未连接"
                    else -> "未勾选"
                }
                Column(horizontalAlignment = Alignment.End) {
                    Text(text, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.labelMedium)
                    if (pkg in framework.scope && framework.targets[pkg].canReload()) {
                        TextButton(onClick = { app.reload(pkg) }) { Text("热重载") }
                    }
                }
            }
        }
        TextButton(onClick = app::refresh, modifier = Modifier.align(Alignment.End)) { Text("刷新状态") }
    }
    Caption("覆盖安装后，支持 API 102 热重载的框架会自动切换新版。首次启用、从不支持交接的旧版升级或更改作用域后，请重启一次游戏。")
}

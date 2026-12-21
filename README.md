# 雀魂 Max · Android

[English](README.en-US.md) · [原 Rust 版本](https://github.com/chorusfruit-233/MajsoulMax-xposed/tree/master)

基于 **libxposed API 102** 的 Android 模块。优先适配[雀魂麻將官网](https://www.maj-soul.com/#/home)提供的安卓客户端。项目由 MajsoulMax-rs 0.7.0 迁移而来，在游戏进程内处理本地显示和已解码的牌局事件。无需 Termux、代理、VPN 或安装根证书。

> 使用第三方模块可能违反游戏规则并带来封号风险。装扮和资料仅在自己的设备上显示，不会发放物品、领取奖励、修改服务器账号或改变其他玩家看到的内容。请只在允许使用的环境中测试。

## 兼容范围

需要 Android 8.0 或更高版本、ARM64 或 ARMv7 设备，以及同时支持 API 102、远程偏好设置和原生回调的 Xposed 框架。模块使用现代入口，不支持旧版 XposedBridge。

| 客户端 | 包名 | 适配依据 |
| --- | --- | --- |
| 官网安卓包 | `com.soulgamechst.majsoul` | 已核对 `4.0.16_MC`（222）的清单、两种 ABI 和 ToLua 导出接口 |
| 日服 | `com.YoStarJP.MajSoul` | 兼容候选，需使用相同 ToLua 消息模型 |
| 国际服 | `com.YoStarEN.MahjongSoul` | 兼容候选，需使用相同 ToLua 消息模型 |

**验证边界**　离线测试使用开源 ToLua、协议描述和合成数据。尚未完成启用框架后的游戏真机联调。不同渠道包或热更新可能使用其他类名、解析器或加载路径。仅看到进程已加载，不能确认游戏数据已经接入。

## 安装和使用

1. 安装自行构建的调试 APK 或自行签名的发行 APK。不同签名不能相互覆盖，换签名前先导出配置。
2. 在框架中启用「雀魂 Max」，勾选实际安装的雀魂客户端。无需勾选系统框架、浏览器或其他应用。
3. 启动「雀魂 Max」设置应用，在「概览」确认框架版本和作用域。修改后自动保存，顶部会显示同步状态。
4. 首次启用模块、升级 APK 或更改作用域后，请完全退出并重启游戏一次。首次识别兼容消息后会出现「已接入游戏数据」提示。没有提示时先检查「设置」中的游戏内状态提示开关、模块作用域和框架日志里的 `MajsoulMax`。
5. 需要恢复原状时在框架中禁用模块并重启游戏。模块无常驻代理或后台服务器。

## 自动保存和配置热更新

停止编辑约 300 毫秒后，应用会校验配置并保存。切到后台时立即提交待保存的修改。无效的输入不会覆盖上次有效配置。导入文件后先检查内容，再点「确认导入」。框架未连接时先保存到本机，重新连接后自动同步。「已同步至框架」表示框架已接收配置。

- 已加载本版模块的游戏通过 API 102 远程偏好监听读取新配置。悬浮窗开关随即生效。其他设置变化会保留面板位置和当前牌局。中途开启面板后，收到可用的重连快照、完整动作回放或下一局发牌时开始分析。
- 装扮和昵称在游戏下次读取相应资料时更新，已缓存的画面可能需要重新进入相关页面。外接助手的地址和筛选条件对后续消息生效。
- 如果开关没有生效，先检查「概览」的框架连接和客户端作用域。部分框架不推送配置变更，重启游戏可读取最近一次同步的配置。

[libxposed 服务 API 102 文档](https://github.com/libxposed/service/blob/102.0.0/service/src/main/java/io/github/libxposed/service/XposedService.java#L301-L304)将 `hotReloadModule` 用于升级模块代码，建议通过 `getRemotePreferences` 和 `OnSharedPreferenceChangeListener` 更新配置。本模块保留运行中的原生回调，在游戏的 Lua 线程上切换配置。

## 麻将助手悬浮窗

<img src="docs/assistant-preview.png" alt="在牌局设置中预览悬浮窗" width="265"> <img src="docs/hand-editor.png" alt="点选手牌" width="265">

选牌、手牌和悬浮窗共用 37 种立体牌面。赤五用红色图案和圆点标识，白板保留空白牌面。点选牌器上方的牌可移除，下方的牌可加入。

「牌局」里的**离线试算**无需启动游戏或框架。点「选牌」，从牌面中选 13 或 14 张，再点「试算并预览悬浮窗」。也可以点「输入牌谱」使用 `12334m456p678s557z` 等简写。万、筒、索、字分别用 `m p s z`，赤五用 `0`，副露放在 `#` 后，如 `456p678s55z34m#123m`。试算按四人东场庄家计算，没有牌河或宝牌指示牌。

1. 在允许辅助的练习环境中，打开「概览」或「牌局」里的「麻将助手悬浮窗」，等待顶部显示「已同步至框架」后切回游戏。**本地装扮和外接助手可以同时关闭。**
2. 等待开局时显示小条，收到起手牌后自动展开。拖动标题移动，点标题或减号收起，轻点小条可展开。点 × 关闭本次助手，关闭再打开悬浮窗开关可恢复。切到其他应用时自动隐藏，无需系统悬浮窗权限。
3. 13 张时看向听和有效牌，14 张时看切牌建议、备选与切牌后进张。示例中打红中可听二万和五万，扣除已知牌共余 7 枚。进张数按未见牌计算，其中可能包含其他玩家的手牌。
4. 三麻轮到自己且游戏允许拔北时，助手会比较拔北和常规切牌。出现「建议拔北」后仍由你操作，补摸后再更新切牌。北风对子、国士无双等牌形可能需要保留北风。
5. 吃碰前会检查能否做出役。鸣牌后为一向听时，「有役进张」只统计能转为有役且可以荣和的听牌的进张。若吃幺九牌会破坏断幺九，其他役又难成，面板会建议跳过。对手立直后单列现物或相对低风险牌。四麻听牌时可显示估点，振听、无役和特殊牌型会有提示。所有操作均由玩家自行决定。

**立直还是暗听**　门清听牌时，切牌旁会显示「建议立直」或「建议暗听」，下一行给出理由。收起后仍能看到建议和切牌。默认示例打红中后暗听无役，建议立直。输入 `1122334455667m7z`，打红中后暗听已有满贯以上打点，建议暗听。四麻的两项估点按未见张数加权比较基础荣和点，不含一发和里宝牌。遇到片听会单列暗听能荣和的牌。建议仅供参考，不会自动操作。

**按牌山推演**　悬浮窗先显示首条建议，再按手机当前速度逐摸加深。根据余牌数、座次和补牌顺序，算力充足时可以一直算到自己最后一次摸牌。已算到最后一摸时显示「已推演至流局」，再用剩余时间增加样本。新动作到来时优先更新牌局。实战从事件入队算起，目标预算为 80 毫秒。离线试算在首轮后另给 150 毫秒。

**怎么看百分数**　输入 `12345678m246p568s`，打八索后有 18 种、59 枚进张。首轮估计两摸内至少改善一次向听数的概率约为 73.5%。离线试算按四麻东家、余 69 张算，自己还可摸 17 次。完整模拟 512 组后，约 96% 的样本走到听牌，约 43% 的样本自摸。模型假设其他玩家不会提前结束牌局，实际和牌率受对手行为影响。

计算使用 [EndlessCheng/mahjong-helper](https://github.com/EndlessCheng/mahjong-helper/tree/514bb97c5a6d157fa2ed1ac804a53cb9b559d7d0/util) 的役种、估点和风险模型。本地算法同时比较普通形、七对子和国士无双。切牌排序考虑进张、后续改良、保留宝牌、振听和多家立直风险。副露片听只列有役待牌，振听按全部待牌判定。鸣牌只模拟游戏提供且可用的吃碰组合。详见[算法、假设和测试](docs/analysis.md)。

内置助手默认关闭。启用后，适配器只在本地匹配自己的座位，计算引擎收到自己的手牌、公开牌局信息、可用操作及点数是否足够立直。内置助手不启动 HTTP 服务、不发送牌局、不保存牌局记录。

**中途重连**　网络波动后在同一桌重新认证，助手会暂时隐藏旧建议，保留最后确认的手牌。补发的动作按顺序接续，重复动作只记一次。重新进入同一局时，悬浮窗可以从游戏提供的牌局快照恢复手牌、牌河、副露和宝牌。如果游戏提供的是动作回放，面板会从发牌开始重建牌局，或在动作序号连续时接着上次的进度恢复。同步期间保持悬浮窗开关开启。若游戏没有提供足够的数据，面板会显示「等待重新同步」，暂停旧建议，直到收到有效牌局数据或下一局发牌。

## 功能

- **装扮**　在「主角色」中搜索角色名或皮肤名。输入「一姬 海滩」并选择「一姬 · 海滩派对」可同时换角色和皮肤。「当前皮肤」只列出当前角色可用的装扮。支持星标、隐藏、额外表情和随机角色池。角色列表包含满羁绊、语音相关标记和结局显示。
- **个人资料**　昵称、称号、加载背景、本地标识、头像框与十套装扮预设。在「添加装扮」中选择头像框、桌布等类别，然后按名称选择固定道具或随机候选。
- **牌局**　房间、对局、赛事和结算的本地显示，服务器前缀、原昵称和便捷提示。便捷提示可能改变本机显示的场次标签。读取牌谱时可查看并复制各家视角、匿名视角和好友编号。
- **外接助手 · HTTP**　只发送勾选的事件到本机麻将助手，支持开局、摸切、鸣牌、立直、和牌以及重连动作合并。默认关闭，地址为 `http://127.0.0.1:12121/majsoul`。只接受回环地址和明确端口，路径可用 `/majsoul` 或 `/`，不跟随重定向。启动助手时请确认协议和端口一致。[上游 HTTP 服务](https://github.com/EndlessCheng/mahjong-helper/blob/master/server.go) 的根路径用于天凤。HTTP 需客户端允许，HTTPS 需证书受系统信任。
- **备份与更新**　通过系统文件选择器导入、导出 JSON，支持旧版 `settings.mod.json` 和 `settings.json` 的相关字段。不会导入代理和令牌，也不会因为导入文件自动启用网络功能。资源索引可手动更新，或启用打开设置应用时每天检查一次。只下载并校验 [MajsoulData](https://github.com/Avenshy/MajsoulData) 的 `max_data.yaml`，不下载可执行脚本。

### 与旧版的差异

- 设置应用保存的配置通过框架同步。开启「记住游戏内选择」后，已识别的装扮选择按客户端保存在本地，修改装扮或点「重新应用」会覆盖这些选择。仅切换悬浮窗会保留已记住的装扮。建议在模块设置中选装扮。游戏内操作仍按正常流程发往服务器，未拥有的选项可能被拒绝。模块不替换登录心跳、不伪造奖励成功响应，也不拦截任何账号安全校验。
- 原版的加载公告由本机状态提示替代。协议解析交给游戏本身，模块不再提供代理端口、`/ping`、线路配置或跨平台二进制。
- 外接助手在修改显示前接收选定事件。两种登录方式共用响应类型，仅发送玩家 ID。好友和牌谱列表只发送数量，牌局事件可能包含座位 ID 和已显示的手牌。不会发送完整登录响应、凭证或原始网络帧。重连时依赖客户端继续解码各个动作，无法从未解码的数据恢复动作。

## 构建

使用 JDK 21、Go 1.26、Android SDK Platform 37.0、Build Tools 37.0.0、NDK 29.0.14206865 和 CMake 3.22.1。确保 `go` 位于 PATH 中，首次构建会按 `helper/go.mod` 和 `helper/go.sum` 下载并校验依赖。设置 `ANDROID_HOME` 或在未跟踪的 `local.properties` 中指定 `sdk.dir`，然后在仓库根目录运行以下命令。

```sh
sdkmanager "platforms;android-37.0" "build-tools;37.0.0" "ndk;29.0.14206865" "cmake;3.22.1"
./gradlew testDebugUnitTest lintDebug assembleDebug assembleRelease
python3 tools/verify_apk.py app/build/outputs/apk/*/*.apk
```

调试包位于 `app/build/outputs/apk/debug/app-debug.apk`，发行包位于 `app/build/outputs/apk/release/app-release-unsigned.apk`。发行包须用自己的密钥签名。仓库不包含签名密钥。

### 开发和验证

`helper/` 负责本机牌局状态与计算，以 JNI 动态库随 APK 打包。`app/src/main/java` 负责框架入口、设置、事件投递和浮窗。`app/src/main/cpp` 通过原生入口在 ToLua 更新线程上安装内置适配器。`app/src/main/lua` 保存本地显示规则和助手过滤器。支持的客户端应在 ToLua 中提供 protobuf-lua 的消息类。缺少接口时会跳过对应功能。

Linux 上的额外测试需要 Lua 5.1 及其开发头文件、CMake、C++17、pkg-config、Python 3、protobuf 和 PyYAML。`check_tolua.py` 从固定版本下载并校验开源 ToLua 源文件和测试用协议描述，在临时目录编译。测试无需游戏账号。

```sh
(cd helper && go test ./... && go vet ./...)
lua5.1 app/src/test/lua/test.lua
cmake -S app/src/main/cpp -B build/host
cmake --build build/host
ctest --test-dir build/host --output-on-failure
python3 tools/check_tolua.py
```

角色、皮肤、称号、背景和道具名称随应用提供，可离线使用。角色支持简繁中文及其他语言的名称搜索。资源索引比应用更新时，尚无名称的新选项会暂时隐藏，旧配置中对应的选择会保留并显示「名称待更新」。

执行 `python3 tools/update_catalog.py` 可从同一发行标签刷新内置索引、版本和 `wardrobe_names.json`，执行后应重跑测试。Linux 下的 Robolectric 用例会调用由相同源码构建的宿主 JNI 库。CI 检查 APK 内的 API 声明、作用域、DEX 入口、许可、两套 ARM 库和 ELF 对齐。

## 许可与致谢

沿用本仓库的 [GPL-3.0 许可证](LICENSE)。感谢 [MajsoulMax-rs](https://github.com/Xerxes-2/MajsoulMax-rs)、[MajsoulMax](https://github.com/Avenshy/MajsoulMax)、[libxposed](https://github.com/libxposed/api)、[ToLua](https://github.com/topameng/tolua) 和 [mahjong-helper](https://github.com/EndlessCheng/mahjong-helper)。内嵌的 [json.lua 0.1.2](https://github.com/rxi/json.lua) 保留原 MIT 许可声明。

打包的 [mahjong-helper](app/src/main/assets/licenses/mahjong-helper.txt) 遵循 MIT 许可。[Go 运行时许可](app/src/main/assets/licenses/go.txt)一并附在 APK 的 `assets/licenses/` 目录。

牌面图案来自 FluffyStuff 的 [Riichi Mahjong Tiles](https://github.com/FluffyStuff/riichi-mahjong-tiles)，按 [CC0](app/src/main/assets/licenses/tiles.txt) 使用。牌身由应用绘制，未包含雀魂官方贴图。

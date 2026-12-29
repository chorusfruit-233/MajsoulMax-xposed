# Majsoul Max for Android

[中文](README.md) · [Original Rust branch](https://github.com/chorusfruit-233/MajsoulMax-xposed/tree/master)

This Android module uses **libxposed API 102** and a native ToLua adapter to customize the local game display and analyze decoded game events in a floating panel on the device. The module requires no proxy, root certificate, Termux or VPN.

> Third-party modifications may violate the rules of a service or put an account at risk. Only test in permitted environments. Display changes do not grant items, redeem rewards, change the server account or affect what other players see.

## Requirements and support

- Android 8.0 or later, ARM64 or ARMv7. The framework must support API 102, native callbacks and remote preferences.
- The primary target is the [official Chinese-language Android download](https://www.maj-soul.com/#/home), package `com.soulgamechst.majsoul`. The manifest, both ABIs and exported ToLua interface were checked on `4.0.16_MC`, version code 222.
- The Japanese `com.YoStarJP.MajSoul` and English `com.YoStarEN.MahjongSoul` packages are in scope for clients using the same message model.

Offline tests use upstream ToLua and synthetic messages. A live game session with an API 102 framework has not been verified. A loaded process alone does not establish compatibility with a given client or hot update.

## Usage

1. Install the debug APK or a release APK signed with your own key. Export settings before switching signing keys.
2. Enable the module in the framework and select the installed game package. Open the settings app and check the version and scope on **概览**.
3. Choose the character, matching skin, favorites, hidden characters, random pairs, title, loading screens, local alias and up to ten decoration presets on **装扮**. Search for a character or skin under **主角色**. Choosing a combined result sets both at once. **当前皮肤** lists only the current character’s skins. Choose a category such as avatar frames under **添加装扮**, then select an item by name. The display catalog also covers bond and voice flags, endings and optional emoji.
4. On **牌局**, configure server labels, local nickname display, hints, replay perspectives, the in-game panel and the optional loopback helper. Enabling hints may change local room labels.
5. Restart the game once after initial activation, a scope change or an upgrade from test.15 or earlier. Valid edits save automatically after a 300 ms pause or when you leave the settings app. The first compatible message triggers **已接入游戏数据**. Check the framework logs for `MajsoulMax` if this never happens. To undo the changes, disable the module and restart the game.

**In-place APK upgrades.** Starting with the test.16 series, an API 102 framework with hot reload support can switch the running game to the updated module automatically. Older builds lack the handoff callback. Once a supported build is running, install the next APK over it. Check **概览 → 客户端作用域 → 刷新状态**. Tap **热重载** for a stale or failed target. If the framework refuses the transition or a retry fails, restart the game. The `MajsoulMax` log entries should show the same process ID and the new version after a successful handoff.

Kotlin code, the JNI runtime, Lua handlers, tiles and ONNX models come from the new APK. The panel resumes the current hand and its prior position. A bounded queue holds private game events during the swap. Overflow requests a new sync. The framework library notification shim and an already loaded Go engine stay resident until the next game launch. Changes to those two components take effect on that launch. The framework must support removing and reinstalling the native ToLua hook.

Once loaded, the game listens for changes through API 102 remote preferences. **已同步至框架** confirms receipt by the framework. Offline changes sync after reconnection. The floating panel can open or close immediately. When enabled mid-round, analysis starts with the next usable game snapshot, full replay or new deal. Wardrobe changes appear the next time the client reads the corresponding data. If the framework does not deliver preference notifications, restart the game to load the latest saved configuration.

The **设置** page supports JSON import and export, reset, and data updates. Review imported settings and tap **确认导入** to apply them. It accepts relevant fields from legacy `settings.json` and `settings.mod.json`. Proxy settings and credentials are discarded. Import does not enable network features. Updates fetch only [MajsoulData](https://github.com/Avenshy/MajsoulData) catalog data and check the release checksum.

## Floating mahjong assistant

<img src="docs/assistant-preview.png" alt="Offline floating panel preview" width="265"> <img src="docs/hand-editor.png" alt="Practice hand picker" width="265">

- The picker, hand and floating panel share 37 tile designs. Red fives use red ink with a dot. White dragons have blank faces. Tap tiles in the upper rows to remove them and in the lower rows to add them.
- Try **牌局 → 选牌 → 试算并预览悬浮窗** with 13 or 14 tiles. This works offline without the framework or game. **输入牌谱** accepts notation such as `12334m456p678s557z`, with `0` for red fives and melds after `#`. Choose 四麻 (four players) or 三麻 (three players). Practice assumes the dealer in an East round with no visible discards.
- Before starting a hand, enable **牌局 → 内置麻将助手 → 神经网络分析** (off by default). Tap **模型示例** to try [Mortal-S42](https://huggingface.co/haor/Mortal-S42) offline with a closed 14-tile hand and the displayed example dora indicator. This community-trained Mortal v4 policy runs entirely on the device. The top line shows its action, followed by separate efficiency and rule-based advice. In three-player games the app automatically uses the [Mateces port of Mortal](https://github.com/Mateces/mortal-sanma) with an on-device policy trained on corrected Tenhou sanma records and self-play. Choose **三麻 → 模型示例** to try North extraction. Without a complete history the panel uses the lightweight model and rules until the next full replay or deal.
- When the game offers a win in a four-player hand, S42 can recommend ron, tsumo, passing or another legal move. The top line shows the recommendation. 可荣和 and 可自摸 show which win the game offers. Passing on ron causes furiten. In sanma, **三麻和牌判断（实验）** under **神经网络分析** lets the same three-player policy judge win offers alongside the other available actions. It defaults to off. With it off, the assistant just reports the available win. [Training and offline results](mortal/README.md#sanma-in-test20).
- In a permitted practice game, enable **麻将助手悬浮窗** and switch back to the game after sync. Both the wardrobe and HTTP helper can stay off. Drag the title, tap to collapse or expand, or close with × and toggle the setting off and on to reopen. The panel lives inside the foreground game window and requires no overlay permission.
- The panel shows shanten, effective draws, discard candidates, calls offered by the game, furiten, estimated points in four-player play, and defensive suggestions against riichi. Counts exclude visible tiles and include unseen tiles outside the live wall. The player makes every decision.
- For closed tenpai, the panel recommends **建议立直** (declare riichi) or **建议暗听** (stay silent), explains the choice and keeps it visible next to the discard when collapsed. Try `12334m456p678s557z` for a hand with no ron yaku and `1122334455667m7z` for a high-value silent hand. Four-player comparisons use base ron points weighted by unseen copies, excluding ippatsu and ura dora. The panel never acts on a suggestion.
- The pinned [mahjong-helper engine](https://github.com/EndlessCheng/mahjong-helper/tree/514bb97c5a6d157fa2ed1ac804a53cb9b559d7d0/util) runs locally. Local suit tables combine regular hands, seven pairs and thirteen orphans. The search weighs progress, retaining dora, yaku, furiten and risk against multiple riichi players. Chi and pon simulations use actual offers. At one shanten after a call, the panel checks how many live draws lead to non-furiten tenpai with a yaku. In sanma, it may suggest North extraction when the game offers it, then updates the hand after the replacement draw. All actions remain manual.
- The panel posts an initial recommendation, then looks ahead one draw at a time. The remaining live wall and turn order determine the last possible self-draw. When time permits, the panel shows **已推演至流局** and the engine uses spare time to add samples. The live budget targets 80 ms including queue time. Practice allows 150 ms after the first result. New events interrupt older searches while actions are processed in order.
- The initial two-draw estimate measures the chance of reducing shanten at least once. Deeper forecasts show the fractions of sampled paths reaching tenpai and winning by self-draw. The simulation samples unseen tiles without replacement and holds the wait fixed after tenpai. It assumes no future calls or opponent wins. See [model and benchmarks in Chinese](docs/analysis.md).
- The embedded analyzer receives the local seat, own hand, available actions, a flag for insufficient riichi points and public game data. With neural mode active, the encoder also receives public scores, honba and riichi deposits at the start of a three- or four-player round. It keeps actions in memory for that round only. This feature starts no server and stores no game history on disk. When reconnecting to the same table, keep the panel enabled. The analyzer hides old advice and retains the last confirmed position in memory. It reads snapshots, full replays and incremental actions from the client's sync replies. It merges late and repeated events and checks the turn and wall count if the client omits sequence numbers. Missing actions can be resent later. A snapshot alone provides traditional analysis while a complete history is unavailable. Tap the collapsed title to see what information is missing. If the position cannot be verified, the panel waits for a valid continuation, snapshot, full replay or new deal. A table or account change clears the old hand.
- **Upgrading to test.20** preserves both neural settings. A new correction trained on nine families of closed yakuman fixes an observed missed Thirteen Orphans self-draw in the optional sanma win mode. The app reuses one sanma model for ordinary and optional win decisions. A compatible framework can reload the model when updating from test.18 or test.19. If the running game still uses the resident Go engine from test.17 or earlier, fully exit the game after a match and reopen it once.

## Changes from 0.7.0

- The settings app writes a profile through remote preferences. Remembered in-game selections are local to the client and are superseded by wardrobe edits or **重新应用**. Use the settings app for local customization. Original game actions remain subject to server validation and may be rejected. The module does not substitute heartbeats, fabricate reward responses or alter authentication.
- The connection toast replaces the synthetic announcement. The client handles protocol decoding. There is no standalone proxy, ping port or desktop executable.
- The optional external HTTP helper is off by default. The default endpoint is `http://127.0.0.1:12121/majsoul`. Only loopback destinations with an explicit port and a path of `/majsoul` or `/` are accepted. Match the protocol and port to the helper. Its [HTTP server](https://github.com/EndlessCheng/mahjong-helper/blob/master/server.go) routes the root path to Tenhou. Redirects are disabled. HTTPS uses the system trust store. HTTP must be permitted by the host network policy. Login events share a response type and send only the local player ID. List summaries are counts. Game events can include seat IDs and visible tiles. Restored actions depend on typed callbacks from the client. Raw network frames and authentication payloads are never forwarded.

## Build and test

Use JDK 21, Python 3, Rust 1.91.1 and Go 1.26. Put the tools on PATH and set `ANDROID_HOME` or configure `sdk.dir` in `local.properties`.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi
sdkmanager "platforms;android-37.0" "build-tools;37.0.0" "ndk;29.0.14206865" "cmake;3.22.1"
./gradlew testDebugUnitTest lintDebug assembleDebug assembleRelease
python3 tools/verify_apk.py app/build/outputs/apk/*/*.apk
```

Debug and unsigned release APKs are under `app/build/outputs/apk`. No signing key is tracked. Gradle builds the embedded Go library for both ARM ABIs. Linux tests also run the JNI bridge on the host.

For the Linux host tests, install Lua 5.1 and its development headers, CMake, a C++17 compiler, pkg-config, Python 3, protobuf and PyYAML. The integration test downloads pinned, checksum-verified sources and a test schema, then builds in a temporary directory.

```sh
(cd helper && go test ./... && go vet ./...)
lua5.1 app/src/test/lua/test.lua
cmake -S app/src/main/cpp -B build/host
cmake --build build/host
ctest --test-dir build/host --output-on-failure
python3 tools/check_tolua.py
```

The offline name index ships with the app. If a newer catalog includes entries without names, the picker hides them until a name is available. Existing selections are preserved and shown as **名称待更新**.

Run `python3 tools/update_catalog.py` to refresh the bundled catalog, version and `wardrobe_names.json` from the same release tag. Re-run the tests after any update.

## License

[GPL-3.0](LICENSE), continuing [MajsoulMax-rs](https://github.com/Xerxes-2/MajsoulMax-rs). Thanks to [MajsoulMax](https://github.com/Avenshy/MajsoulMax), [libxposed](https://github.com/libxposed/api), [ToLua](https://github.com/topameng/tolua) and [mahjong-helper](https://github.com/EndlessCheng/mahjong-helper). The embedded [json.lua 0.1.2](https://github.com/rxi/json.lua) retains its MIT notice.

The APK includes the [mahjong-helper MIT notice](app/src/main/assets/licenses/mahjong-helper.txt) and the [Go license](app/src/main/assets/licenses/go.txt).

Tile faces come from [Riichi Mahjong Tiles](https://github.com/FluffyStuff/riichi-mahjong-tiles) by FluffyStuff under [CC0](app/src/main/assets/licenses/tiles.txt). The app draws the tile bodies. No official Mahjong Soul artwork is included.

See [Mortal build and source details](mortal/README.md) for the AGPL-3.0-or-later encoders and sanma policy, Apache-2.0 S42 weights and MIT-licensed ONNX Runtime.

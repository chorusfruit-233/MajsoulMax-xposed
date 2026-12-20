# Majsoul Max for Android

[中文](README.md) · [Original Rust branch](https://github.com/chorusfruit-233/MajsoulMax-xposed/tree/master)

This Android module uses **libxposed API 102** and a native ToLua adapter to customize the local game display and pass selected, decoded game events to a helper on the same device. The module requires no proxy, root certificate, Termux or VPN.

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
4. On **牌局**, configure server labels, local nickname display, hints, replay perspectives and the optional loopback helper. Enabling hints may change local room labels.
5. Tap **保存更改** to save. Restart the game completely after synchronization. The first compatible message triggers **已接入游戏数据**. Check the framework logs for `MajsoulMax` if this never happens. To undo the changes, disable the module and restart the game.

The **设置** page supports JSON import and export, reset, and data updates. It accepts relevant fields from legacy `settings.json` and `settings.mod.json`. Proxy settings and credentials are discarded. Import does not enable network features. Updates fetch only [MajsoulData](https://github.com/Avenshy/MajsoulData) catalog data and check the release checksum.

## Changes from 0.7.0

- The settings app writes a profile through remote preferences. Remembered in-game selections are local to the client and are superseded by reapplying module settings. Use the settings app for local customization. Original game actions remain subject to server validation and may be rejected. The module does not substitute heartbeats, fabricate reward responses or alter authentication.
- The connection toast replaces the synthetic announcement. The client handles protocol decoding. There is no standalone proxy, ping port or desktop executable.
- The optional helper is off by default. The default endpoint is `http://127.0.0.1:12121/majsoul`. Only loopback destinations with an explicit port and a path of `/majsoul` or `/` are accepted. Match the protocol and port to the helper. Its [HTTP server](https://github.com/EndlessCheng/mahjong-helper/blob/master/server.go) routes the root path to Tenhou. Redirects are disabled. HTTPS uses the system trust store. HTTP must be permitted by the host network policy. Login events share a response type and send only the local player ID. List summaries are counts. Game events can include seat IDs and visible tiles. Restored actions depend on typed callbacks from the client. Raw network frames and authentication payloads are never forwarded.

## Build and test

Use JDK 21 and set `ANDROID_HOME` or configure `sdk.dir` in `local.properties`.

```sh
sdkmanager "platforms;android-37.0" "build-tools;37.0.0" "ndk;29.0.14206865" "cmake;3.22.1"
./gradlew testDebugUnitTest lintDebug assembleDebug assembleRelease
python3 tools/verify_apk.py app/build/outputs/apk/*/*.apk
```

Debug and unsigned release APKs are under `app/build/outputs/apk`. No signing key is tracked.

For the Linux host tests, install Lua 5.1 and its development headers, CMake, a C++17 compiler, pkg-config, Python 3, protobuf and PyYAML. The integration test downloads pinned, checksum-verified sources and a test schema, then builds in a temporary directory.

```sh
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

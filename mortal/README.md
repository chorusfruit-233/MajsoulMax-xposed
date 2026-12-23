# Mortal-S42 on Android

The APK includes [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42), an independently trained four-player policy. The [ONNX export by xzhe121](https://huggingface.co/xzhe121/Mortal-S42-onnx) contains 10,835,631 parameters. The upstream Mortal author has [explained the availability of the original weights](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56).

## Build from source

Install the Android prerequisites in the [project README](../README.en-US.md), Python 3, and Rust 1.91.1. Run these commands from the repository root.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi
./gradlew buildMortal
./gradlew testDebugUnitTest assembleDebug
python3 tools/verify_apk.py app/build/outputs/apk/debug/app-debug.apk
```

Gradle runs [prepare.py](prepare.py) to download the [Mortal sources](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2) and [model](https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx). Both files are checked against pinned SHA-256 digests before use. To build with those downloads cached, place them in `app/build/generated/mortal/` as `Mortal.tar.gz` and `assets/mortal/s42.onnx`. The generated Cargo source tree is in `app/build/generated/mortal/encoder/`. Cargo uses this directory's manifest and locked dependencies. Android builds use the NDK linker and Linux tests load a host build.

## Components

- [prepare.py](prepare.py) selects the necessary upstream algorithms, tables, and state modules. It removes Python bindings while preserving the v4 observation and action mask code. [lib.rs](lib.rs) exposes this encoder via JNI. It verifies the reconstructed hand before returning input for the policy.
- [helper/mortal.go](../helper/mortal.go) reconstructs mjai actions from the accepted local round. [Mortal.kt](../app/src/main/java/io/github/chorusfruit/majsoulmax/Mortal.kt) runs ONNX Runtime on the CPU with a 1012 × 34 observation and a 46-action mask. It requests a second decision for a riichi discard. An incomplete history, unsupported rules, or mismatched hand cause fallback. Decisions are advisory only.
- The independent lightweight model in `helper/value.bin` is trained by `tools/train_neural.py`. It makes no changes to Mortal-S42.

## Licensing

The modified encoder is distributed under [AGPL-3.0-or-later](../app/src/main/assets/licenses/mortal-agpl.txt) with the corresponding source and build steps above. The project retains its GPLv3 license, with the combination covered by section 13. The unmodified weights are [Apache-2.0](../app/src/main/assets/licenses/s42-LICENSE.txt) with the [upstream notice](../app/src/main/assets/licenses/s42-NOTICE.txt). ONNX Runtime is [MIT-licensed](../app/src/main/assets/licenses/onnxruntime.txt). The deployed app supplies inference locally and requires no additional model download.

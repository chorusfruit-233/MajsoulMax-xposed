#!/usr/bin/env python3
"""Check module entry points in the final Android artifact, not just source files."""

import argparse
import hashlib
import pathlib
import struct
import subprocess
import tempfile
import zipfile

PACKAGE = "io.github.chorusfruit.majsoulmax"
ABIS = {"arm64-v8a", "armeabi-v7a"}
SCOPES = {"com.soulgamechst.majsoul", "com.YoStarJP.MajSoul", "com.YoStarEN.MahjongSoul"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def dex_classes(data):
    """Read DEX string/type/class-def tables to distinguish classes from references."""
    def u32(pos):
        return struct.unpack_from("<I", data, pos)[0]

    check(data.startswith(b"dex\n"), "Invalid classes.dex")
    strings, types, count, definitions = u32(60), u32(68), u32(96), u32(100)
    for number in range(count):
        class_idx = u32(definitions + 32 * number)
        name_idx = u32(types + 4 * class_idx)
        pos = u32(strings + 4 * name_idx)
        while data[pos] & 128:
            pos += 1
        yield data[pos + 1:data.index(b"\0", pos + 1)].decode("utf-8", "replace")


def verify(apk):
    with zipfile.ZipFile(apk) as z, tempfile.TemporaryDirectory() as directory:
        check(z.testzip() is None, "APK CRC mismatch")
        names = z.namelist()
        check(len(names) == len(set(names)), "Duplicate ZIP entry")

        assets = pathlib.Path(__file__).resolve().parents[1] / "app/src/main/assets"
        faces = [f"tiles/{n}{s}.png" for s in "mps" for n in range(10)]
        faces.extend(f"tiles/{n}z.png" for n in range(1, 8))
        check({n for n in names if n.startswith("assets/tiles/")} == {"assets/" + f for f in faces},
              "Expected all 37 mahjong faces, including red fives")
        for path in ("wardrobe_names.json", "licenses/mahjong-helper.txt", "licenses/go.txt", "licenses/tiles.txt", *faces):
            check(z.read("assets/" + path) == (assets / path).read_bytes(), f"Wrong asset: {path}")
        for path in ("mortal-agpl.txt", "s42-LICENSE.txt", "s42-NOTICE.txt", "onnxruntime.txt", "mortal.txt",
                     "mortal-sanma.txt"):
            check(z.read("assets/licenses/" + path) == (assets / "licenses" / path).read_bytes(), f"Wrong license: {path}")
        with z.open("assets/mortal/s42.onnx") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        check(digest.hexdigest() == "30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4",
              "Mortal-S42 model mismatch")
        sanma = pathlib.Path(__file__).resolve().parents[1] / "mortal/sanma.onnx"
        policy = z.read("assets/mortal/sanma.onnx")
        check(policy == sanma.read_bytes(), "Sanma policy mismatch")
        check(hashlib.sha256(policy).hexdigest() == "c9b100c5d56beca8faba56cb42b8efdaa6d72ac98e93d0516a0284e81fa78f17",
              "Expected the ten-epoch sanma policy")

        def resource(path):
            return z.read("META-INF/xposed/" + path).decode().strip()

        entry = resource("java_init.list")
        native = resource("native_init.list")
        check(entry == PACKAGE + ".MajsoulModule", "Java entry changed")
        check(native == "libmajsoulmax.so", "Native entry changed")
        check(set(resource("scope.list").splitlines()) == SCOPES, "Unexpected scope")
        props = dict(line.split("=", 1) for line in resource("module.prop").splitlines())
        check(props.get("minApiVersion") == props.get("targetApiVersion") == "102", "Wrong API")
        check(props.get("staticScope") == "true", "Scope is not fixed")
        classes = set()
        for name in names:
            if name.startswith("classes") and name.endswith(".dex"):
                classes.update(dex_classes(z.read(name)))
        for name in [entry, PACKAGE + ".NativeBridge", PACKAGE + ".MainActivity",
                     PACKAGE + ".MahjongEngine", PACKAGE + ".FloatingPanel", PACKAGE + ".Mortal",
                     "ai.onnxruntime.OrtSession",
                     "io.github.libxposed.service.XposedProvider"]:
            check("L" + name.replace(".", "/") + ";" in classes, f"Class missing: {name}")
        check(not any(c.startswith("Lio/github/libxposed/api/") for c in classes),
              "Framework API must be compileOnly")
        check(not any(n.endswith((".key", ".cer", "xposed_init")) for n in names),
              "Unexpected legacy asset")
        check({n.split("/")[1] for n in names if n.startswith("lib/")} == ABIS, "Wrong ABI list")
        jni = "Java_" + PACKAGE.replace(".", "_")
        model = (pathlib.Path(__file__).resolve().parents[1] / "helper/value.bin").read_bytes()
        for abi in sorted(ABIS):
            for lib, needed in [(native, {"native_init", jni + "_NativeBridge_configure"}),
                                ("libmortal_encoder.so", {jni + "_Mortal_encode"}),
                                ("libsanma_encoder.so", {jni + "_Mortal_encodeSanma"}),
                                ("libonnxruntime.so", {"OrtGetApiBase"}),
                                ("libonnxruntime4j_jni.so", set()),
                                ("libmahjonghelper.so", {jni + "_MahjongEngine_analyze", jni + "_MahjongEngine_step"})]:
                library = pathlib.Path(directory, lib)
                data = z.read(f"lib/{abi}/{lib}")
                if lib == "libmahjonghelper.so":
                    check(model and model in data, f"{abi} missing embedded neural weights")
                library.write_bytes(data)
                symbols = subprocess.check_output(["readelf", "--dyn-syms", "--wide", library], text=True)
                exports = {line.split()[7].split("@")[0] for line in symbols.splitlines()
                           if "GLOBAL" in line and "UND" not in line and "DEFAULT" in line}
                check(needed <= exports, f"{abi}/{lib} missing {needed - exports}")
                if abi == "arm64-v8a":
                    elf = subprocess.check_output(["readelf", "-lW", library], text=True)
                    loads = [int(line.split()[-1], 16) for line in elf.splitlines() if line.strip().startswith("LOAD ")]
                    check(loads and min(loads) >= 16384, f"{lib} needs 16 KiB page support")
        print(f"{apk}: API 102, Java + native entry points, mahjong-helper, Mortal-S42 + sanma, both ARM ABIs, scope OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=pathlib.Path, nargs="+")
    for file in parser.parse_args().apk:
        verify(file)

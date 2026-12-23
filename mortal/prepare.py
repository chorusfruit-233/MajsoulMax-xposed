"""Prepare the Android and host builds of Mortal's v4 observation encoder."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
REV = "0cff2b52982be5b1163aa9a62fb01f03ce91e0d2"
MODEL_SHA = "30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4"


def fetch(path, url, digest):
    def valid():
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    if not valid():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as source, path.open("wb") as f:
            shutil.copyfileobj(source, f)
        if not valid():
            path.unlink()
            raise ValueError(f"Checksum mismatch for {path.name}")


def prepare(out):
    archive = out / "Mortal.tar.gz"
    fetch(archive, f"https://codeload.github.com/Equim-chan/Mortal/tar.gz/{REV}",
          "6531f46ba2f2b40a69528bf5362f9c89294ad72521aec4f59e208400c379e62c")
    src = out / "encoder/src"
    src.mkdir(parents=True, exist_ok=True)
    for filename in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(ROOT / filename, src.parent / filename)
    shutil.copyfile(ROOT / "lib.rs", src / "lib.rs")
    # Retain the original state, algorithms and feature ordering. Drop only
    # the CPython bindings and modules for training, arena and file I/O.
    prefix = f"Mortal-{REV}/libriichi/src/"
    modules = set(re.findall(r"^mod (\w+);", (src / "lib.rs").read_text(), re.M))
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if name.split("/")[0].split(".")[0] not in modules:
                continue
            if name.startswith("mjai/") and name != "mjai/event.rs":
                continue
            dest = src / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = tar.extractfile(member).read()
            if not name.endswith(".rs"):
                dest.write_bytes(data)
                continue
            text = data.decode()
            if name == "state/obs_repr.rs":
                begin = text.index("#[pymethods]")
                end = text.index("\nimpl PlayerState {", text.index("fn encode_obs_py"))
                text = text[:begin] + text[end:]
            text = text.split("pub(crate) fn register_module(")[0]
            text = re.sub(r"^use (pyo3|numpy|crate::py_helper)::.*\n", "", text, flags=re.M)
            text = re.sub(r"^[ \t]*#\[(py.*|getter|new)\]\n", "", text, flags=re.M)
            dest.write_text(text)
    (src / "mjai/mod.rs").write_text("mod event;\npub use event::Event;\n")
    fetch(out / "assets/mortal/s42.onnx",
          "https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx", MODEL_SHA)


def build(out, ndk, libraries, models):
    prepare(out)
    target = out / "encoder/target"
    host = next(p for p in (ndk / "toolchains/llvm/prebuilt").iterdir() if p.is_dir())
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    cargo = ["cargo", "build", "--locked", "--release"]
    if sys.platform.startswith("linux"):
        subprocess.run(cargo, cwd=out / "encoder", env=env, check=True)
    targets = [("arm64-v8a", "aarch64-linux-android", "aarch64-linux-android"),
               ("armeabi-v7a", "armv7-linux-androideabi", "armv7a-linux-androideabi")]
    for _, triple, clang in targets:
        suffix = ".cmd" if os.name == "nt" else ""
        linker = host / f"bin/{clang}26-clang{suffix}"
        env["CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"] = str(linker)
        cargo.extend(["--target", triple])
    env["RUSTFLAGS"] = "-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libmortal_encoder.so"
    subprocess.run(cargo, cwd=out / "encoder", env=env, check=True)
    for abi, triple, _ in targets:
        dest = libraries / abi
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target / triple / "release/libmortal_encoder.so", dest / "libmortal_encoder.so")
    dest = models / "mortal"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "assets/mortal/s42.onnx", dest / "s42.onnx")


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))

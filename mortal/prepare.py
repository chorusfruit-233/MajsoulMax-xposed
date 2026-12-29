"""Build the separate Mortal v4 (four seats) and Mateces v5 (three seats) encoders."""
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
SANMA_REV = "bf69bc320d6072bbeae2abfdc57bf876a5bab2e3"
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
    sources(out / "encoder", archive, f"Mortal-{REV}", "mortal_encoder")
    sanma(out)
    fetch(out / "assets/mortal/s42.onnx",
          "https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx", MODEL_SHA)


def sanma(out):
    archive = out / "Sanma.tar.gz"
    fetch(archive, f"https://codeload.github.com/Mateces/mortal-sanma/tar.gz/{SANMA_REV}",
          "ec2b8af49209ac4658d12286bb857e3f9394d9180e2dc110155913ef9a348f37")
    sources(out / "sanma", archive, f"mortal-sanma-{SANMA_REV}", "sanma_encoder")


def write_source(path, data):
    # Keep Cargo's incremental build valid when only the model changes.
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def sources(directory, archive, project, library):
    src = directory / "src"
    src.mkdir(parents=True, exist_ok=True)
    manifest = (ROOT / "Cargo.toml").read_text().replace("[lib]", f'[lib]\nname = "{library}"')
    write_source(directory / "Cargo.toml", manifest.encode())
    write_source(directory / "Cargo.lock", (ROOT / "Cargo.lock").read_bytes())
    write_source(src / "lib.rs", (ROOT / "lib.rs").read_bytes())
    # Retain the original state, algorithms and feature ordering. Drop only
    # the CPython bindings and modules for training, arena and file I/O.
    prefix = f"{project}/libriichi/src/"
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
                write_source(dest, data)
                continue
            text = data.decode()
            if name == "state/obs_repr.rs":
                begin = text.index("#[pymethods]")
                end = text.index("\nimpl PlayerState {", text.index("fn encode_obs_py"))
                text = text[:begin] + text[end:]
            text = text.split("pub(crate) fn register_module(")[0]
            text = re.sub(r"^use (pyo3|numpy|crate::py_helper)::.*\n", "", text, flags=re.M)
            text = re.sub(r"^[ \t]*#\[(py.*|getter|new)\]\n", "", text, flags=re.M)
            write_source(dest, text.encode())
    write_source(src / "mjai/mod.rs", b"mod event;\npub use event::Event;\n")


def build(out, ndk, libraries, models):
    prepare(out)
    target = out / "encoder/target"
    host = next(p for p in (ndk / "toolchains/llvm/prebuilt").iterdir() if p.is_dir())
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    cargo = ["cargo", "build", "--lib", "--locked", "--release"]
    targets = [("arm64-v8a", "aarch64-linux-android", "aarch64-linux-android"),
               ("armeabi-v7a", "armv7-linux-androideabi", "armv7a-linux-androideabi")]
    for _, triple, clang in targets:
        suffix = ".cmd" if os.name == "nt" else ""
        linker = host / f"bin/{clang}26-clang{suffix}"
        env["CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"] = str(linker)
    for folder, library, flags in [("encoder", "libmortal_encoder.so", []),
                                   ("sanma", "libsanma_encoder.so", ["--features", "sanma"])]:
        if sys.platform.startswith("linux"):
            subprocess.run(cargo + flags, cwd=out / folder, env=env, check=True)
        for abi, triple, _ in targets:
            subprocess.run(["cargo", "rustc", "--locked", "--release", "--lib", "--target", triple,
                            *flags, "--", "-C", "link-arg=-Wl,-z,max-page-size=16384",
                            "-C", f"link-arg=-Wl,-soname,{library}"], cwd=out / folder, env=env, check=True)
            dest = libraries / abi
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target / triple / "release" / library, dest / library)
    dest = models / "mortal"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "assets/mortal/s42.onnx", dest / "s42.onnx")
    # A single joint policy handles both discards and optional win offers.
    # Gradle can reuse this output directory across upgrades from test.18.
    (dest / "sanma-win.onnx").unlink(missing_ok=True)
    shutil.copyfile(ROOT / "sanma.onnx", dest / "sanma.onnx")


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))

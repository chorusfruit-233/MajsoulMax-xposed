#!/usr/bin/env python3
"""Test the module with upstream ToLua's protobuf-lua and a pinned public LQ schema.

No game APK or account is required. Downloads are verified before building and
are kept in a temporary directory outside the module's source and package.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import tempfile
from urllib.request import urlopen

from google.protobuf import descriptor_pb2
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app/src"
ASSETS = SRC / "main/assets"
UPSTREAM = "https://raw.githubusercontent.com/topameng"
SCHEMA = "https://github.com/Avenshy/MajsoulData/releases/download/0.16.304-4.0.52/liqi.desc"
PB = f"{UPSTREAM}/tolua_runtime/654e0da626328a6c4cf9824c4e50f31109ddae4e/pb.c"
LUA = f"{UPSTREAM}/tolua/729e306ca39fb3f7b79460f07d1804bc7c2641ee/Assets/ToLua/Lua"
DIGESTS = json.loads(Path(__file__).with_name("tolua-sha256.json").read_text())


def fetch(directory, name):
    url = {"liqi.desc": SCHEMA, "pb.c": PB}.get(name, f"{LUA}/{name}")
    with urlopen(url, timeout=30) as response:
        data = response.read(1024 * 1024)
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    (directory / name).write_bytes(data)


def descriptors(schema):
    """Generate the descriptor tables consumed by ToLua's protobuf.Message."""
    kinds = {1: 5, 2: 6, 3: 2, 4: 4, 5: 1, 6: 4, 7: 3, 8: 7, 9: 9,
             11: 10, 12: 9, 13: 3, 14: 8, 15: 1, 16: 2, 17: 1, 18: 2}
    types = {}
    result = {}

    def register(message, prefix):
        name = prefix + "." + message.name
        types[name] = message
        for nested in message.nested_type:
            register(nested, name)

    def describe(name):
        if name in result:
            return
        message = types[name]
        fields = []
        result[name] = dict(name=message.name, full_name=name[1:], fields=fields, enum_types=[], extensions=[])
        for index, field in enumerate(message.field):
            kind = field.type
            entry = dict(name=field.name, number=field.number, label=field.label,
                         index=index, type=kind, cpp_type=kinds[kind])
            if field.label == field.LABEL_REPEATED:
                entry["default_value"] = []
            elif kind != field.TYPE_MESSAGE:
                entry["default_value"] = {8: False, 9: "", 12: ""}.get(kind, 0)
            if kind == field.TYPE_MESSAGE:
                entry["message_type"] = field.type_name
                describe(field.type_name)
            fields.append(entry)

    for file in descriptor_pb2.FileDescriptorSet.FromString(schema).file:
        if file.package == "lq":
            for message in file.message_type:
                register(message, ".lq")
    # Exercise every registered route and follow its references. Recent schemas
    # carry LiQiSuccess as a field instead of a standalone ActionLiqi message.
    names = set(json.loads((ASSETS / "settings.json").read_text())["sendAction"])
    names.discard("ActionLiqi")
    names.add("ActionFillAwaitingTiles")
    for path in ["appearance.lua", "events.lua", "panel.lua"]:
        code = (SRC / "main/lua" / path).read_text()
        names.update(re.findall(r"(?:choices|routes|handlers)\.(\w+)", code))
    for name in sorted(names):
        describe(".lq." + name)
    return result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "protobuf").mkdir()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda name: fetch(work, name), DIGESTS))
        if "LUA_INCLUDE_DIR" in os.environ:
            flags = ["-I" + os.environ["LUA_INCLUDE_DIR"]]
        else:
            flags = shlex.split(subprocess.check_output(["pkg-config", "--cflags", "lua5.1"], text=True))
        subprocess.run(["cc", *flags, "-O2", "-fPIC", "-shared", "pb.c", "-o", "pb.so", "-lm"],
                       cwd=work, check=True)

        settings = json.loads((ASSETS / "settings.json").read_text())
        settings.update(showRecords=True, rememberChoices=True, helperSwitch=True, panelSwitch=True)
        profile = json.loads((ASSETS / "settings.mod.json").read_text())
        profile["nickname"] = "local"
        catalog = yaml.safe_load((ASSETS / "max_data.yaml").read_text())
        config = dict(config=dict(settings=settings, profile=profile), catalog=catalog)
        model = descriptors((work / "liqi.desc").read_bytes())
        (work / "config.json").write_text(json.dumps(config))
        (work / "desc.json").write_text(json.dumps(model))
        subprocess.run([os.environ.get("LUA", "lua5.1"), SRC / "test/lua/protobuf.lua", SRC / "main/lua"],
                       cwd=work, check=True)
        trace = json.loads((work / "panel-reentry.json").read_text())
        if trace != json.loads((ROOT / "helper/testdata/reentry.json").read_text()):
            raise ValueError("ToLua emitted a different feed from the Go reconnect regression test")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Refresh the bundled data-only catalog from the current MajsoulData release."""

import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

ASSETS = Path(__file__).resolve().parents[1] / "app/src/main/assets"
REPO = "Avenshy/MajsoulData"
MAX_BYTES = 192 * 1024


def read(url):
    with urlopen(Request(url, headers={"User-Agent": "MajsoulMax-Android"}), timeout=30) as response:
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or not response.url.startswith("https://"):
            raise ValueError("Invalid download")
        return data


def main():
    release = json.loads(read(f"https://api.github.com/repos/{REPO}/releases/latest"))
    version = release["tag_name"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", version):
        raise ValueError("Invalid release tag")
    asset, = (a for a in release["assets"] if a["name"] == "max_data.yaml")
    path = ASSETS / "max_data.yaml"
    settings_path = ASSETS / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    digest = asset["digest"]
    if settings["liqiVersion"] == version and digest == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest():
        print(f"Catalog already at {version}")
        return
    data = read(f"https://github.com/{REPO}/releases/download/{version}/max_data.yaml")
    if digest != "sha256:" + hashlib.sha256(data).hexdigest():
        raise ValueError("Release checksum mismatch")
    sections = set(re.findall(r"^([a-z_]+):$", data.decode("utf-8"), re.MULTILINE))
    if sections != {"character", "skin", "title", "item", "loading_image", "emoji", "endings"}:
        raise ValueError("Catalog format changed")
    settings["liqiVersion"] = version
    path.write_bytes(data)
    settings_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated catalog to {version}")


if __name__ == "__main__":
    main()

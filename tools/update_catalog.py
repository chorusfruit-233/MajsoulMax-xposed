#!/usr/bin/env python3
"""Refresh the bundled catalog and offline display names from one MajsoulData release."""

import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

ASSETS = Path(__file__).resolve().parents[1] / "app/src/main/assets"
REPO = "Avenshy/MajsoulData"
MAX_BYTES = 192 * 1024


def read(url, limit=MAX_BYTES):
    with urlopen(Request(url, headers={"User-Agent": "MajsoulMax-Android"}), timeout=30) as response:
        data = response.read(limit + 1)
        if len(data) > limit or not response.url.startswith("https://"):
            raise ValueError("Invalid download")
        return data


def localized(row):
    names = row["name"]
    for language in ("chs", "chs_t", "jp", "en", "kr"):
        text = " ".join((names.get(language) or "").split())
        if text and not text.isdecimal() and len(text) <= 128 and text.isprintable():
            return text
    raise ValueError(f"Missing name for {row['id']}")


# Some different cosmetics share a localized label. The icon identifies the
# visual variant, even when the same award is issued again in a later season.
VARIANTS = {
    "zuichuquesheng.png": "四麻", "zuichuquesheng3.png": "三麻",
    "zuichuhuntian.png": "四麻", "zuichuhuntian3.png": "三麻",
    "24sxz1.png": "春季", "24sxz2.png": "夏季", "24sxz3.png": "秋季", "24sxz4.png": "冬季",
    "24sszy.png": "2024", "25sszy.png": "2025", "ssz_y.png": "另一款",
    "25caihong1.png": "2025", "26caihong1.png": "2026",
    "kirins1en.png": "麒麟战", "25catfoodbowl.png": "Catfood Bowl", "2509qilinzhan.png": "麒麟战第三季",
    "tablecloth_24qilinzhan.jpg": "2024",
    **{f"kirin{year}cn.png": "中文" for year in range(2022, 2026)},
    **{f"kirin{year}jp.png": "日文" for year in range(2023, 2026)},
    "kirin2022.png": "日文",
}


def display_names(version, catalog):
    def table(name):
        url = f"https://raw.githubusercontent.com/{REPO}/{version}/data/tables/item_definition/{name}.json"
        rows = json.loads(read(url, 5 * 1024 * 1024))
        return {row["id"]: row for row in rows}

    characters, skins = table("character"), table("skin")
    titles, items, images = table("title"), table("item"), table("loading_image")
    names = {}
    for section, rows in (("character", characters), ("skin", skins), ("title", titles),
                          ("item", items), ("loading_image", images)):
        # Only the flat ID lists, never nested emoji entries.
        match = re.search(rf"^{section}:((?:\n- [0-9]+)+)$", catalog, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing {section} list")
        labels = names[section] = {}
        for key in map(int, re.findall(r"[0-9]+", match[1])):
            if section == "loading_image":
                # max_data includes both illustration records and their unlock items.
                row = items[key] if key in items else next(
                    items[i] for i in images[key]["unlock_items"] if i in items)
            else:
                row = rows[key]
            label = localized(row)
            if section in ("title", "item"):
                variant = VARIANTS.get((row.get("icon") or "").split("/")[-1])
                if variant:
                    label += " · " + variant
            labels[key] = label
    for key in names["character"]:
        default = characters[key]["init_skin"]
        if default not in names["skin"] or skins[default]["character_id"] != key:
            raise ValueError(f"Missing initial skin for {key}")
        names["skin"][default] = "初始装扮"
    # Prefer actual illustration records when selecting a new background. Older
    # profiles may still contain an unlock item instead, so label both forms.
    names["backgrounds"] = [key for key in images if key in names["loading_image"]]
    names["characterAliases"] = {
        key: " ".join(dict.fromkeys(value.strip() for value in characters[key]["name"].values()
                                    if value and value.strip() != label and not value.isdecimal()))
        for key, label in names["character"].items()
    }
    # The upstream table encodes the riichi stick slot (zero) as null.
    names["itemSlots"] = {key: items[key]["type"] or 0 for key in names["item"]}
    encoded = (json.dumps(names, indent=2, ensure_ascii=False) + "\n").encode()
    if len(encoded) > MAX_BYTES:
        raise ValueError("Display names exceed the app's asset size limit")
    return encoded


def main():
    release = json.loads(read(f"https://api.github.com/repos/{REPO}/releases/latest"))
    version = release["tag_name"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", version):
        raise ValueError("Invalid release tag")
    asset, = (a for a in release["assets"] if a["name"] == "max_data.yaml")
    path = ASSETS / "max_data.yaml"
    settings_path = ASSETS / "settings.json"
    names_path = ASSETS / "wardrobe_names.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    digest = asset["digest"]
    data = path.read_bytes()
    if digest != "sha256:" + hashlib.sha256(data).hexdigest():
        data = read(f"https://github.com/{REPO}/releases/download/{version}/max_data.yaml")
        if digest != "sha256:" + hashlib.sha256(data).hexdigest():
            raise ValueError("Release checksum mismatch")
    catalog = data.decode("utf-8")
    sections = set(re.findall(r"^([a-z_]+):$", catalog, re.MULTILINE))
    if sections != {"character", "skin", "title", "item", "loading_image", "emoji", "endings"}:
        raise ValueError("Catalog format changed")
    labels = display_names(version, catalog)
    settings["liqiVersion"] = version
    path.write_bytes(data)
    names_path.write_bytes(labels)
    settings_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated catalog and display names to {version}")


if __name__ == "__main__":
    main()

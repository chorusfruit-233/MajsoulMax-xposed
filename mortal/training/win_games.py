"""Read Tenhou sanma XML in recorded order for joint or win-only training."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import zstandard


def tile(index):
    if index in (52, 88):
        return "5pr" if index == 52 else "5sr"
    if 108 <= index < 136:
        return "ESWNPFC"[(index - 108) // 4]
    if not (0 <= index < 4 or 32 <= index < 108):
        raise ValueError(f"Unexpected sanma tile {index}")
    return f"{index // 4 % 9 + 1}{'mps'[index // 36]}"


def meld(actor, code, discard):
    if code & 4:
        raise ValueError("Unexpected chi")
    if code & 24:
        base = ((code >> 9) // 3) * 4
        extra = base + ((code >> 5) & 3)
        copies = [t for t in range(base, base + 4) if t != extra]
        if code & 16:
            return {"type": "kakan", "actor": actor, "pai": tile(extra), "consumed": list(map(tile, copies))}
        kind = "pon"
    elif code & 32:
        return {"type": "nukidora", "actor": actor, "pai": tile(code >> 8)}
    else:
        base = (code >> 10) * 4
        copies = list(range(base, base + 4))
        if code & 3 == 0:
            return {"type": "ankan", "actor": actor, "consumed": list(map(tile, copies))}
        kind = "daiminkan"
    target, called = discard
    copies.remove(called)
    return {
        "type": kind,
        "actor": actor,
        "target": target,
        "pai": tile(called),
        "consumed": list(map(tile, copies)),
    }


def events(xml):
    # Tenhou skips the fourth position of each wind, even at a 3-player
    # table. Replay the original XML order rather than reconstructing turns.
    active = False
    discard = drawn = None
    for tag in ElementTree.fromstring(xml):
        name, attrs = tag.tag, tag.attrib
        if name == "INIT":
            if active:
                yield {"type": "end_kyoku"}
            seed = list(map(int, attrs["seed"].split(",")))
            wind, dealer = divmod(seed[0], 4)
            if dealer >= 3 or dealer != int(attrs["oya"]):
                raise ValueError("Dealer disagrees with round number")
            discard = drawn = None
            active = True
            yield {
                "type": "start_kyoku",
                "bakaze": "ESWN"[wind],
                "kyoku": dealer + 1,
                "oya": dealer,
                "honba": seed[1],
                "kyotaku": seed[2],
                "dora_marker": tile(seed[5]),
                "scores": [100 * int(s) for s in attrs["ten"].split(",")[:3]],
                "tehais": [[tile(int(t)) for t in attrs[f"hai{i}"].split(",")] for i in range(3)],
            }
        elif name[1:].isdigit() and name[0] in "TUVDEF":
            who = "TUVDEF".index(name[0])
            index = int(name[1:])
            if who < 3:
                drawn = (who, index)
                yield {"type": "tsumo", "actor": who, "pai": tile(index)}
            else:
                discard = (who - 3, index)
                yield {"type": "dahai", "actor": who - 3, "pai": tile(index), "tsumogiri": drawn == discard}
                drawn = None
        elif name == "N":
            yield meld(int(attrs["who"]), int(attrs["m"]), discard)
            drawn = None
        elif name == "REACH":
            yield {"type": "reach" if attrs["step"] == "1" else "reach_accepted", "actor": int(attrs["who"])}
        elif name == "DORA":
            yield {"type": "dora", "dora_marker": tile(int(attrs["hai"]))}
        elif name == "AGARI":
            yield {"type": "hora", "actor": int(attrs["who"]), "target": int(attrs["fromWho"])}
        elif name == "RYUUKYOKU":
            yield {"type": "ryukyoku"}
    if active:
        yield {"type": "end_kyoku"}
    yield {"type": "end_game"}


if __name__ == "__main__":
    zstd = zstandard.ZstdDecompressor()
    for file in sorted(Path(sys.argv[1]).glob("*.xml.zst")):
        with file.open("rb") as source, zstd.stream_reader(source) as stream:
            print(json.dumps(list(events(stream.read())), separators=(",", ":")))

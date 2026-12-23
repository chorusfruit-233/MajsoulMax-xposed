"""Convert the pinned Mateces/mortal-sanma XML fixtures to anonymous mjai games.

Use PYTHONPATH pointing to Mateces/tenhou-sanma-to-mjai at
e0bd7bffe24227f97600c710cffa4490117b634a. Never retain start_game names.
"""

import json
import subprocess
import sys
from pathlib import Path

from tenhou6_to_mjai import convert_tenhou6_json
from xml_to_tenhou6 import convert_xml_to_tenhou6

for game in sorted(Path(sys.argv[1]).glob("*.xml.zst")):
    xml = subprocess.check_output(["zstd", "-dc", str(game)]).decode()
    events = convert_tenhou6_json(convert_xml_to_tenhou6(xml))
    print(json.dumps([e for e in events if e["type"] != "start_game"], separators=(",", ":")))

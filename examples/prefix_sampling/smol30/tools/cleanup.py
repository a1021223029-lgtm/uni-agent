"""List leftover sandboxes for this staged directory. Opt in explicitly to stop."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

tools = Path(os.environ["W"]).resolve() / "tools"
ids = subprocess.check_output(["docker", "ps", "--filter", "name=s5-", "-q"], text=True).split()
if ids:
    boxes = json.loads(subprocess.check_output(["docker", "inspect", *ids]))
    targets = [
        b["Id"]
        for b in boxes
        if re.fullmatch("/s5-[a-f0-9]{32}", b["Name"])
        and any(m["Source"] == str(tools) and m["Destination"] == "/tools" for m in b["Mounts"])
    ]
    print("Matching sandboxes", len(targets), tools)
    if targets and sys.argv[1:] == ["--stop"]:
        subprocess.run(["docker", "stop", "-t", "1", *targets], check=True)
else:
    print("No matching sandboxes")

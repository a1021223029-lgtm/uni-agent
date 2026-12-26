"""Stage only the official selector, never its older verl package."""

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

REVISION = "5edb9e60a5b3402fb335e2f2d75cb4b5144a2175"
URL = f"https://raw.githubusercontent.com/Infini-AI-Lab/GRESO/{REVISION}/verl/trainer/ttis/presampling_selector.py"
SHA256 = "99409b6a7a1e6bd090eb02dd93fd1eed7e08896be35e0882ce85ddc5d352e289"


def stage(repo: Path):
    dest = repo / "uni_agent/_greso_official.py"
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == SHA256:
        return
    source = os.getenv("GRESO_SELECTOR_PATH")
    if source:
        code = Path(source).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=30) as response:
            code = response.read()
    if hashlib.sha256(code).hexdigest() != SHA256:
        raise ValueError(f"Unexpected GRESO selector, expected {SHA256} from {URL}")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(code)
    os.replace(tmp.name, dest)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))

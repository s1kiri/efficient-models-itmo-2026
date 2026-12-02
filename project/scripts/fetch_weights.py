"""Download the original Paprika checkpoint and require its recorded SHA-256."""
import hashlib
import urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'assets/paprika.pt'
EXPECTED='3eaba1b6d01e88ea32b16a6006b04eb3f60327c1dcc841de640d3196898da344'
URL='https://raw.githubusercontent.com/bryandlee/animegan2-pytorch/main/weights/paprika.pt'
if DEST.exists():data=DEST.read_bytes()
else:
    with urllib.request.urlopen(URL,timeout=60) as response:data=response.read()
if hashlib.sha256(data).hexdigest()!=EXPECTED:raise SystemExit('Checkpoint hash differs from the experiment')
DEST.parent.mkdir(exist_ok=True)
DEST.write_bytes(data)
print('Paprika checkpoint verified:',EXPECTED)

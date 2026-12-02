"""Stage the retained, hash-verified mobile pair without PyTorch."""
import hashlib
import json
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'artifacts/mobile'
manifest=json.loads((source/'experiment.json').read_text())
for variant in ['fp32','int8']:
    data=(source/f'{variant}.pte').read_bytes()
    if len(data)!=manifest[variant]['bytes'] or hashlib.sha256(data).hexdigest()!=manifest[variant]['sha256']:
        raise SystemExit(f'Invalid {variant} artifact')
for name,digest in manifest['inputSHA256'].items():
    if hashlib.sha256((source/f'{name}.f32').read_bytes()).hexdigest()!=digest:
        raise SystemExit(f'Invalid {name} tensor')
dest=ROOT/'ios/AnimeGANBenchmark/ExperimentResources'
dest.mkdir(exist_ok=True,parents=True)
for p in source.iterdir():
    if p.is_file():shutil.copyfile(p,dest/p.name)
print(f'Validated and staged {len(list(source.iterdir()))} resources in {dest.relative_to(ROOT)}')

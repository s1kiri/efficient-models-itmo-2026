"""Create a clean source snapshot without changing the existing Git checkout."""
import re
import shutil
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'output/submission'
DEST=OUTPUT/'paprika-int8-ios'
if DEST.exists():shutil.rmtree(DEST)
DEST.mkdir(parents=True)
files=['README.md','THIRD_PARTY.md','requirements.txt','requirements-export.txt','requirements-report.txt','model.py','probe.py','stage_experiment.py','native_probe.cpp','.gitignore','.gitattributes']
for name in files:
    p=ROOT/name
    if p.exists():shutil.copy2(p,DEST/name)
for name in ['scripts','docs','results/final','artifacts','third_party','.github','ios/AnimeGAN','ios/AnimeGANBenchmark','ios/AnimeGAN.xcodeproj','ios/AnimeGANBenchmark.xcodeproj','ios/ExecuTorchRuntime']:
    src=ROOT/name
    if not src.exists():continue
    shutil.copytree(src,DEST/name,ignore=shutil.ignore_patterns('__pycache__','.DS_Store','~$*','xcuserdata','HayaoResources','ExperimentResources','Resources','.build','.swiftpm'))
# The clean copy supports any developer team and contains no account workspace settings.
for p in DEST.rglob('project.pbxproj'):
    s=p.read_text();s=re.sub(r'DEVELOPMENT_TEAM = [^;]*;', 'DEVELOPMENT_TEAM = "";',s);p.write_text(s)
for p in DEST.rglob('xcshareddata/WorkspaceSettings.xcsettings'):p.unlink()
archive=OUTPUT/'paprika-int8-ios.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(DEST.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(OUTPUT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any('/.git/' in n or '/.deps/' in n or '/xcuserdata/' in n for n in z.namelist())
print(archive)
print('files',len(list(DEST.rglob('*'))),'archive_bytes',archive.stat().st_size)

"""Compile the unchanged iOS Swift benchmark against the matching macOS runtime and run it."""
import hashlib
import argparse
import json
import platform
import subprocess
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'.deps/mac-xnnpack'
RUNTIME=ROOT/'.deps/apple/1.5.1'
RESOURCES=ROOT/'artifacts/mobile'
OUTPUT=ROOT/'runs'/('mac-xnnpack-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare_runtime(runtime):
    """Use the exact download pins already maintained by the iOS Swift package."""
    package=(ROOT/'ios/ExecuTorchRuntime/Package.swift').read_text()
    pins=re.findall(r'\.binaryTarget\(name: "([^"]+)",\s+url: "([^"]+)",\s+checksum: "([^"]+)"',package)
    assert len(pins)==4
    runtime.mkdir(parents=True,exist_ok=True)
    for name,url,digest in pins:
        if (runtime/f'{name}.xcframework/macos-arm64/lib{name}_macos.a').exists():continue
        archive=runtime/f'{name}-1.5.1.zip'
        if not archive.exists() or sha(archive)!=digest:
            print(f'Downloading pinned {name} 1.5.1',flush=True)
            urllib.request.urlretrieve(url,archive)
        assert sha(archive)==digest,f'Checksum mismatch: {name}'
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                target=(runtime/entry.filename).resolve()
                assert target.is_relative_to(runtime.resolve()),'Unsafe archive path'
            z.extractall(runtime)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT,help='Fresh directory, never overwrite retained runs')
    parser.add_argument('--runtime-dir',type=Path,default=RUNTIME)
    args=parser.parse_args()
    output=args.output.resolve();runtime=args.runtime_dir.resolve()
    if any((output/f'repeat-{i}/report.json').exists() for i in range(1,4)) or (output/'runtime.json').exists():
        raise SystemExit('Existing matched experiment retained; choose a fresh output directory for another experiment')
    manifest=json.loads((RESOURCES/'experiment.json').read_text())
    phone=json.loads((ROOT/'results/final/iphone/report.json').read_text())
    assert manifest==phone['manifest']
    for v in ('fp32','int8'):
        assert sha(RESOURCES/(v+'.pte'))==manifest[v]['sha256']
    for name in manifest['evaluation']:
        assert sha(RESOURCES/(name+'.f32'))==manifest['inputSHA256'][name]
    WORK.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    prepare_runtime(runtime)
    sources=[ROOT/'scripts/mac_xnnpack_benchmark.swift',*[ROOT/'ios/AnimeGANBenchmark'/n for n in ('ExperimentRunner.swift','ExperimentProfile.swift','ExperimentReport.swift')]]
    core=runtime/'executorch.xcframework/macos-arm64'
    libraries=[runtime/f'{name}.xcframework/macos-arm64/lib{name}_macos.a' for name in ('backend_xnnpack','kernels_optimized','threadpool')]
    binary=WORK/'mac_xnnpack_benchmark'
    command=['xcrun','swiftc','-O','-suppress-warnings','-module-cache-path',str(ROOT/'.deps/module-cache'),'-I',str(core/'Headers'),*[str(p) for p in sources],'-o',str(binary),'-L',str(core),'-lexecutorch_macos']
    for path in libraries:command+=['-Xlinker','-force_load','-Xlinker',str(path)]
    for name in ('Accelerate','Foundation','CoreGraphics','CoreImage','CoreVideo','Metal','MetalPerformanceShaders'):command+=['-framework',name]
    command+=['-lc++']
    with (WORK/'build.log').open('w') as log:
        built=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if built.returncode:
        print((WORK/'build.log').read_text()[-12000:]);raise SystemExit(built.returncode)
    info={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'machine':platform.machine(),'runtime':'ExecuTorch 1.5.1 Apple binaries / XNNPACK CPU','optimization':'Swift -O, same Release code path as iOS','execution_source':'Shared iOS ExperimentRunner.swift and ExperimentProfile.swift; ExperimentReport serialization, with explicit CSV string types for compiler compatibility','thread_policy':'Runtime default; same Module.load(forward) API as iPhone; no explicit thread override; actual thread count not recorded','manifest':manifest,'binary_sha256':sha(binary),'sources':{str(p.relative_to(ROOT)):sha(p) for p in sources},'libraries':{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p) for p in [core/'libexecutorch_macos.a',*libraries]},'build_command':command,'runs':[]}
    for i in range(1,4):
        folder=output/f'repeat-{i}'
        print(f'Run {i}/3: {folder}',flush=True)
        subprocess.run([str(binary),str(RESOURCES),str(folder)],check=True,cwd=ROOT)
        report=json.loads((folder/'report.json').read_text())
        assert report['manifest']==phone['manifest'] and report['buildConfiguration']=='Release'
        assert len(report['trace'])==134
        assert not report['lowPowerMode']
        info['runs'].append({'path':str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),'report_sha256':sha(folder/'report.json')})
        (output/'runtime.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print('Completed three fresh processes; original experiment files unchanged',flush=True)

if __name__=='__main__':main()

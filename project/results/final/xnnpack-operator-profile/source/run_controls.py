import subprocess
from pathlib import Path
R=Path.cwd();w=R/'.deps/mac-xnnpack/operator-profile';out=R/'results/final/xnnpack-operator-profile';out.mkdir(exist_ok=True)
conditions=[('baseline-traced',w/'stock',R/'artifacts/mobile',1),('padding-traced',w/'stock',w/'preserved-padding-v3',1),('ios-norm-traced',w/'ios-norm',R/'artifacts/mobile',1),('padding-plain',w/'stock',w/'preserved-padding-v3',0),('baseline-plain',w/'stock',R/'artifacts/mobile',0)]
for name,binary,resources,traced in conditions:
 folder=out/name
 if folder.exists():raise SystemExit('Refusing to overwrite '+str(folder))
 folder.mkdir();print(name,flush=True)
 subprocess.run([str(binary),str(resources),str(folder),'10',str(traced)],check=True)

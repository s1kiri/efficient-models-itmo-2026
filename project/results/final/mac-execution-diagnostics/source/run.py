import json,subprocess,hashlib
from pathlib import Path
R=Path.cwd();W=R/'.deps/mac-xnnpack/thread-diagnostic';runtime=R/'.deps/apple/1.5.1';core=runtime/'executorch.xcframework/macos-arm64'
text=(R/'scripts/mac_xnnpack_benchmark.swift').read_text()
text=text.replace('@main struct MacXNNPACKBenchmark {','@_silgen_name("enn_set_threads")\nfunc enn_set_threads(_ requested: Int32) -> UInt\n\n@main struct MacXNNPACKBenchmark {')
text=text.replace('CommandLine.arguments.count == 3','CommandLine.arguments.count == 4')
text=text.replace('let runner = ExperimentRunner()', 'let count = enn_set_threads(Int32(CommandLine.arguments[3])!)\n        print("ACTUAL_THREADS=\\(count)")\n        let runner = ExperimentRunner()')
text=text.replace('repeats: 60','repeats: 20').replace('/60','/20')
(W/'diagnostic.swift').write_text(text)
subprocess.run(['xcrun','clang++','-std=c++17','-O2','-Wno-deprecated-declarations','-Wno-nonportable-include-path','-I',str(W),'-I',str(core/'Headers'),'-c',str(W/'bridge.cpp'),'-o',str(W/'bridge.o')],check=True)
sources=[W/'diagnostic.swift',*[R/'ios/AnimeGANBenchmark'/n for n in ('ExperimentRunner.swift','ExperimentProfile.swift','ExperimentReport.swift')]]
command=['xcrun','swiftc','-O','-suppress-warnings','-module-cache-path',str(R/'.deps/module-cache'),'-I',str(core/'Headers'),*[str(p) for p in sources],str(W/'bridge.o'),'-o',str(W/'diagnostic'),'-L',str(core),'-lexecutorch_macos']
for name in ('backend_xnnpack','kernels_optimized','threadpool'):command+=['-Xlinker','-force_load','-Xlinker',str(runtime/f'{name}.xcframework/macos-arm64/lib{name}_macos.a')]
for name in ('Accelerate','Foundation','CoreGraphics','CoreImage','CoreVideo','Metal','MetalPerformanceShaders'):command+=['-framework',name]
command+=['-lc++'];subprocess.run(command,check=True)
for threads in (0,4,2,1):
 print('REQUESTED_THREADS',threads,flush=True)
 subprocess.run([str(W/'diagnostic'),str(R/'artifacts/mobile'),str(W/f'results/threads-{threads}'),str(threads)],check=True)

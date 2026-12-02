import json,subprocess
from pathlib import Path
R=Path.cwd();W=R/'.deps/mac-xnnpack/thread-diagnostic';runtime=R/'.deps/apple/1.5.1';core=runtime/'executorch.xcframework/macos-arm64'
bridge=(W/'bridge.cpp').read_text()+'\n#include <pthread.h>\n#include <sys/qos.h>\nextern "C" unsigned enn_current_qos() { return qos_class_self(); }\nextern "C" int enn_raise_qos() { return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); }\n'
(W/'priority_bridge.cpp').write_text(bridge)
text=(W/'diagnostic.swift').read_text()
text=text.replace('@main struct MacXNNPACKBenchmark {','@_silgen_name("enn_current_qos")\nfunc enn_current_qos() -> UInt32\n@_silgen_name("enn_raise_qos")\nfunc enn_raise_qos() -> Int32\n\n@main struct MacXNNPACKBenchmark {')
text=text.replace('CommandLine.arguments.count == 4','CommandLine.arguments.count == 5')
text=text.replace('let count = enn_set_threads', 'let high = CommandLine.arguments[4] == "high"\n        print("MAIN_QOS_BEFORE=\\(enn_current_qos()) priority=\\(Task.currentPriority.rawValue)")\n        if high { print("RAISE_QOS_STATUS=\\(enn_raise_qos())") }\n        let count = enn_set_threads')
text=text.replace('let result = try await runner.run', 'let result = try await Task.detached(priority: high ? .userInitiated : .medium) {\n            try await runner.run')
text=text.replace('        let encoder = JSONEncoder()', '        }.value\n        let encoder = JSONEncoder()')
(W/'priority.swift').write_text(text)
runner=(R/'ios/AnimeGANBenchmark/ExperimentRunner.swift').read_text().replace('        guard repeats >= 20', '        print("RUN_QOS=\\(enn_current_qos()) priority=\\(Task.currentPriority.rawValue)")\n        guard repeats >= 20')
(W/'PriorityRunner.swift').write_text(runner)
subprocess.run(['xcrun','clang++','-std=c++17','-O2','-Wno-deprecated-declarations','-Wno-nonportable-include-path','-I',str(W),'-I',str(core/'Headers'),'-c',str(W/'priority_bridge.cpp'),'-o',str(W/'priority_bridge.o')],check=True)
sources=[W/'priority.swift',W/'PriorityRunner.swift',*[R/'ios/AnimeGANBenchmark'/n for n in ('ExperimentProfile.swift','ExperimentReport.swift')]]
command=['xcrun','swiftc','-O','-suppress-warnings','-module-cache-path',str(R/'.deps/module-cache'),'-I',str(core/'Headers'),*[str(p) for p in sources],str(W/'priority_bridge.o'),'-o',str(W/'priority'),'-L',str(core),'-lexecutorch_macos']
for name in ('backend_xnnpack','kernels_optimized','threadpool'):command+=['-Xlinker','-force_load','-Xlinker',str(runtime/f'{name}.xcframework/macos-arm64/lib{name}_macos.a')]
for name in ('Accelerate','Foundation','CoreGraphics','CoreImage','CoreVideo','Metal','MetalPerformanceShaders'):command+=['-framework',name]
command+=['-lc++'];subprocess.run(command,check=True)
# Paired controls with the same thread count. Additional runs use fresh output directories.
for mode in ('high','default'):
 print('QOS_MODE',mode,flush=True)
 subprocess.run([str(W/'priority'),str(R/'artifacts/mobile'),str(W/f'results/qos-{mode}'),'10',mode],check=True)

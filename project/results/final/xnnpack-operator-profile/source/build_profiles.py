import subprocess
from pathlib import Path
R=Path.cwd();w=R/'.deps/mac-xnnpack/operator-profile';runtime=R/'.deps/apple/1.5.1';core=runtime/'executorch.xcframework/macos-arm64'
for name,lib in [('stock',runtime/'kernels_optimized.xcframework/macos-arm64/libkernels_optimized_macos.a'),('ios-norm',w/'ios-kernel-control/kernels.a')]:
 cmd=['xcrun','clang++','-std=c++17','-O3','-Wno-nonportable-include-path','-I',str(core/'Headers'),str(R/'scripts/profile_xnnpack.cpp'),'-o',str(w/name),'-L',str(core),'-lexecutorch_macos']
 for archive in [runtime/'backend_xnnpack.xcframework/macos-arm64/libbackend_xnnpack_macos.a',lib,runtime/'threadpool.xcframework/macos-arm64/libthreadpool_macos.a']:cmd+=['-Xlinker','-force_load','-Xlinker',str(archive)]
 cmd+=['-framework','Foundation','-framework','Accelerate','-lc++']
 subprocess.run(cmd,check=True)

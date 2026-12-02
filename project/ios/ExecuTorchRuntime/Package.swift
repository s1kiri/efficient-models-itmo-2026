// swift-tools-version:5.9
import PackageDescription

// Pin the runtime to the release used to export both models.
let package = Package(
    name: "ExecuTorchRuntime",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "ExecuTorchRuntime", targets: ["ExecuTorchRuntime"])],
    targets: [
        .target(name: "ExecuTorchRuntime",
                dependencies: ["executorch", "backend_xnnpack", "kernels_optimized", "threadpool"],
                linkerSettings: [
                    .linkedFramework("Accelerate"), .linkedFramework("CoreGraphics"),
                    .linkedFramework("CoreImage"), .linkedFramework("CoreVideo"),
                    .linkedFramework("Foundation"), .linkedLibrary("c++")
                ]),
        .binaryTarget(name: "executorch",
                      url: "https://ossci-ios.s3.amazonaws.com/executorch/executorch-1.5.1.zip",
                      checksum: "8bb2758b726ee86362fe330aa6eccc72c45e7fc15c98087780c4a2ce8a47c1f7"),
        .binaryTarget(name: "backend_xnnpack",
                      url: "https://ossci-ios.s3.amazonaws.com/executorch/backend_xnnpack-1.5.1.zip",
                      checksum: "c53263a131788415ce67bd5fe1caa602a10e42221c4f90cf491b12b00a9c37ba"),
        .binaryTarget(name: "kernels_optimized",
                      url: "https://ossci-ios.s3.amazonaws.com/executorch/kernels_optimized-1.5.1.zip",
                      checksum: "09c0170ef04ee3403e109c07a921c2c8701bedd35c5de70fa223e5fab45f7004"),
        .binaryTarget(name: "threadpool",
                      url: "https://ossci-ios.s3.amazonaws.com/executorch/threadpool-1.5.1.zip",
                      checksum: "a932ee2b57faa11ca79228799a3810a177ab57963f00a96ff70372b4514cd5e6")
    ]
)

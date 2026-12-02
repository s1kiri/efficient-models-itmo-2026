// Reuse the iOS benchmark implementation unchanged on macOS.
import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

@_silgen_name("enn_set_threads")
func enn_set_threads(_ requested: Int32) -> UInt

@_silgen_name("enn_current_qos")
func enn_current_qos() -> UInt32
@_silgen_name("enn_raise_qos")
func enn_raise_qos() -> Int32

@main struct MacXNNPACKBenchmark {
    static func main() async throws {
        guard CommandLine.arguments.count == 5 else {
            fputs("usage: mac_xnnpack_benchmark RESOURCES OUTPUT\n", stderr)
            exit(2)
        }
        let resources = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let folder = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
        let reportURL = folder.appending(path: "report.json")
        guard !FileManager.default.fileExists(atPath: reportURL.path) else {
            fputs("Refusing to overwrite an existing report\n", stderr)
            exit(2)
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let high = CommandLine.arguments[4] == "high"
        print("MAIN_QOS_BEFORE=\(enn_current_qos()) priority=\(Task.currentPriority.rawValue)")
        if high { print("RAISE_QOS_STATUS=\(enn_raise_qos())") }
        let count = enn_set_threads(Int32(CommandLine.arguments[3])!)
        print("ACTUAL_THREADS=\(count)")
        let runner = ExperimentRunner()
        let result = try await Task.detached(priority: high ? .userInitiated : .medium) {
            try await runner.run(resources: resources, repeats: 20) { completed in
            if completed.isMultiple(of: 20) {
                fputs("paired calls: \(completed)/20\n", stderr)
            }
        }
        }.value
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let report = ExperimentReport(result, votes: [:], revealed: false)
        try encoder.encode(report).write(to: reportURL, options: .atomic)
        var csv = "phase,variant,sample,iteration,order_in_pair,wall_ms,process_cpu_time_ms,process_footprint_bytes,thermal_before,thermal_after\n"
        for entry in result.trace {
            let fields: [String] = [entry.phase, entry.variant, entry.sample ?? "", entry.iteration.map { String($0) } ?? "",
                          entry.orderInPair.map { String($0) } ?? "", String(entry.wallMS),
                          entry.processCPUTimeMS.map { String($0) } ?? "",
                          entry.processFootprintBytes.map { String($0) } ?? "", entry.thermalBefore, entry.thermalAfter]
            csv += fields.map { "\"" + $0.replacingOccurrences(of: "\"", with: "\"\"") + "\"" }.joined(separator: ",") + "\n"
        }
        try Data(csv.utf8).write(to: folder.appending(path: "measurements.csv"), options: .atomic)
        for pair in result.pairs {
            for (variant, image) in [("input", pair.input), ("fp32", pair.fp32), ("int8", pair.int8)] {
                let url = folder.appending(path: "\(pair.name)_\(variant).png")
                guard let writer = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
                    throw CocoaError(.fileWriteUnknown)
                }
                CGImageDestinationAddImage(writer, image, nil)
                guard CGImageDestinationFinalize(writer) else { throw CocoaError(.fileWriteUnknown) }
            }
        }
        print("FP32 p50=\(result.fp32.p50MS) p95=\(result.fp32.p95MS); INT8 p50=\(result.int8.p50MS) p95=\(result.int8.p95MS)")
        print(reportURL.path)
    }
}

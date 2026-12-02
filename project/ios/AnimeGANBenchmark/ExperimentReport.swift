import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum ExperimentVote: String, CaseIterable, Codable {
    case a, b, equal

    var title: String {
        switch self {
        case .a: "A"
        case .b: "B"
        case .equal: "Одинаково"
        }
    }
}

struct ExperimentReport: Encodable {
    struct Sample: Encodable {
        let name: String
        let quality: ExperimentRunner.Quality
        let variantA: String?
        let variantB: String?
        let vote: ExperimentVote?
    }

    let schemaVersion = 2
    let id: UUID
    let manifest: ExperimentManifest
    let createdAt: Date
    let device: String
    let system: String
    let buildConfiguration: String
    let appVersion: String
    let lowPowerMode: Bool
    let thermalBefore: String
    let thermalAfter: String
    let warmupsPerVariant = ExperimentRunner.warmups
    let fp32: ExperimentRunner.Latency
    let int8: ExperimentRunner.Latency
    let totalMS: Double
    let trace: [ExperimentTrace]
    let samples: [Sample]
    let timingScope = "Synchronous ExecuTorch forward including output release; input preparation, telemetry and rendering outside inference timer"
    let memoryScope = "Process physical footprint sampled after each phase/call, with both models loaded; sampled maximum is not a per-model peak"
    let cpuTimeScope = "Process user+system CPU time across all threads; includes background application work"
    let percentileMethod = "p50 median; p95 nearest rank ceil(0.95*n); warmups excluded"

    init(_ result: ExperimentRunner.Result, votes: [String: ExperimentVote], revealed: Bool) {
        id = result.id
        manifest = result.manifest
        createdAt = result.createdAt
        device = result.device
        system = result.system
        buildConfiguration = result.buildConfiguration
        appVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "unknown"
        lowPowerMode = result.lowPowerMode
        thermalBefore = result.thermalBefore
        thermalAfter = result.thermalAfter
        fp32 = result.fp32
        int8 = result.int8
        totalMS = result.totalMS
        trace = result.trace
        samples = result.pairs.map {
            Sample(name: $0.name, quality: $0.quality,
                   variantA: revealed ? ($0.firstIsINT8 ? "int8" : "fp32") : nil,
                   variantB: revealed ? ($0.firstIsINT8 ? "fp32" : "int8") : nil,
                   vote: revealed ? votes[$0.id] : nil)
        }
    }
}

enum ExperimentArchive {
    static func directory() throws -> URL {
        try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                    appropriateFor: nil, create: true).appending(path: "Benchmarks", directoryHint: .isDirectory)
    }

    static func reports() throws -> [URL] {
        let root = try directory()
        guard FileManager.default.fileExists(atPath: root.path) else { return [] }
        return try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .map { $0.appending(path: "report.json") }
            .filter { FileManager.default.fileExists(atPath: $0.path) }
            .sorted { $0.path > $1.path }
    }

    static func save(_ result: ExperimentRunner.Result, votes: [String: ExperimentVote], revealed: Bool) throws -> URL {
        let stamp = ISO8601DateFormatter().string(from: result.createdAt).replacingOccurrences(of: ":", with: "-")
        let folder = try directory().appending(path: "\(stamp)-\(result.id.uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let reportURL = folder.appending(path: "report.json")
        let report = ExperimentReport(result, votes: votes, revealed: revealed)
        // JSON is saved before previews so completed measurements survive a preview write failure.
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
        for (index, pair) in result.pairs.enumerated() {
            let images = [("input", pair.input), ("A", pair.first), ("B", pair.second)]
            for (label, image) in images {
                let destination = folder.appending(path: "\(index)-\(label).png")
                if FileManager.default.fileExists(atPath: destination.path) { continue }
                guard let writer = CGImageDestinationCreateWithURL(destination as CFURL, UTType.png.identifier as CFString, 1, nil) else {
                    throw CocoaError(.fileWriteUnknown)
                }
                CGImageDestinationAddImage(writer, image, nil)
                guard CGImageDestinationFinalize(writer) else { throw CocoaError(.fileWriteUnknown) }
            }
        }
        return reportURL
    }
}

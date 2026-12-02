import CoreGraphics
import CryptoKit
import Darwin
import Dispatch
import ExecuTorch
import Foundation
import ImageIO

struct ExperimentManifest: Codable, Sendable {
    struct Model: Codable, Sendable {
        let bytes: Int
        let sha256: String
        let xnnpackConvolutions: Int
        let int8Convolutions: Int
    }

    let model: String
    let backend: String
    let inputSize: Int
    let checkpointSHA256: String
    let calibration: [String]
    let evaluation: [String]
    let inputSHA256: [String: String]?
    let fp32: Model
    let int8: Model
}

enum ExperimentError: LocalizedError {
    case missing(String), invalid(String)

    var errorDescription: String? {
        switch self {
        case .missing(let file): "В сборке нет \(file). Запусти stage_experiment.py и пересобери приложение."
        case .invalid(let description): description
        }
    }
}

actor ExperimentRunner {
    static let warmups = 5

    struct Latency: Codable, Sendable {
        let samplesMS: [Double]
        let p50MS: Double
        let p95MS: Double
        let meanMS: Double
        let minMS: Double
        let maxMS: Double

        init(_ samples: [Double]) {
            precondition(!samples.isEmpty)
            samplesMS = samples
            let sorted = samples.sorted()
            let count = sorted.count
            p50MS = (sorted[(count - 1) / 2] + sorted[count / 2]) / 2
            p95MS = sorted[Int(ceil(0.95 * Double(count))) - 1]
            meanMS = samples.reduce(0, +) / Double(count)
            minMS = sorted[0]
            maxMS = sorted[count - 1]
        }
    }

    struct Quality: Codable, Sendable {
        let mae255: Double
        let psnrDB: Double?
    }

    struct Pair: Identifiable, Sendable {
        let name: String
        let input: CGImage
        let fp32: CGImage
        let int8: CGImage
        let quality: Quality
        let firstIsINT8: Bool

        var id: String { name }
        var first: CGImage { firstIsINT8 ? int8 : fp32 }
        var second: CGImage { firstIsINT8 ? fp32 : int8 }
    }

    struct Result: Sendable {
        let manifest: ExperimentManifest
        let fp32: Latency
        let int8: Latency
        let pairs: [Pair]
        let device: String
        let system: String
        let thermalBefore: String
        let thermalAfter: String
        let createdAt: Date
        let id: UUID
        let trace: [ExperimentTrace]
        let lowPowerMode: Bool
        let buildConfiguration: String
        let totalMS: Double
    }

    func run(resources: URL, repeats: Int, progress: @Sendable (Int) async -> Void) async throws -> Result {
        print("RUN_QOS=\(enn_current_qos()) priority=\(Task.currentPriority.rawValue)")
        guard repeats >= 20 else { throw ExperimentError.invalid("Для p95 нужно не меньше 20 замеров.") }
        let manifest = try JSONDecoder().decode(ExperimentManifest.self, from: Self.read("experiment.json", in: resources))
        let size = manifest.inputSize
        guard (16...1024).contains(size), size.isMultiple(of: 4),
              !manifest.calibration.isEmpty, !manifest.evaluation.isEmpty,
              Set(manifest.evaluation).count == manifest.evaluation.count,
              Set(manifest.calibration).count == manifest.calibration.count,
              manifest.evaluation.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && !$0.contains("/") }),
              Set(manifest.evaluation).isDisjoint(with: manifest.calibration),
              manifest.fp32.xnnpackConvolutions > 0, manifest.fp32.int8Convolutions == 0,
              manifest.int8.int8Convolutions > 0,
              manifest.int8.xnnpackConvolutions >= manifest.int8.int8Convolutions else {
            throw ExperimentError.invalid("Манифест не подтверждает сравнимую пару FP32/INT8 и отдельные тестовые кадры.")
        }

        let started = DispatchTime.now().uptimeNanoseconds
        let createdAt = Date()
        let lowPowerMode = ProcessInfo.processInfo.isLowPowerModeEnabled
        let thermalBefore = ExperimentProfile.thermalState()
        var trace: [ExperimentTrace] = []
        await progress(0)
        try Task.checkCancellation()
        let (fp32, fp32Load) = try ExperimentProfile.measure("FP32 load", phase: "verify_and_load", variant: "fp32") {
            try Self.load("fp32.pte", evidence: manifest.fp32, in: resources)
        }
        trace.append(fp32Load)
        try Task.checkCancellation()
        let (int8, int8Load) = try ExperimentProfile.measure("INT8 load", phase: "verify_and_load", variant: "int8") {
            try Self.load("int8.pte", evidence: manifest.int8, in: resources)
        }
        trace.append(int8Load)
        let (inputs, preparation) = try ExperimentProfile.measure("Input preparation", phase: "prepare_inputs", variant: "shared") {
            try manifest.evaluation.map { name -> Tensor<Float> in
                let data = try Self.read("\(name).f32", in: resources)
                guard data.count == 3 * size * size * MemoryLayout<Float>.size else {
                    throw ExperimentError.invalid("Неожиданный размер тензора \(name).")
                }
                if let hashes = manifest.inputSHA256 {
                    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                    guard hashes[name] == digest else {
                        throw ExperimentError.invalid("Входной тензор \(name) отличается от зафиксированного набора.")
                    }
                }
                return Tensor<Float>(data: data, shape: [1, 3, size, size])
            }
        }
        trace.append(preparation)
        guard repeats >= inputs.count else {
            throw ExperimentError.invalid("Выбери не меньше \(inputs.count) замеров, чтобы проверить каждый кадр.")
        }
        for i in 0..<Self.warmups {
            let index = i % inputs.count
            trace.append(try forward(fp32, input: inputs[index], variant: "fp32", phase: "warmup",
                                     sample: manifest.evaluation[index], iteration: i, order: 0))
            trace.append(try forward(int8, input: inputs[index], variant: "int8", phase: "warmup",
                                     sample: manifest.evaluation[index], iteration: i, order: 1))
        }
        let fp32First = Bool.random()
        for i in 0..<repeats {
            let index = i % inputs.count
            let firstIsFP32 = (i / inputs.count + index).isMultiple(of: 2) == fp32First
            let variants = firstIsFP32 ? ["fp32", "int8"] : ["int8", "fp32"]
            for (order, variant) in variants.enumerated() {
                trace.append(try forward(variant == "fp32" ? fp32 : int8, input: inputs[index], variant: variant,
                                         phase: "inference", sample: manifest.evaluation[index], iteration: i, order: order))
            }
            await progress(i + 1)
        }
        let thermalAfter = ExperimentProfile.thermalState()
        let (pairs, evaluationTrace) = try ExperimentProfile.measure("Quality and rendering", phase: "quality_and_render", variant: "shared") {
            try zip(manifest.evaluation, inputs).map { name, input -> Pair in
                try Task.checkCancellation()
                let reference = try Self.rgbValues(fp32, input: input, size: size)
                let quantized = try Self.rgbValues(int8, input: input, size: size)
                let source = try Self.read("\(name).png", in: resources)
                guard let imageSource = CGImageSourceCreateWithData(source as CFData, nil),
                      let original = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
                    throw ExperimentError.invalid("Не удалось открыть исходник \(name).")
                }
                return Pair(name: name, input: original, fp32: try Self.image(reference, size: size),
                            int8: try Self.image(quantized, size: size), quality: quality(reference, quantized),
                            firstIsINT8: Bool.random())
            }
        }
        trace.append(evaluationTrace)
        let fp32Times = trace.filter { $0.phase == "inference" && $0.variant == "fp32" }.map(\.wallMS)
        let int8Times = trace.filter { $0.phase == "inference" && $0.variant == "int8" }.map(\.wallMS)
        #if DEBUG
        let configuration = "Debug"
        #else
        let configuration = "Release"
        #endif
        var machine = utsname()
        uname(&machine)
        let device = withUnsafeBytes(of: &machine.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
        return Result(manifest: manifest, fp32: Latency(fp32Times), int8: Latency(int8Times), pairs: pairs,
                      device: device, system: ProcessInfo.processInfo.operatingSystemVersionString,
                      thermalBefore: thermalBefore, thermalAfter: thermalAfter, createdAt: createdAt,
                      id: UUID(), trace: trace, lowPowerMode: lowPowerMode, buildConfiguration: configuration,
                      totalMS: Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000)
    }

    static func read(_ name: String, in resources: URL) throws -> Data {
        let url = resources.appending(path: name)
        guard FileManager.default.fileExists(atPath: url.path) else { throw ExperimentError.missing(name) }
        return try Data(contentsOf: url, options: .mappedIfSafe)
    }

    static func load(_ name: String, evidence: ExperimentManifest.Model, in resources: URL) throws -> Module {
        let data = try Self.read(name, in: resources)
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard data.count == evidence.bytes, hash == evidence.sha256 else {
            throw ExperimentError.invalid("Файл \(name) отличается от модели в манифесте.")
        }
        let module = Module(filePath: resources.appending(path: name).path)
        try module.load("forward")
        return module
    }

    private func forward(_ module: Module, input: Tensor<Float>, variant: String, phase: String,
                         sample: String, iteration: Int, order: Int) throws -> ExperimentTrace {
        try Task.checkCancellation()
        let name: StaticString = variant == "fp32" ? "FP32 forward" : "INT8 forward"
        let (_, trace) = try ExperimentProfile.measure(name, phase: phase, variant: variant,
                                                       sample: sample, iteration: iteration, orderInPair: order) {
            try autoreleasepool { _ = try module.forward(input) }
        }
        return trace
    }

    static func rgbValues(_ module: Module, input: Tensor<Float>, size: Int) throws -> [Float] {
        try rgbValues(Tensor<Float>(module.forward(input)), size: size)
    }

    static func rgbValues(_ output: Tensor<Float>, size: Int) throws -> [Float] {
        let values = output.scalars()
        guard output.shape == [1, 3, size, size], values.count == 3 * size * size,
              values.allSatisfy(\.isFinite) else { throw ExperimentError.invalid("Модель вернула некорректный RGB-тензор.") }
        return values.map { (min(1, max(-1, $0)) + 1) / 2 }
    }

    static func image(_ rgb: [Float], size: Int) throws -> CGImage {
        let count = size * size
        var rgba = [UInt8](repeating: 255, count: count * 4)
        for index in 0..<count {
            for channel in 0..<3 {
                rgba[4 * index + channel] = UInt8((rgb[channel * count + index] * 255).rounded())
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: provider,
                  decode: nil, shouldInterpolate: true, intent: .defaultIntent) else {
            throw ExperimentError.invalid("Не удалось создать изображение из выхода модели.")
        }
        return image
    }

    private func quality(_ reference: [Float], _ int8: [Float]) -> Quality {
        var absolute = 0.0
        var squared = 0.0
        for (a, b) in zip(reference, int8) {
            let difference = Double(a) - Double(b)
            absolute += abs(difference)
            squared += difference * difference
        }
        let count = Double(reference.count)
        return Quality(mae255: 255 * absolute / count, psnrDB: squared == 0 ? nil : -10 * log10(squared / count))
    }

}

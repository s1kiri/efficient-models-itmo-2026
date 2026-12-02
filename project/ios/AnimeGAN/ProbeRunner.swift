import CoreGraphics
import CryptoKit
import Dispatch
import ExecuTorch
import Foundation

enum PaprikaPrecision: String, CaseIterable, Sendable {
    case fp32, int8
    var title: String { rawValue.uppercased() }
}

actor ProbeRunner {
    static let benchmarkWarmups = 5
    static let benchmarkRuns = 10

    enum Input: Sendable {
        case preset(URL)
        case photo(CGImage)
    }

    struct Result: Sendable {
        let image: CGImage
        let loadMS: Double?
        let inferenceMS: Double
    }

    struct Benchmark: Sendable {
        let runs: Int
        let medianMS: Double
        let p90MS: Double
    }

    private var models: [PaprikaPrecision: Module] = [:]
    private var resourcePath: String?

    func run(resources: URL, precision: PaprikaPrecision, input: Input, variation: Variation) throws -> Result {
        let (module, tensor, size, loadMS) = try prepare(resources: resources, precision: precision, input: input, variation: variation)
        let started = DispatchTime.now().uptimeNanoseconds
        let output = try module.forward(tensor)
        let inferenceMS = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
        let rgb = try ExperimentRunner.rgbValues(Tensor<Float>(output), size: size)
        return Result(image: try ExperimentRunner.image(rgb, size: size), loadMS: loadMS, inferenceMS: inferenceMS)
    }

    func benchmark(resources: URL, precision: PaprikaPrecision, input: Input) throws -> Benchmark {
        let (module, tensor, _, _) = try prepare(resources: resources, precision: precision, input: input, variation: .original)
        for _ in 0..<Self.benchmarkWarmups {
            try Task.checkCancellation()
            try autoreleasepool { _ = try module.forward(tensor) }
        }
        var times: [Double] = []
        for _ in 0..<Self.benchmarkRuns {
            try Task.checkCancellation()
            let start = DispatchTime.now().uptimeNanoseconds
            try autoreleasepool { _ = try module.forward(tensor) }
            times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
        times.sort()
        let count = times.count
        return Benchmark(runs: count, medianMS: (times[(count - 1) / 2] + times[count / 2]) / 2,
                         p90MS: times[Int(ceil(0.9 * Double(count))) - 1])
    }

    private func prepare(resources: URL, precision: PaprikaPrecision, input: Input, variation: Variation) throws -> (Module, Tensor<Float>, Int, Double?) {
        let manifest = try JSONDecoder().decode(ExperimentManifest.self, from: ExperimentRunner.read("experiment.json", in: resources))
        guard manifest.model == "AnimeGANv2 Paprika", manifest.inputSize == 256 else {
            throw ExperimentError.invalid("Для стилизации нужна та же Paprika 256×256, что и в бенчмарке.")
        }
        if resourcePath != resources.path {
            models.removeAll()
            resourcePath = resources.path
        }
        let module: Module
        var loadMS: Double?
        if let cached = models[precision] {
            module = cached
        } else {
            let start = DispatchTime.now().uptimeNanoseconds
            module = try ExperimentRunner.load("\(precision.rawValue).pte", evidence: precision == .fp32 ? manifest.fp32 : manifest.int8, in: resources)
            loadMS = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
            models[precision] = module
        }
        let size = manifest.inputSize
        let tensor: Tensor<Float>
        switch input {
        case .preset(let url):
            if variation.mode == .original {
                let data = try ExperimentRunner.read(url.deletingPathExtension().lastPathComponent + ".f32", in: resources)
                guard data.count == 3 * size * size * MemoryLayout<Float>.size else {
                    throw ExperimentError.invalid("Некорректный размер входного тензора Paprika.")
                }
                if let hashes = manifest.inputSHA256 {
                    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                    guard hashes[url.deletingPathExtension().lastPathComponent] == digest else {
                        throw ExperimentError.invalid("Входной тензор отличается от набора бенчмарка.")
                    }
                }
                tensor = Tensor<Float>(data: data, shape: [1, 3, size, size])
            } else {
                tensor = try Self.photoTensor(ProbeFrame.image(at: url), size: size, variation: variation)
            }
        case .photo(let photo):
            tensor = try Self.photoTensor(photo, size: size, variation: variation)
        }
        return (module, tensor, size, loadMS)
    }

    private static func photoTensor(_ photo: CGImage, size: Int, variation: Variation) throws -> Tensor<Float> {
        let cropped = try ProbeFrame.Crop().image(from: photo)
        // Existing effects operate on BGRA; the model receives planar RGB float32 [-1, 1].
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        try pixels.withUnsafeMutableBytes { bytes in
            guard let context = CGContext(data: bytes.baseAddress, width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue) else {
                throw ProbeFrame.FrameError.invalidInput
            }
            let bounds = CGRect(x: 0, y: 0, width: size, height: size)
            context.setFillColor(CGColor(gray: 1, alpha: 1))
            context.fill(bounds)
            context.interpolationQuality = .high
            context.draw(cropped, in: bounds)
            variation.apply(to: bytes.baseAddress!.assumingMemoryBound(to: UInt8.self), width: size, height: size)
        }
        let count = size * size
        var values = [Float](repeating: 0, count: count * 3)
        for index in 0..<count {
            for channel in 0..<3 {
                values[channel * count + index] = Float(pixels[index * 4 + 2 - channel]) / 127.5 - 1
            }
        }
        return values.withUnsafeBytes { Tensor<Float>(data: Data($0), shape: [1, 3, size, size]) }
    }
}

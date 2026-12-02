import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum GenerationHistory {
    struct Entry: Identifiable, Sendable {
        let url: URL
        let createdAt: Date
        let variation: Variation
        let precision: PaprikaPrecision

        var id: String { url.lastPathComponent }
    }

    private static let directory = URL.applicationSupportDirectory.appending(path: "PaprikaHistory", directoryHint: .isDirectory)

    static func load(from folder: URL = directory) throws -> [Entry] {
        let legacy = URL.applicationSupportDirectory.appending(path: "HayaoHistory", directoryHint: .isDirectory)
        if FileManager.default.fileExists(atPath: legacy.path) {
            try FileManager.default.removeItem(at: legacy)
        }
        guard FileManager.default.fileExists(atPath: folder.path) else { return [] }
        let keys: Set<URLResourceKey> = [.creationDateKey, .contentModificationDateKey]
        return try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .compactMap { name -> Entry? in
                guard name.hasSuffix(".png") else { return nil }
                let url = folder.appending(path: name)
                let filename = url.deletingPathExtension().lastPathComponent
                guard let separator = filename.firstIndex(of: "_"),
                      let precision = PaprikaPrecision(rawValue: String(filename[..<separator])) else { return nil }
                let parts = filename[filename.index(after: separator)...].split(separator: "-", maxSplits: 5)
                guard parts.count >= 3, let mode = Variation.Mode(rawValue: String(parts[0])),
                      let percent = Double(parts[1]), (0...100).contains(percent),
                      let values = try? url.resourceValues(forKeys: keys),
                      let date = values.creationDate ?? values.contentModificationDate else { return nil }
                var variation = Variation(mode: mode, strength: percent / 100)
                if parts.count == 6, let palette = Variation.Palette(rawValue: String(parts[2])),
                   let shape = Variation.Shape(rawValue: String(parts[3])),
                   let distortion = Double(parts[4]), (0...100).contains(distortion) {
                    variation = Variation(mode: mode, strength: percent / 100, palette: palette,
                                          shape: shape, distortionStrength: distortion / 100)
                }
                return Entry(url: url, createdAt: date, variation: variation, precision: precision)
            }
            .sorted { $0.createdAt > $1.createdAt }
    }

    static func save(_ image: CGImage, variation: Variation, precision: PaprikaPrecision, to folder: URL = directory) throws -> Entry {
        let data = NSMutableData()
        guard let writer = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(writer, image, nil)
        guard CGImageDestinationFinalize(writer) else { throw CocoaError(.fileWriteUnknown) }

        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let percent = Int((variation.strength * 100).rounded())
        let distortion = Int((variation.distortionStrength * 100).rounded())
        let settings = [variation.mode.rawValue, String(percent), variation.palette.rawValue, variation.shape.rawValue, String(distortion)]
        let name = "\(precision.rawValue)_\(settings.joined(separator: "-"))-\(UUID().uuidString).png"
        let url = folder.appending(path: name)
        try (data as Data).write(to: url, options: .atomic)
        return Entry(url: url, createdAt: Date(), variation: variation, precision: precision)
    }
}

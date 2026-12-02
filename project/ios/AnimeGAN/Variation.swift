import Foundation

struct Variation: Sendable {
    enum Mode: String, CaseIterable, Sendable {
        case original, color, grotesque

        var title: String {
            switch self {
            case .original: "Оригинал"
            case .color: "Вариация"
            case .grotesque: "Гротеск"
            }
        }
    }

    enum Palette: String, CaseIterable, Sendable {
        case random, warm, cool, mint, neon, pastel

        var title: String {
            switch self {
            case .random: "Случайная"
            case .warm: "Тёплая"
            case .cool: "Холодная"
            case .mint: "Мятная"
            case .neon: "Неон"
            case .pastel: "Пастель"
            }
        }

        // Channel offsets in BGRA order, followed by the contrast multiplier.
        fileprivate var tone: (offsets: [Double], contrast: Double) {
            switch self {
            case .random, .warm: ([-25, 5, 35], 1.15)
            case .cool: ([35, -12, -22], 1.05)
            case .mint: ([2, 30, -23], 1.05)
            case .neon: ([32, -22, 21], 1.35)
            case .pastel: ([10, 14, 22], 0.75)
            }
        }
    }

    enum Shape: String, CaseIterable, Sendable {
        case random, bulge, pinch

        var title: String {
            switch self {
            case .random: "Случайная"
            case .bulge: "Раздуть"
            case .pinch: "Сжать"
            }
        }
    }

    static let original = Variation(mode: .original, strength: 0)

    let mode: Mode
    let strength: Double
    let palette: Palette
    let shape: Shape
    let distortionStrength: Double

    init(mode: Mode, strength: Double, palette: Palette = .random, shape: Shape = .random, distortionStrength: Double? = nil) {
        self.mode = mode
        self.strength = strength
        self.palette = palette
        self.shape = shape
        self.distortionStrength = mode == .grotesque ? (distortionStrength ?? strength) : 0
    }

    var title: String {
        guard mode != .original else { return mode.title }
        var label = "\(mode.title) · \(palette.title) \(Int((strength * 100).rounded()))%"
        if mode == .grotesque {
            label += " · \(shape.title) \(Int((distortionStrength * 100).rounded()))%"
        }
        return label
    }

    func apply(to pixels: UnsafeMutablePointer<UInt8>, width: Int, height: Int) {
        guard mode != .original else { return }
        if distortionStrength > 0 { distort(pixels, width: width, height: height) }
        guard strength > 0 else { return }

        let selected = palette == .random ? (Palette.allCases.filter { $0 != .random }.randomElement() ?? .warm) : palette
        let tone = selected.tone
        let jitter = palette == .random ? Double.random(in: -0.25...0.25) : 0
        let contrast = 1 + (tone.contrast - 1 + jitter) * strength
        let channelLUT = tone.offsets.map { offset in
            (0...255).map { level in
                UInt8(clamping: Int(((Double(level) - 128) * contrast + 128 + offset * strength).rounded()))
            }
        }
        for index in 0..<(width * height * 4) where index % 4 != 3 {
            pixels[index] = channelLUT[index % 4][Int(pixels[index])]
        }
    }

    private func distort(_ pixels: UnsafeMutablePointer<UInt8>, width: Int, height: Int) {
        let source = Array(UnsafeBufferPointer(start: pixels, count: width * height * 4))
        let centerX = Double(width - 1) * (shape == .random ? Double.random(in: 0.34...0.66) : 0.5)
        let centerY = Double(height - 1) * (shape == .random ? Double.random(in: 0.30...0.68) : 0.5)
        let radius = Double(min(width, height)) * 0.45
        let direction: Double
        switch shape {
        case .random: direction = Bool.random() ? -0.9 : 0.7
        case .bulge: direction = -0.9
        case .pinch: direction = 0.7
        }

        for y in 0..<height {
            for x in 0..<width {
                let dx = Double(x) - centerX
                let dy = Double(y) - centerY
                let falloff = 1 - (dx * dx + dy * dy) / (radius * radius)
                guard falloff > 0 else { continue }
                let scale = 1 + direction * distortionStrength * falloff * falloff
                let sampleX = min(Double(width - 1), max(0, centerX + dx * scale))
                let sampleY = min(Double(height - 1), max(0, centerY + dy * scale))
                let left = Int(sampleX), top = Int(sampleY)
                let right = min(left + 1, width - 1), bottom = min(top + 1, height - 1)
                let wx = sampleX - Double(left), wy = sampleY - Double(top)
                for channel in 0..<3 {
                    let topLeft = Double(source[(top * width + left) * 4 + channel])
                    let topRight = Double(source[(top * width + right) * 4 + channel])
                    let bottomLeft = Double(source[(bottom * width + left) * 4 + channel])
                    let bottomRight = Double(source[(bottom * width + right) * 4 + channel])
                    let firstRow = topLeft + (topRight - topLeft) * wx
                    let secondRow = bottomLeft + (bottomRight - bottomLeft) * wx
                    pixels[(y * width + x) * 4 + channel] = UInt8(clamping: Int((firstRow + (secondRow - firstRow) * wy).rounded()))
                }
            }
        }
    }
}

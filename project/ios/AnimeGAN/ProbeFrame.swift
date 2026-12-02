import CoreGraphics
import Foundation
import ImageIO

enum ProbeFrame {
    struct Crop {
        var center = CGPoint(x: 0.5, y: 0.5)
        var zoom = 1.0

        func rect(in size: CGSize, offset: CGSize = .zero) -> CGRect {
            let side = min(size.width, size.height) / CGFloat(zoom)
            let half = side / 2
            let x = min(size.width - half, max(half, size.width * center.x + offset.width))
            let y = min(size.height - half, max(half, size.height * center.y + offset.height))
            return CGRect(x: x - half, y: y - half, width: side, height: side)
        }

        mutating func move(by offset: CGSize, in size: CGSize) {
            let frame = rect(in: size, offset: offset)
            center = CGPoint(x: frame.midX / size.width, y: frame.midY / size.height)
        }

        func image(from photo: CGImage) throws -> CGImage {
            let frame = rect(in: CGSize(width: photo.width, height: photo.height))
            let side = max(1, Int(frame.width.rounded(.down)))
            let x = min(photo.width - side, max(0, Int((frame.midX - CGFloat(side) / 2).rounded())))
            let y = min(photo.height - side, max(0, Int((frame.midY - CGFloat(side) / 2).rounded())))
            guard let image = photo.cropping(to: CGRect(x: x, y: y, width: side, height: side)) else {
                throw FrameError.invalidInput
            }
            return image
        }
    }

    enum FrameError: LocalizedError {
        case invalidInput

        var errorDescription: String? {
            switch self {
            case .invalidInput: "Не удалось открыть или подготовить исходное фото."
            }
        }
    }

    private static let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    static func image(at url: URL) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw FrameError.invalidInput }
        return image
    }

    static func orientedPhoto(from data: Data) throws -> CGImage {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 3072
        ]
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let photo = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw FrameError.invalidInput
        }
        return photo
    }

}

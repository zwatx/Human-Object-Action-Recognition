// Extract current-frame hand regions from a fixed presentation-order crop plan.
import AVFoundation
import CoreImage
import Foundation

private struct Plan: Decodable {
    let frameCount: Int
    let stride: Int
    let fraction: Double
    let centers: [[[Double]?]]
}

private enum ExtractionError: Error {
    case usage
    case invalidPlan
    case unsupportedVideo
    case invalidTimeline(Int, Double)
    case missingImage(Int)
    case readerFailed
    case wrongFrameCount(actual: Int, expected: Int)
}

@main
struct SampleHandRegions {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count == 4 else { throw ExtractionError.usage }

        let video = URL(fileURLWithPath: arguments[1])
        let output = URL(fileURLWithPath: arguments[2], isDirectory: true)
        let planFile = URL(fileURLWithPath: arguments[3])
        let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: planFile))
        guard validate(plan) else { throw ExtractionError.invalidPlan }

        let asset = AVURLAsset(url: video)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard tracks.count == 1, let track = tracks.first else { throw ExtractionError.unsupportedVideo }
        let transform = try await track.load(.preferredTransform)
        let fps = try await track.load(.nominalFrameRate)
        guard transform == .identity, abs(fps - 30) < 0.01 else { throw ExtractionError.unsupportedVideo }

        let reader = try AVAssetReader(asset: asset)
        let frames = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ])
        frames.alwaysCopiesSampleData = false
        guard reader.canAdd(frames) else { throw ExtractionError.readerFailed }
        reader.add(frames)
        guard reader.startReading() else { throw reader.error ?? ExtractionError.readerFailed }

        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
        let context = CIContext()
        let color = CGColorSpace(name: CGColorSpace.sRGB)!
        var index = 0
        while let frame = frames.copyNextSampleBuffer() {
            try autoreleasepool {
                let seconds = frame.presentationTimeStamp.seconds
                guard seconds.isFinite, abs(seconds - Double(index) / 30) < 0.017 else {
                    throw ExtractionError.invalidTimeline(index, seconds)
                }
                guard index < plan.frameCount else {
                    throw ExtractionError.wrongFrameCount(actual: index + 1, expected: plan.frameCount)
                }
                guard index.isMultiple(of: plan.stride) else { return }
                let row = plan.centers[index / plan.stride]
                guard row.contains(where: { $0 != nil }) else { return }
                guard let buffer = frame.imageBuffer else { throw ExtractionError.missingImage(index) }
                let image = CIImage(cvPixelBuffer: buffer)
                for (slot, center) in row.enumerated() {
                    guard let center else { continue }
                    let region = crop(image, center: center, fraction: plan.fraction)
                    try context.writeJPEGRepresentation(
                        of: region, to: output.appending(path: "\(index)-\(slot).jpg"), colorSpace: color
                    )
                }
            }
            index += 1
        }
        guard reader.status == .completed else { throw reader.error ?? ExtractionError.readerFailed }
        guard index == plan.frameCount else {
            throw ExtractionError.wrongFrameCount(actual: index, expected: plan.frameCount)
        }
    }

    private static func validate(_ plan: Plan) -> Bool {
        guard (1...30000).contains(plan.frameCount), (1...300).contains(plan.stride),
              0 < plan.fraction, plan.fraction <= 1,
              plan.centers.count == (plan.frameCount - 1) / plan.stride + 1 else { return false }
        return plan.centers.allSatisfy { row in
            row.count == 4 && (row[0] == nil) == (row[1] == nil) && (row[2] == nil) == (row[3] == nil)
                && row.compactMap { $0 }.allSatisfy { point in
                    point.count == 2 && point.allSatisfy { (0...1).contains($0) }
                }
        }
    }

    private static func crop(_ image: CIImage, center: [Double], fraction: Double) -> CIImage {
        let extent = image.extent
        let size = (min(extent.width, extent.height) * fraction).rounded(.up)
        let x = (extent.minX + center[0] * extent.width - size / 2).rounded(.down)
        let y = (extent.minY + center[1] * extent.height - size / 2).rounded(.down)
        let rect = CGRect(x: x, y: y, width: size, height: size)
        let black = CIImage(color: .black).cropped(to: rect)
        return image.cropped(to: rect).composited(over: black)
            .transformed(by: CGAffineTransform(translationX: -rect.minX, y: -rect.minY))
            .transformed(by: CGAffineTransform(scaleX: 224 / size, y: 224 / size))
            .cropped(to: CGRect(x: 0, y: 0, width: 224, height: 224))
    }
}

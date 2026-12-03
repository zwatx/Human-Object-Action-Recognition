// Sample presentation-ordered RGB frames and attach Vision hand observations.
import AVFoundation
import CoreImage
import Foundation
import Vision

private struct Sample: Encodable {
    let frame: Int
    let seconds: Double
    let hands: [Hand]
}

private struct Hand: Encodable {
    let chirality: String
    let confidence: Float
    // Joint values are [x, y, confidence] in Vision's lower-left coordinates.
    let joints: [String: [Double]]

    init(_ observation: VNHumanHandPoseObservation) throws {
        switch observation.chirality {
        case .left: chirality = "left"
        case .right: chirality = "right"
        default: chirality = "unknown"
        }
        confidence = observation.confidence
        let points = try observation.recognizedPoints(.all)
        joints = Dictionary(uniqueKeysWithValues: points.map { name, point in
            (name.rawValue.rawValue, [point.x, point.y, Double(point.confidence)])
        })
    }
}

private enum ExtractionError: Error {
    case usage
    case unsupportedVideo
    case invalidTimeline(Int, Double)
    case missingImage(Int)
    case readerFailed
    case wrongFrameCount(actual: Int, expected: Int)
}

@main
struct SampleFront {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count == 6,
              let frameCount = Int(arguments[3]), frameCount > 0,
              let first = Int(arguments[4]), first >= 0, first < frameCount,
              let stride = Int(arguments[5]), stride > 0 else { throw ExtractionError.usage }

        let video = URL(fileURLWithPath: arguments[1])
        let output = URL(fileURLWithPath: arguments[2], isDirectory: true)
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
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        request.revision = VNDetectHumanHandPoseRequestRevision1

        var samples: [Sample] = []
        var index = 0
        while let buffer = frames.copyNextSampleBuffer() {
            try autoreleasepool {
                let seconds = buffer.presentationTimeStamp.seconds
                guard seconds.isFinite, abs(seconds - Double(index) / 30) < 0.017 else {
                    throw ExtractionError.invalidTimeline(index, seconds)
                }
                if index >= first, (index - first).isMultiple(of: stride) {
                    guard let pixels = buffer.imageBuffer else { throw ExtractionError.missingImage(index) }
                    let handler = VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up)
                    try handler.perform([request])
                    let hands = try (request.results ?? []).map(Hand.init)
                    samples.append(Sample(frame: index, seconds: seconds, hands: hands))
                    let image = CIImage(cvPixelBuffer: pixels)
                    let scale = 320 / image.extent.width
                    let thumbnail = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                    try context.writeJPEGRepresentation(
                        of: thumbnail, to: output.appending(path: "\(index).jpg"), colorSpace: color
                    )
                }
            }
            index += 1
        }
        guard reader.status == .completed else { throw reader.error ?? ExtractionError.readerFailed }
        guard index == frameCount else {
            throw ExtractionError.wrongFrameCount(actual: index, expected: frameCount)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(samples).write(to: output.appending(path: "samples.json"), options: .atomic)
    }
}

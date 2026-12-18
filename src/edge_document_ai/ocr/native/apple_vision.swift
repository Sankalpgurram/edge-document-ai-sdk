
import Foundation
import Vision

struct OCRRegion: Codable {
    let text: String
    let confidence: Float
    let bounding_box: [Double]
}

struct OCRResponse: Codable {
    let engine: String
    let full_text: String
    let regions: [OCRRegion]
    let language: String
    let processing_time_ms: Double
}

func performOCR(
    imagePath: String,
    recognitionLevel: String,
    language: String
) throws -> OCRResponse {
    let startTime = Date()

    let imageURL = URL(fileURLWithPath: imagePath)
    let request = VNRecognizeTextRequest()

    switch recognitionLevel {
    case "accurate":
        request.recognitionLevel = .accurate
    case "fast":
        request.recognitionLevel = .fast
    default:
        throw NSError(
            domain: "AppleVisionOCR",
            code: 1,
            userInfo: [
                NSLocalizedDescriptionKey: "Unsupported recognition level"
            ]
        )
    }

    request.recognitionLanguages = [language]
    request.usesLanguageCorrection = true

    let handler = VNImageRequestHandler(url: imageURL)
    try handler.perform([request])

    let observations = request.results ?? []

    let regions = observations.compactMap { observation -> OCRRegion? in
        guard let candidate = observation.topCandidates(1).first else {
            return nil
        }

        let box = observation.boundingBox

        return OCRRegion(
            text: candidate.string,
            confidence: candidate.confidence,
            bounding_box: [
                Double(box.origin.x),
                Double(1.0 - box.origin.y - box.height),
                Double(box.width),
                Double(box.height)
            ]
        )
    }

    let fullText = regions.map { $0.text }.joined(separator: "\n")
    let elapsed = Date().timeIntervalSince(startTime) * 1000

    return OCRResponse(
        engine: "apple_vision",
        full_text: fullText,
        regions: regions,
        language: language,
        processing_time_ms: elapsed
    )
}

do {
    guard CommandLine.arguments.count == 4 else {
        throw NSError(
            domain: "AppleVisionOCR",
            code: 2,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "Usage: apple_vision <image_path> <recognition_level> <language>"
            ]
        )
    }

    let response = try performOCR(
        imagePath: CommandLine.arguments[1],
        recognitionLevel: CommandLine.arguments[2],
        language: CommandLine.arguments[3]
    )

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]

    let data = try encoder.encode(response)
    print(String(data: data, encoding: .utf8)!)

} catch {
    fputs("OCR Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}

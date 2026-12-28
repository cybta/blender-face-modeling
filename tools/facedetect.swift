// Finds one face per image with Apple's Vision framework and prints JSON.
// Runs fully offline. Points are (x, y) in 0..1 with y pointing down.
import Foundation
import ImageIO
import Vision

func points(_ region: VNFaceLandmarkRegion2D?) -> [[Double]] {
    guard let region = region else { return [] }
    return region.pointsInImage(imageSize: CGSize(width: 1, height: 1)).map { [Double($0.x), 1 - Double($0.y)] }
}

var output: [[String: Any]] = []
for path in CommandLine.arguments.dropFirst() {
    var entry: [String: Any] = ["path": path]
    // read raw pixels, ignoring any EXIF rotation, to match what Blender shows
    if let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
       let image = CGImageSourceCreateImageAtIndex(source, 0, nil) {
        let request = VNDetectFaceLandmarksRequest()
        try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
        let faces = (request.results ?? []).sorted {
            $0.boundingBox.width * $0.boundingBox.height > $1.boundingBox.width * $1.boundingBox.height
        }
        if let face = faces.first, let marks = face.landmarks {
            entry["yaw"] = face.yaw?.doubleValue ?? 0
            entry["leftEye"] = points(marks.leftEye)
            entry["rightEye"] = points(marks.rightEye)
            entry["leftBrow"] = points(marks.leftEyebrow)
            entry["rightBrow"] = points(marks.rightEyebrow)
            entry["nose"] = points(marks.nose)
            entry["noseCrest"] = points(marks.noseCrest)
            entry["lips"] = points(marks.outerLips)
            entry["contour"] = points(marks.faceContour)
        }
    }
    output.append(entry)
}
FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: output))

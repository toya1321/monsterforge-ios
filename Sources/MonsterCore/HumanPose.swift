import Foundation
#if canImport(Vision) && canImport(CoreGraphics)
import Vision
import CoreGraphics

/// Apple's on-device body pose (Vision): joint name -> pixel position in `img`, with confidence.
/// Works on photos; on drawings it depends on how human the figure looks.
func detectHumanPose(_ img: RGBAImage) -> [String: (p: SIMD2<Float>, c: Float)]? {
    var px = img.px
    for i in 0..<(img.w * img.h) {   // on white, like a drawing on paper
        let a = Float(px[i * 4 + 3]) / 255
        for c in 0..<3 { px[i * 4 + c] = UInt8(Float(px[i * 4 + c]) * a + 255 * (1 - a)) }
        px[i * 4 + 3] = 255
    }
    guard let provider = CGDataProvider(data: Data(px) as CFData),
          let cg = CGImage(width: img.w, height: img.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: img.w * 4,
                           space: CGColorSpaceCreateDeviceRGB(),
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                           provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
    let req = VNDetectHumanBodyPoseRequest()
    do { try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req]) } catch { return nil }
    guard let obs = req.results?.first, let pts = try? obs.recognizedPoints(.all) else { return nil }
    var out: [String: (p: SIMD2<Float>, c: Float)] = [:]
    for (k, v) in pts where v.confidence > 0.1 {
        out[k.rawValue.rawValue] = (SIMD2(Float(v.location.x) * Float(img.w), Float(1 - v.location.y) * Float(img.h)), v.confidence)
    }
    return out
}

/// Face landmarks (Vision): eye / nose / mouth outlines in pixels, if a face is found.
func detectFaceLandmarks(_ img: RGBAImage) -> [String: [SIMD2<Float>]]? {
    var px = img.px
    for i in 0..<(img.w * img.h) {
        let a = Float(px[i * 4 + 3]) / 255
        for c in 0..<3 { px[i * 4 + c] = UInt8(Float(px[i * 4 + c]) * a + 255 * (1 - a)) }
        px[i * 4 + 3] = 255
    }
    guard let provider = CGDataProvider(data: Data(px) as CFData),
          let cg = CGImage(width: img.w, height: img.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: img.w * 4,
                           space: CGColorSpaceCreateDeviceRGB(),
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                           provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
    let req = VNDetectFaceLandmarksRequest()
    do { try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req]) } catch { return nil }
    guard let f = req.results?.first, let lm = f.landmarks else { return nil }
    let bb = f.boundingBox
    func conv(_ r: VNFaceLandmarkRegion2D?) -> [SIMD2<Float>] {
        guard let r else { return [] }
        return r.normalizedPoints.map { q in
            SIMD2(Float(bb.origin.x + q.x * bb.width) * Float(img.w), Float(1 - (bb.origin.y + q.y * bb.height)) * Float(img.h))
        }
    }
    return ["leftEye": conv(lm.leftEye), "rightEye": conv(lm.rightEye), "nose": conv(lm.nose),
            "outerLips": conv(lm.outerLips), "faceContour": conv(lm.faceContour),
            "box": [SIMD2(Float(bb.minX) * Float(img.w), Float(1 - bb.maxY) * Float(img.h)),
                    SIMD2(Float(bb.maxX) * Float(img.w), Float(1 - bb.minY) * Float(img.h))]]
}
#else
func detectHumanPose(_ img: RGBAImage) -> [String: (p: SIMD2<Float>, c: Float)]? { nil }
func detectFaceLandmarks(_ img: RGBAImage) -> [String: [SIMD2<Float>]]? { nil }
#endif

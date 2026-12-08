import Foundation

/// Compiled Core ML depth model (Depth Anything V2 small). Set by the app (bundled model) or the
/// CLI (MF_DEPTH_MODEL). nil = no AI depth; modelling falls back to silhouette inflation only.
public var MFDepthModelURL: URL?

#if canImport(CoreML) && canImport(Vision) && canImport(CoreGraphics)
import CoreGraphics
import CoreML
import CoreVideo
import Vision

private var cachedDepthModel: VNCoreMLModel?
private let depthLock = NSLock()

private func depthModel() -> VNCoreMLModel? {
    depthLock.lock(); defer { depthLock.unlock() }
    if let m = cachedDepthModel { return m }
    guard let url = MFDepthModelURL else { return nil }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .all
    guard let ml = try? MLModel(contentsOf: url, configuration: cfg), let vm = try? VNCoreMLModel(for: ml) else { return nil }
    cachedDepthModel = vm
    return vm
}

@inline(__always) private func halfToFloat(_ h: UInt16) -> Float {
    let sign = UInt32(h >> 15) << 31
    let exp = Int((h >> 10) & 0x1f), man = UInt32(h & 0x3ff)
    if exp == 0 {
        if man == 0 { return Float(bitPattern: sign) }
        return (sign != 0 ? -1 : 1) * Float(man) / 1024 * powf(2, -14)
    }
    if exp == 31 { return Float(bitPattern: sign | 0x7f80_0000 | (man << 13)) }
    return Float(bitPattern: sign | (UInt32(exp - 15 + 127) << 23) | (man << 13))
}

/// Relative depth for every pixel of `img` (larger = nearer the viewer), or nil without a model.
/// The picture is composited on mid grey first so transparent areas do not look like a wall.
func estimateDepth(_ img: RGBAImage) -> [Float]? {
    guard let model = depthModel() else { return nil }
    var px = img.px
    for i in 0..<(img.w * img.h) {
        let a = Float(px[i * 4 + 3]) / 255
        for c in 0..<3 { px[i * 4 + c] = UInt8(Float(px[i * 4 + c]) * a + 128 * (1 - a)) }
        px[i * 4 + 3] = 255
    }
    guard let provider = CGDataProvider(data: Data(px) as CFData),
          let cg = CGImage(width: img.w, height: img.h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: img.w * 4,
                           space: CGColorSpaceCreateDeviceRGB(),
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                           provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
    let req = VNCoreMLRequest(model: model)
    req.imageCropAndScaleOption = .scaleFill
    do { try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req]) } catch { return nil }
    // output: a single-channel image, or a multi-array
    var ow = 0, oh = 0
    var out: [Float] = []
    if let obs = req.results?.first as? VNPixelBufferObservation {
        let pb = obs.pixelBuffer
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        ow = CVPixelBufferGetWidth(pb); oh = CVPixelBufferGetHeight(pb)
        let row = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        out = [Float](repeating: 0, count: ow * oh)
        for y in 0..<oh {
            let r = base.advanced(by: y * row)
            for x in 0..<ow {
                switch fmt {
                case kCVPixelFormatType_OneComponent16Half: out[y * ow + x] = halfToFloat(r.load(fromByteOffset: x * 2, as: UInt16.self))
                case kCVPixelFormatType_OneComponent32Float: out[y * ow + x] = r.load(fromByteOffset: x * 4, as: Float.self)
                case kCVPixelFormatType_OneComponent16: out[y * ow + x] = Float(r.load(fromByteOffset: x * 2, as: UInt16.self))
                default: out[y * ow + x] = Float(r.load(fromByteOffset: x, as: UInt8.self))
                }
            }
        }
    } else if let obs = req.results?.first as? VNCoreMLFeatureValueObservation, let arr = obs.featureValue.multiArrayValue {
        let sh = arr.shape.map { $0.intValue }
        guard sh.count >= 2 else { return nil }
        oh = sh[sh.count - 2]; ow = sh[sh.count - 1]
        out = (0..<(ow * oh)).map { arr[$0].floatValue }
    } else {
        return nil
    }
    guard ow > 1, oh > 1 else { return nil }
    // resample to the picture (bilinear)
    var d = [Float](repeating: 0, count: img.w * img.h)
    for y in 0..<img.h {
        let sy = (Float(y) + 0.5) / Float(img.h) * Float(oh) - 0.5
        let y0 = min(max(Int(sy.rounded(.down)), 0), oh - 1), y1 = min(y0 + 1, oh - 1), fy = min(max(sy - Float(y0), 0), 1)
        for x in 0..<img.w {
            let sx = (Float(x) + 0.5) / Float(img.w) * Float(ow) - 0.5
            let x0 = min(max(Int(sx.rounded(.down)), 0), ow - 1), x1 = min(x0 + 1, ow - 1), fx = min(max(sx - Float(x0), 0), 1)
            let a = out[y0 * ow + x0] * (1 - fx) + out[y0 * ow + x1] * fx
            let b = out[y1 * ow + x0] * (1 - fx) + out[y1 * ow + x1] * fx
            d[y * img.w + x] = a * (1 - fy) + b * fy
        }
    }
    return d.allSatisfy { $0.isFinite } ? d : nil
}
#else
func estimateDepth(_ img: RGBAImage) -> [Float]? { nil }
#endif

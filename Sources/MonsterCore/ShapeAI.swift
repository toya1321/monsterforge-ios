import Foundation
#if canImport(COrt)
import COrt
#endif

/// Folder holding TripoSR (MIT licence, Tripo AI + Stability AI) exported to ONNX:
/// `triposr_encoder_int8.onnx` and `triposr_decoder.onnx`. When it is set and the files exist,
/// the generator asks TripoSR how thick the creature is behind every pixel of the picture and how
/// its body leans: the shape of the side that was never drawn.
public var MFShapeModelDir: URL?

public let MFShapeModelFiles = ["triposr_encoder_int8.onnx", "triposr_decoder.onnx"]
public let MFShapeModelBaseURL = "https://huggingface.co/fernandotonon/QtMeshEditor-triposr-onnx/resolve/main/"

public func shapeModelInstalled(_ dir: URL?) -> Bool {
    guard let d = dir else { return false }
    return MFShapeModelFiles.allSatisfy { FileManager.default.fileExists(atPath: d.appendingPathComponent($0).path) }
}

/// Front and back surface of the TripoSR shape for every pixel of the front picture, in pixels
/// (larger = nearer the viewer, both measured on the same axis). NaN where TripoSR saw nothing.
struct ShapePrior {
    var front: [Float]
    var back: [Float]
    var w: Int, h: Int
    var seconds: Double
}

#if canImport(COrt)
struct OrtError: Error { let msg: String }

/// Minimal wrapper over the ONNX Runtime C API (static library vendored in Vendor/ort).
final class OrtRunner {
    let api: OrtApi
    private var env: OpaquePointer?
    private var opts: OpaquePointer?
    private var mem: OpaquePointer?
    init() throws {
        guard let base = OrtGetApiBase(), let ap = base.pointee.GetApi(UInt32(ORT_API_VERSION)) else { throw OrtError(msg: "no api") }
        api = ap.pointee
        try ok(api.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "monsterforge", &env))
        try ok(api.CreateSessionOptions(&opts))
        try ok(api.SetIntraOpNumThreads(opts, Int32(max(1, min(ProcessInfo.processInfo.activeProcessorCount, 6)))))
        try ok(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem))
    }
    deinit {
        if let mem { api.ReleaseMemoryInfo(mem) }
        if let opts { api.ReleaseSessionOptions(opts) }
        if let env { api.ReleaseEnv(env) }
    }
    func ok(_ st: OpaquePointer?) throws {
        guard let st else { return }
        let msg = api.GetErrorMessage(st).map { String(cString: $0) } ?? "unknown"
        api.ReleaseStatus(st)
        throw OrtError(msg: msg)
    }
    func session(_ path: String) throws -> OpaquePointer {
        var s: OpaquePointer?
        try ok(api.CreateSession(env, path, opts, &s))
        return s!
    }
    func release(_ s: OpaquePointer) { api.ReleaseSession(s) }
    /// runs with float inputs; returns the float outputs, flattened
    func run(_ s: OpaquePointer, _ inputs: [(String, UnsafeMutableBufferPointer<Float>, [Int64])], outputs: [String]) throws -> [[Float]] {
        var vals: [OpaquePointer?] = []
        defer { for v in vals { if let v { api.ReleaseValue(v) } } }
        for (_, buf, shape) in inputs {
            var v: OpaquePointer?
            var sh = shape
            try ok(api.CreateTensorWithDataAsOrtValue(mem, buf.baseAddress, buf.count * 4, &sh, sh.count,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v))
            vals.append(v)
        }
        let inNames = inputs.map { strdup($0.0) }, outNames = outputs.map { strdup($0) }
        defer { inNames.forEach { free($0) }; outNames.forEach { free($0) } }
        var inC: [UnsafePointer<CChar>?] = inNames.map { UnsafePointer($0) }
        var outC: [UnsafePointer<CChar>?] = outNames.map { UnsafePointer($0) }
        var outV = [OpaquePointer?](repeating: nil, count: outputs.count)
        try ok(api.Run(s, nil, &inC, &vals, vals.count, &outC, outC.count, &outV))
        defer { for v in outV { if let v { api.ReleaseValue(v) } } }
        return try outV.map { v in
            var info: OpaquePointer?
            try ok(api.GetTensorTypeAndShape(v, &info))
            var n = 0
            try ok(api.GetTensorShapeElementCount(info, &n))
            api.ReleaseTensorTypeAndShapeInfo(info)
            var p: UnsafeMutableRawPointer?
            try ok(api.GetTensorMutableData(v, &p))
            guard let p else { return [] }
            return Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: Float.self), count: n))
        }
    }
}

func estimateShape(_ img: RGBAImage, mask: Mask) -> ShapePrior? {
    guard let dir = MFShapeModelDir, shapeModelInstalled(dir) else { return nil }
    let t0 = Date()
    let w = mask.w, h = mask.h
    var x0 = w, x1 = -1, y0 = h, y1 = -1
    for y in 0..<h { for x in 0..<w where mask.m[y * w + x] { x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y) } }
    guard x1 > x0 + 4, y1 > y0 + 4 else { return nil }
    let bw = Float(x1 - x0 + 1), bh = Float(y1 - y0 + 1)
    // TripoSR input: subject centred on grey, longest side 85% of a 512 square
    let side = max(bw, bh) / 0.85
    let ox = Float(x0) + bw / 2 - side / 2, oy = Float(y0) + bh / 2 - side / 2
    let N = 512
    var input = [Float](repeating: 0.5, count: 3 * N * N)
    for v in 0..<N {
        for u in 0..<N {
            let sx = ox + (Float(u) + 0.5) * side / Float(N) - 0.5, sy = oy + (Float(v) + 0.5) * side / Float(N) - 0.5
            let ix = Int(sx.rounded()), iy = Int(sy.rounded())
            guard ix >= 0, iy >= 0, ix < w, iy < h, mask.m[iy * w + ix] else { continue }
            let c: V3 = img.rgb(ix, iy)
            input[v * N + u] = c.x; input[N * N + v * N + u] = c.y; input[2 * N * N + v * N + u] = c.z
        }
    }
    do {
        let ort = try OrtRunner()
        var codes: [Float]
        do {
            let enc = try ort.session(dir.appendingPathComponent(MFShapeModelFiles[0]).path)
            defer { ort.release(enc) }   // the encoder (430 MB) is released right after
            codes = try input.withUnsafeMutableBufferPointer { buf in
                try ort.run(enc, [("image", buf, [1, 3, Int64(N), Int64(N)])], outputs: ["scene_codes"])[0]
            }
        }
        guard codes.count == 3 * 40 * 64 * 64 else { return nil }
        let dec = try ort.session(dir.appendingPathComponent(MFShapeModelFiles[1]).path)
        defer { ort.release(dec) }
        func density(_ pts: [Float]) throws -> [Float] {
            var res = [Float](); res.reserveCapacity(pts.count / 3)
            let chunk = 65536 * 3
            var i = 0
            while i < pts.count {
                let n = min(chunk, pts.count - i)
                var part = Array(pts[i..<(i + n)])
                let d = try codes.withUnsafeMutableBufferPointer { cb in
                    try part.withUnsafeMutableBufferPointer { pb in
                        try ort.run(dec, [("scene_codes", cb, [1, 3, 40, 64, 64]), ("points", pb, [1, Int64(n / 3), 3])],
                                    outputs: ["density"])[0]
                    }
                }
                res.append(contentsOf: d)
                i += n
            }
            return res
        }
        // 1. where is the shape? coarse occupancy, seen along the view axis (+x towards the viewer,
        //    y = picture right, z = up in TripoSR's scene)
        let r: Float = 0.87, G = 56
        var pts: [Float] = []; pts.reserveCapacity(G * G * G * 3)
        func g(_ i: Int, _ n: Int) -> Float { -r + 2 * r * (Float(i) + 0.5) / Float(n) }
        for i in 0..<G { for j in 0..<G { for k in 0..<G { pts.append(g(i, G)); pts.append(g(j, G)); pts.append(g(k, G)) } } }
        let dc = try density(pts)
        var ty0 = Int.max, ty1 = Int.min, tz0 = Int.max, tz1 = Int.min, tx0 = Int.max, tx1 = Int.min
        for i in 0..<G { for j in 0..<G { for k in 0..<G where dc[(i * G + j) * G + k] > 25 {
            ty0 = min(ty0, j); ty1 = max(ty1, j); tz0 = min(tz0, k); tz1 = max(tz1, k); tx0 = min(tx0, i); tx1 = max(tx1, i)
        } } }
        guard ty1 > ty0 + 2, tz1 > tz0 + 2 else { return nil }
        let Y0 = g(ty0, G) - r / Float(G), Y1 = g(ty1, G) + r / Float(G)
        let Z0 = g(tz0, G) - r / Float(G), Z1 = g(tz1, G) + r / Float(G)
        let X0 = max(-r, g(tx0, G) - 2 * r / Float(G)), X1 = min(r, g(tx1, G) + 2 * r / Float(G))
        // picture pixel -> scene (the picture's box is laid on the shape's box)
        let unitY = (Y1 - Y0) / bw, unitZ = (Z1 - Z0) / bh, unit = (unitY + unitZ) / 2
        // 2. along the view axis behind a grid of picture pixels: first and last occupied sample
        let step = max(1, Int(max(bw, bh) / 80)), D = 112
        let gx = stride(from: x0, through: x1, by: step).map { $0 }, gy = stride(from: y0, through: y1, by: step).map { $0 }
        pts = []; pts.reserveCapacity(gx.count * gy.count * D * 3)
        for py in gy { for px in gx {
            let yy = Y0 + (Float(px - x0) + 0.5) * unitY, zz = Z1 - (Float(py - y0) + 0.5) * unitZ
            for d in 0..<D { pts.append(X0 + (X1 - X0) * (Float(d) + 0.5) / Float(D)); pts.append(yy); pts.append(zz) }
        } }
        let dd = try density(pts)
        var cf = [Float](repeating: .nan, count: gx.count * gy.count), cb = cf
        for c in 0..<cf.count {
            var lo = -1, hi = -1
            for d in 0..<D where dd[c * D + d] > 25 { if lo < 0 { lo = d }; hi = d }
            if lo >= 0 {
                cf[c] = (X0 + (X1 - X0) * (Float(hi) + 1) / Float(D)) / unit
                cb[c] = (X0 + (X1 - X0) * Float(lo) / Float(D)) / unit
            }
        }
        // 3. back to every pixel (nearest grid cell that has a value)
        var front = [Float](repeating: .nan, count: w * h), back = front
        for y in 0..<h { for x in 0..<w where mask.m[y * w + x] {
            let cxI = min(max(Int((Float(x - x0) / Float(step)).rounded()), 0), gx.count - 1)
            let cyI = min(max(Int((Float(y - y0) / Float(step)).rounded()), 0), gy.count - 1)
            var best = -1, bd = Int.max
            for dy in -2...2 { for dx in -2...2 {
                let a = cxI + dx, b = cyI + dy
                guard a >= 0, b >= 0, a < gx.count, b < gy.count, !cf[b * gx.count + a].isNaN else { continue }
                let dist = dx * dx + dy * dy
                if dist < bd { bd = dist; best = b * gx.count + a }
            } }
            if best >= 0 { front[y * w + x] = cf[best]; back[y * w + x] = cb[best] }
        } }
        return ShapePrior(front: front, back: back, w: w, h: h, seconds: Date().timeIntervalSince(t0))
    } catch {
        if ProcessInfo.processInfo.environment["MF_DEBUG"] != nil { print("  shapeAI error \(error)") }
        return nil
    }
}
#else
func estimateShape(_ img: RGBAImage, mask: Mask) -> ShapePrior? { nil }
#endif

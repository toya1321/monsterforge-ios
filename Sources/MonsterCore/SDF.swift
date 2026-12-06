import Foundation
import simd

/// Colour slots (palette cells). Order matters: it is the palette layout.
enum Slot: Int, CaseIterable {
    case body = 0, belly, accent, dark, eye, pupil, glint, tooth, membrane, spot
    var name: String { ["body", "belly", "accent", "dark", "eye", "pupil", "glint", "tooth", "membrane", "spot"][rawValue] }
}

enum PrimOp: Int { case add = 0, sub = 1, hard = 2, paint = 3 }

enum PrimShape {
    case ellipsoid(c: V3, r: V3, rot: M3?)   // rot columns = local axes
    case cone(a: V3, b: V3, r1: Float, r2: Float)
    case box(c: V3, half: V3, rot: M3, rad: Float)
}

@inline(__always) func sdEllipsoid(_ q: V3, _ r: V3) -> Float {
    let k0 = simd_length(q / r)
    let k1 = simd_length(q / (r * r))
    return k0 * (k0 - 1) / max(k1, 1e-9)
}

@inline(__always) func sdRoundCone(_ p: V3, _ a: V3, _ b: V3, _ r1in: Float, _ r2in: Float) -> Float {
    let ba = b - a
    let l2 = simd_dot(ba, ba)
    if l2 < 1e-12 { return simd_length(p - a) - max(r1in, r2in) }
    let r1 = r1in
    var r2 = r2in
    var rr = r1 - r2
    let L = sqrt(l2)
    if abs(rr) >= L * 0.98 {
        rr = (rr < 0 ? -1 : 1) * L * 0.98
        r2 = r1 - rr
    }
    let a2 = l2 - rr * rr
    let il2 = 1 / l2
    let pa = p - a
    let y = simd_dot(pa, ba)
    let z = y - l2
    let w = pa * l2 - ba * y
    let x2 = simd_dot(w, w)
    let y2 = y * y * l2
    let z2 = z * z * l2
    let k = sgn(rr) * rr * rr * x2
    if sgn(z) * a2 * z2 > k { return sqrt(x2 + z2) * il2 - r2 }
    if sgn(y) * a2 * y2 < k { return sqrt(x2 + y2) * il2 - r1 }
    return (sqrt(max(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
}

@inline(__always) func sdRoundBox(_ p: V3, _ c: V3, _ half: V3, _ rot: M3, _ rad: Float) -> Float {
    let q = rot.transpose * (p - c)
    let d = simd_abs(q) - (half - V3(repeating: rad))
    let outside = simd_length(simd_max(d, V3(0, 0, 0)))
    return outside + min(max(d.x, max(d.y, d.z)), 0) - rad
}

@inline(__always) func smin(_ a: Float, _ b: Float, _ k: Float) -> Float {
    if k <= 1e-6 { return min(a, b) }
    let h = clamp01(0.5 + 0.5 * (b - a) / k)
    return b + (a - b) * h - k * h * (1 - h)
}

@inline(__always) func smax(_ a: Float, _ b: Float, _ k: Float) -> Float { -smin(-a, -b, k) }

final class Prim {
    var shape: PrimShape
    var bone: String?
    var slot: Slot
    var k: Float
    var op: PrimOp

    init(_ shape: PrimShape, bone: String?, slot: Slot = .body, k: Float = 0.04, op: PrimOp = .add) {
        self.shape = shape
        self.bone = bone
        self.slot = slot
        self.k = k
        self.op = op
    }

    @inline(__always) func eval(_ p: V3) -> Float {
        switch shape {
        case let .ellipsoid(c, r, rot):
            if let R = rot { return sdEllipsoid(R.transpose * (p - c), r) }
            return sdEllipsoid(p - c, r)
        case let .cone(a, b, r1, r2):
            return sdRoundCone(p, a, b, r1, r2)
        case let .box(c, half, rot, rad):
            return sdRoundBox(p, c, half, rot, rad)
        }
    }

    func bounds() -> (V3, V3) {
        switch shape {
        case let .ellipsoid(c, r, rot):
            let rr = rot == nil ? r : V3(repeating: max(r.x, max(r.y, r.z)))
            return (c - rr, c + rr)
        case let .cone(a, b, r1, r2):
            let m = V3(repeating: max(r1, r2))
            return (simd_min(a, b) - m, simd_max(a, b) + m)
        case let .box(c, half, rot, _):
            let A = M3(columns: (simd_abs(rot.columns.0), simd_abs(rot.columns.1), simd_abs(rot.columns.2)))
            let ext = A * half
            return (c - ext, c + ext)
        }
    }

    func scaled(_ s: Float) {
        switch shape {
        case let .ellipsoid(c, r, rot): shape = .ellipsoid(c: c * s, r: r * s, rot: rot)
        case let .cone(a, b, r1, r2): shape = .cone(a: a * s, b: b * s, r1: r1 * s, r2: r2 * s)
        case let .box(c, half, rot, rad): shape = .box(c: c * s, half: half * s, rot: rot, rad: rad * s)
        }
        k *= s
    }
}

/// geometry prims (no paint), ordered add -> sub -> hard
func geometryPrims(_ prims: [Prim]) -> [Prim] {
    prims.filter { $0.op != .paint }.enumerated()
        .sorted { ($0.element.op.rawValue, $0.offset) < ($1.element.op.rawValue, $1.offset) }
        .map { $0.element }
}

@inline(__always) func field(_ prims: [Prim], _ p: V3) -> Float {
    var d: Float = 1e3
    for pr in prims {
        let di = pr.eval(p)
        switch pr.op {
        case .add: d = smin(d, di, pr.k)
        case .hard: d = min(d, di)
        case .sub: d = smax(d, -di, pr.k)
        case .paint: break
        }
    }
    return d
}

@inline(__always) func gradient(_ prims: [Prim], _ p: V3, _ h: Float) -> V3 {
    let ex = V3(h, 0, 0), ey = V3(0, h, 0), ez = V3(0, 0, h)
    return V3(field(prims, p + ex) - field(prims, p - ex),
              field(prims, p + ey) - field(prims, p - ey),
              field(prims, p + ez) - field(prims, p - ez)) / (2 * h)
}

/// Grid evaluation touching only voxels inside each primitive's bounding box (+blend radius).
func fieldGrid(_ prims: [Prim], lo: V3, h: Float, n: (Int, Int, Int)) -> [Float] {
    let (nx, ny, nz) = n
    var d = [Float](repeating: 1e3, count: nx * ny * nz)
    for pr in prims where pr.op != .paint {
        let (a, b) = pr.bounds()
        let m = pr.k + 2 * h
        let i0 = max(0, Int(floor((a.x - m - lo.x) / h))), i1 = min(nx, Int(ceil((b.x + m - lo.x) / h)) + 1)
        let j0 = max(0, Int(floor((a.y - m - lo.y) / h))), j1 = min(ny, Int(ceil((b.y + m - lo.y) / h)) + 1)
        let k0 = max(0, Int(floor((a.z - m - lo.z) / h))), k1 = min(nz, Int(ceil((b.z + m - lo.z) / h)) + 1)
        if i0 >= i1 || j0 >= j1 || k0 >= k1 { continue }
        d.withUnsafeMutableBufferPointer { buf in
            for i in i0..<i1 {
                let x = lo.x + Float(i) * h
                for j in j0..<j1 {
                    let y = lo.y + Float(j) * h
                    let base = (i * ny + j) * nz
                    for k in k0..<k1 {
                        let di = pr.eval(V3(x, y, lo.z + Float(k) * h))
                        let idx = base + k
                        switch pr.op {
                        case .add: buf[idx] = smin(buf[idx], di, pr.k)
                        case .hard: buf[idx] = min(buf[idx], di)
                        case .sub: buf[idx] = smax(buf[idx], -di, pr.k)
                        case .paint: break
                        }
                    }
                }
            }
        }
    }
    return d
}

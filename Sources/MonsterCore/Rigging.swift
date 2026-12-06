import Foundation
import simd

/// Per-vertex colour slot: nearest geometry primitive, then paint regions over plain body.
func assignSlots(_ verts: [V3], _ prims: [Prim]) -> [Int] {
    let geo = prims.filter { $0.op != .paint }
    let paints = prims.filter { $0.op == .paint }
    return verts.map { v in
        var best = Float.infinity
        var slot = Slot.body
        for p in geo {
            let d = abs(p.eval(v))
            if d < best { best = d; slot = p.slot }
        }
        if slot == .body {
            for p in paints where p.eval(v) < 0 { slot = p.slot }
        }
        return slot.rawValue
    }
}

/// Skin weights from SDF ownership: each primitive belongs to a bone; soft falloff, 4 influences.
func skinWeights(_ verts: [V3], _ faces: [Tri], _ prims: [Prim], boneNames: [String], sigma: Float,
                 smooth: Int = 3) -> ([SIMD4<UInt16>], [SIMD4<Float>]) {
    let idx = Dictionary(uniqueKeysWithValues: boneNames.enumerated().map { ($1, $0) })
    let B = boneNames.count
    let nv = verts.count
    var W = [Float](repeating: 0, count: nv * B)
    let used = prims.filter { $0.op != .paint && $0.bone != nil }
    var D = [Float](repeating: 1e3, count: B)
    for i in 0..<nv {
        for j in 0..<B { D[j] = 1e3 }
        for p in used {
            var d = p.eval(verts[i])
            if p.op == .sub { d = abs(d) + sigma * 0.5 }
            let j = idx[p.bone!]!
            if d < D[j] { D[j] = d }
        }
        let m = D.min()!
        var s: Float = 0
        for j in 0..<B {
            let dd = D[j] - m
            let w: Float = dd > sigma * 8 ? 0 : exp(-dd / sigma)
            W[i * B + j] = w
            s += w
        }
        for j in 0..<B { W[i * B + j] /= max(s, 1e-9) }
    }
    let nb = neighbors(nv, faces)
    for _ in 0..<smooth {
        var out = W
        for i in 0..<nv where !nb[i].isEmpty {
            let inv = 1 / Float(nb[i].count)
            for j in 0..<B {
                var acc: Float = 0
                for n in nb[i] { acc += W[Int(n) * B + j] }
                out[i * B + j] = 0.5 * W[i * B + j] + 0.5 * acc * inv
            }
        }
        W = out
    }
    var joints = [SIMD4<UInt16>](repeating: .zero, count: nv)
    var weights = [SIMD4<Float>](repeating: .zero, count: nv)
    for i in 0..<nv {
        var order = Array(0..<B)
        order.sort { W[i * B + $0] > W[i * B + $1] }
        var jt = SIMD4<UInt16>(0, 0, 0, 0)
        var wt = SIMD4<Float>(0, 0, 0, 0)
        for k in 0..<min(4, B) {
            jt[k] = UInt16(order[k])
            let w = W[i * B + order[k]]
            wt[k] = w < 0.01 ? 0 : w
        }
        let s = wt.sum()
        weights[i] = s > 0 ? wt / s : SIMD4<Float>(1, 0, 0, 0)
        joints[i] = jt
    }
    return (joints, weights)
}

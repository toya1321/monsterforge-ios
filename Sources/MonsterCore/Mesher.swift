import Foundation
import simd

typealias Tri = SIMD3<Int32>

struct Mesh {
    var verts: [V3]
    var faces: [Tri]
    var normals: [V3]
    var cell: Float
}

private let CORNERS: [(Int, Int, Int)] = {
    var c: [(Int, Int, Int)] = []
    for x in 0...1 { for y in 0...1 { for z in 0...1 { c.append((x, y, z)) } } }
    return c
}()

private let EDGES: [(Int, Int)] = {
    var e: [(Int, Int)] = []
    for i in 0..<8 {
        for j in (i + 1)..<8 {
            let a = CORNERS[i], b = CORNERS[j]
            if abs(a.0 - b.0) + abs(a.1 - b.1) + abs(a.2 - b.2) == 1 { e.append((i, j)) }
        }
    }
    return e
}()

/// Naive Surface Nets: one vertex per surface cell, quads across sign-changing grid edges.
func surfaceNets(_ F: [Float], n: (Int, Int, Int), lo: V3, h: Float) -> ([V3], [Tri]) {
    let (nx, ny, nz) = n
    let cx = nx - 1, cy = ny - 1, cz = nz - 1
    @inline(__always) func gi(_ i: Int, _ j: Int, _ k: Int) -> Int { (i * ny + j) * nz + k }
    @inline(__always) func ci(_ i: Int, _ j: Int, _ k: Int) -> Int { (i * cy + j) * cz + k }
    var vid = [Int32](repeating: -1, count: cx * cy * cz)
    var verts: [V3] = []
    var cv = [Float](repeating: 0, count: 8)
    let cornerV = CORNERS.map { V3(Float($0.0), Float($0.1), Float($0.2)) }
    for i in 0..<cx {
        for j in 0..<cy {
            for k in 0..<cz {
                var neg = 0
                for (t, c) in CORNERS.enumerated() {
                    let v = F[gi(i + c.0, j + c.1, k + c.2)]
                    cv[t] = v
                    if v < 0 { neg += 1 }
                }
                if neg == 0 || neg == 8 { continue }
                var acc = V3(0, 0, 0)
                var cnt: Float = 0
                for (a, b) in EDGES {
                    let va = cv[a], vb = cv[b]
                    if (va < 0) != (vb < 0) {
                        let t = va / (va - vb)
                        acc += cornerV[a] + t * (cornerV[b] - cornerV[a])
                        cnt += 1
                    }
                }
                vid[ci(i, j, k)] = Int32(verts.count)
                verts.append(lo + (V3(Float(i), Float(j), Float(k)) + acc / cnt) * h)
            }
        }
    }
    var faces: [Tri] = []
    let dims = [nx, ny, nz]
    let offs = [(-1, -1), (0, -1), (0, 0), (-1, 0)]
    for ax in 0..<3 {
        let others = [0, 1, 2].filter { $0 != ax }
        let bAx = others[0], cAx = others[1]
        var p = [0, 0, 0]
        for a in 0..<(dims[ax] - 1) {
            p[ax] = a
            for b in 1...(dims[bAx] - 2) {
                p[bAx] = b
                for c in 1...(dims[cAx] - 2) {
                    p[cAx] = c
                    var q = p
                    q[ax] += 1
                    let lowInside = F[gi(p[0], p[1], p[2])] < 0
                    let highInside = F[gi(q[0], q[1], q[2])] < 0
                    if lowInside == highInside { continue }
                    var quad = [Int32](repeating: -1, count: 4)
                    var ok = true
                    for (t, o) in offs.enumerated() {
                        var cc = p
                        cc[bAx] += o.0
                        cc[cAx] += o.1
                        let v = vid[ci(cc[0], cc[1], cc[2])]
                        if v < 0 { ok = false; break }
                        quad[t] = v
                    }
                    if !ok { continue }
                    var flip = !lowInside
                    if ax == 1 { flip = !flip }
                    if flip { quad.reverse() }
                    let d02 = simd_distance(verts[Int(quad[0])], verts[Int(quad[2])])
                    let d13 = simd_distance(verts[Int(quad[1])], verts[Int(quad[3])])
                    if d02 <= d13 {
                        faces.append(Tri(quad[0], quad[1], quad[2]))
                        faces.append(Tri(quad[0], quad[2], quad[3]))
                    } else {
                        faces.append(Tri(quad[0], quad[1], quad[3]))
                        faces.append(Tri(quad[1], quad[2], quad[3]))
                    }
                }
            }
        }
    }
    return (verts, faces)
}

func compact(_ v: [V3], _ f: [Tri]) -> ([V3], [Tri]) {
    var keep: [Tri] = []
    keep.reserveCapacity(f.count)
    for t in f {
        if t.x == t.y || t.y == t.z || t.x == t.z { continue }
        let a = v[Int(t.x)], b = v[Int(t.y)], c = v[Int(t.z)]
        if simd_length(simd_cross(b - a, c - a)) <= 1e-12 { continue }
        keep.append(t)
    }
    var remap = [Int32](repeating: -1, count: v.count)
    var nv: [V3] = []
    var out: [Tri] = []
    out.reserveCapacity(keep.count)
    for t in keep {
        var r = Tri(0, 0, 0)
        for s in 0..<3 {
            let o = Int(t[s])
            if remap[o] < 0 { remap[o] = Int32(nv.count); nv.append(v[o]) }
            r[s] = remap[o]
        }
        out.append(r)
    }
    return (nv, out)
}

func neighbors(_ nv: Int, _ f: [Tri]) -> [[Int32]] {
    var sets = [Set<Int32>](repeating: [], count: nv)
    for t in f {
        sets[Int(t.x)].insert(t.y); sets[Int(t.x)].insert(t.z)
        sets[Int(t.y)].insert(t.x); sets[Int(t.y)].insert(t.z)
        sets[Int(t.z)].insert(t.x); sets[Int(t.z)].insert(t.y)
    }
    return sets.map { Array($0) }
}

func projectToSurface(_ prims: [Prim], _ v: inout [V3], _ h: Float, iters: Int = 2, maxStep: Float? = nil) {
    for i in 0..<v.count {
        let start = v[i]
        var p = start
        for _ in 0..<iters {
            let d = field(prims, p)
            let g = gradient(prims, p, h * 0.5)
            let gg = max(simd_dot(g, g), 1e-8)
            p -= (d / gg) * g
        }
        if let lim = maxStep {
            let dv = p - start
            let l = simd_length(dv)
            if l > lim { p = start + dv * (lim / l) }
        }
        v[i] = p
    }
}

func surfaceNormals(_ prims: [Prim], _ v: [V3], _ h: Float) -> [V3] {
    v.map { unit(gradient(prims, $0, h * 0.5)) }
}

func taubin(_ v: inout [V3], _ nb: [[Int32]], iters: Int) {
    func step(_ lam: Float) {
        var out = v
        for i in 0..<v.count where !nb[i].isEmpty {
            var s = V3(0, 0, 0)
            for j in nb[i] { s += v[Int(j)] }
            out[i] = v[i] + lam * (s / Float(nb[i].count) - v[i])
        }
        v = out
    }
    for _ in 0..<iters {
        step(0.5)
        step(-0.53)
    }
}

/// SDF -> closed triangle mesh. Voxel size relative to nominal monster size.
func meshSDF(_ allPrims: [Prim], resolution: Int, refSize: Float, smoothIters: Int = 4) -> Mesh {
    let prims = geometryPrims(allPrims)
    var lo = V3(repeating: 1e9), hi = V3(repeating: -1e9)
    for p in prims where p.op != .sub {
        let (a, b) = p.bounds()
        lo = simd_min(lo, a)
        hi = simd_max(hi, b)
    }
    let h = refSize / Float(resolution)
    lo -= V3(repeating: 3 * h)
    hi += V3(repeating: 3 * h)
    let n = (Int(ceil((hi.x - lo.x) / h)) + 1, Int(ceil((hi.y - lo.y) / h)) + 1, Int(ceil((hi.z - lo.z) / h)) + 1)
    let F = fieldGrid(prims, lo: lo, h: h, n: n)
    var (v, f) = surfaceNets(F, n: n, lo: lo, h: h)
    (v, f) = compact(v, f)
    let nb = neighbors(v.count, f)
    projectToSurface(prims, &v, h)
    taubin(&v, nb, iters: smoothIters)
    projectToSurface(prims, &v, h)
    let nrm = surfaceNormals(prims, v, h)
    fixOrientation(v, &f, nrm)
    return Mesh(verts: v, faces: f, normals: nrm, cell: h)
}

func fixOrientation(_ v: [V3], _ f: inout [Tri], _ nrm: [V3]) {
    // every face must agree with the analytic SDF gradient
    for (i, t) in f.enumerated() {
        let a = v[Int(t.x)], b = v[Int(t.y)], c = v[Int(t.z)]
        let fn = simd_cross(b - a, c - a)
        let vn = nrm[Int(t.x)] + nrm[Int(t.y)] + nrm[Int(t.z)]
        if simd_dot(fn, vn) < 0 { f[i] = Tri(t.x, t.z, t.y) }
    }
}

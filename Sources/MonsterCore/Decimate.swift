import Foundation
import simd

/// Quadric edge-collapse decimation (Garland-Heckbert) with link-condition and fold-over checks.
/// `labels`: per-vertex colour slot; edges between different labels are collapsed last.
func decimate(_ vIn: [V3], _ fIn: [Tri], target: Int, labels: [Int]? = nil,
              boundaryPenalty: Double = 50, minQuality: Double = 0) -> ([V3], [Tri]) {
    if fIn.count <= target { return (vIn, fIn) }
    var V = vIn.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) }
    var F = fIn.map { [Int($0.x), Int($0.y), Int($0.z)] }
    let nv = V.count
    var Q = [simd_double4x4](repeating: simd_double4x4(0), count: nv)
    for f in F {
        let a = V[f[0]], b = V[f[1]], c = V[f[2]]
        var n = simd_cross(b - a, c - a)
        let area = simd_length(n)
        if area < 1e-15 { continue }
        n /= area
        let p = SIMD4<Double>(n.x, n.y, n.z, -simd_dot(n, a))
        let K = simd_double4x4(columns: (p * p.x, p * p.y, p * p.z, p * p.w)) * area
        for i in f { Q[i] = Q[i] + K }
    }
    var alive = [Bool](repeating: true, count: F.count)
    var vfaces = [Set<Int>](repeating: [], count: nv)
    for (fi, f) in F.enumerated() { for v in f { vfaces[v].insert(fi) } }
    var ver = [Int](repeating: 0, count: nv)
    let lab = labels ?? [Int](repeating: 0, count: nv)

    func cost(_ a: Int, _ b: Int) -> (Double, SIMD3<Double>) {
        let Qs = Q[a] + Q[b]
        var best = Double.infinity
        var bx = V[a]
        for x in [V[a], V[b], (V[a] + V[b]) * 0.5] {
            let h = SIMD4<Double>(x.x, x.y, x.z, 1)
            let c = simd_dot(h, Qs * h)
            if c < best { best = c; bx = x }
        }
        // flat areas have zero quadric cost: prefer short edges there, so the plane is simplified
        // evenly instead of into one huge fan (slow, and slivers shade badly)
        best += 1e-10 * simd_length_squared(V[a] - V[b])
        if lab[a] != lab[b] { best = best * boundaryPenalty + 1e-3 }
        return (best, bx)
    }

    var heap = MinHeap()
    var seen = Set<Int>()
    for f in F {
        for i in 0..<3 {
            let a = min(f[i], f[(i + 1) % 3]), b = max(f[i], f[(i + 1) % 3])
            if seen.insert(a * nv + b).inserted {
                heap.push(HeapItem(cost: cost(a, b).0, a: a, b: b, va: 0, vb: 0))
            }
        }
    }

    func nbrs(_ v: Int) -> Set<Int> {
        var s = Set<Int>()
        for fi in vfaces[v] { for x in F[fi] { s.insert(x) } }
        s.remove(v)
        return s
    }

    var facesLeft = F.count
    while facesLeft > target, let it = heap.pop() {
        let a = it.a, b = it.b
        if ver[a] != it.va || ver[b] != it.vb || vfaces[a].isEmpty || vfaces[b].isEmpty { continue }
        let shared = vfaces[a].intersection(vfaces[b])
        if shared.count != 2 { continue }
        let na = nbrs(a), nb = nbrs(b)
        if !na.contains(b) || na.intersection(nb).count != 2 { continue }
        if na.union(nb).count - 2 > 12 { continue }  // keep valence bounded (no fans)
        let x = cost(a, b).1
        var ok = true
        outer: for v in [a, b] {
            for fi in vfaces[v].subtracting(shared) {
                let f = F[fi]
                var po = [V[f[0]], V[f[1]], V[f[2]]]
                let n0 = simd_cross(po[1] - po[0], po[2] - po[0])
                for k in 0..<3 where f[k] == a || f[k] == b { po[k] = x }
                let n1 = simd_cross(po[1] - po[0], po[2] - po[0])
                let l1 = simd_length(n1)
                if l1 < 1e-14 || simd_dot(n0, n1) < 0.3 * simd_length(n0) * l1 { ok = false; break outer }
                if minQuality > 0 {
                    // triangle shape (1 = equilateral). Long slivers make interpolated normals
                    // streaky, which shows as jagged toon-shading bands.
                    func quality(_ p: [SIMD3<Double>], _ n: SIMD3<Double>) -> Double {
                        let e = simd_length_squared(p[1] - p[0]) + simd_length_squared(p[2] - p[1]) + simd_length_squared(p[0] - p[2])
                        return e > 0 ? 2 * 1.7320508 * simd_length(n) / e : 0
                    }
                    let q1 = quality(po, n1)
                    if q1 < minQuality && q1 < quality([V[f[0]], V[f[1]], V[f[2]]], n0) { ok = false; break outer }
                }
            }
        }
        if !ok { continue }
        V[a] = x
        Q[a] = Q[a] + Q[b]
        for fi in shared {
            alive[fi] = false
            for v in F[fi] { vfaces[v].remove(fi) }
            facesLeft -= 1
        }
        for fi in vfaces[b] {
            for k in 0..<3 where F[fi][k] == b { F[fi][k] = a }
            vfaces[a].insert(fi)
        }
        vfaces[b] = []
        ver[a] += 1
        ver[b] += 1
        for n in nbrs(a) {
            let e0 = min(a, n), e1 = max(a, n)
            heap.push(HeapItem(cost: cost(e0, e1).0, a: e0, b: e1, va: ver[e0], vb: ver[e1]))
        }
    }
    var remap = [Int32](repeating: -1, count: nv)
    var outV: [V3] = []
    var outF: [Tri] = []
    for (fi, f) in F.enumerated() where alive[fi] {
        var t = Tri(0, 0, 0)
        for s in 0..<3 {
            if remap[f[s]] < 0 {
                remap[f[s]] = Int32(outV.count)
                let d = V[f[s]]
                outV.append(V3(Float(d.x), Float(d.y), Float(d.z)))
            }
            t[s] = remap[f[s]]
        }
        outF.append(t)
    }
    return (outV, outF)
}

struct HeapItem { var cost: Double; var a: Int; var b: Int; var va: Int; var vb: Int }

struct MinHeap {
    private var items: [HeapItem] = []

    mutating func push(_ x: HeapItem) {
        items.append(x)
        var i = items.count - 1
        while i > 0 {
            let p = (i - 1) / 2
            if items[p].cost <= items[i].cost { break }
            items.swapAt(p, i)
            i = p
        }
    }

    mutating func pop() -> HeapItem? {
        guard !items.isEmpty else { return nil }
        let top = items[0]
        let last = items.removeLast()
        if !items.isEmpty {
            items[0] = last
            var i = 0
            while true {
                let l = 2 * i + 1, r = l + 1
                var m = i
                if l < items.count && items[l].cost < items[m].cost { m = l }
                if r < items.count && items[r].cost < items[m].cost { m = r }
                if m == i { break }
                items.swapAt(m, i)
                i = m
            }
        }
        return top
    }
}

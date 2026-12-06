import Foundation
import simd

final class Bone {
    let name: String
    var head: V3
    var tail: V3
    let parent: String?
    let role: String
    let side: Float
    var meta: [String: Float]
    var tag: String = ""

    init(_ name: String, _ head: V3, _ tail: V3, _ parent: String?, _ role: String, side: Float = 0,
         meta: [String: Float] = [:], tag: String = "") {
        self.name = name
        self.head = head
        self.tail = tail
        self.parent = parent
        self.role = role
        self.side = side
        self.meta = meta
        self.tag = tag
    }
}

func onEllipsoid(_ c: V3, _ r: V3, _ d: V3) -> V3 {
    let u = unit(d)
    let t = 1 / simd_length(u / r)
    return c + u * t
}

/// Collects skeleton bones and SDF primitives (tagged with bone + colour slot).
final class Builder {
    static let minR: Float = 0.02
    let p: [String: Float]
    var rng: RNG
    var bones: [Bone] = []
    var index: [String: Int] = [:]
    var prims: [Prim] = []
    let k: Float

    init(_ params: [String: Float], seed: Int) {
        p = params
        rng = RNG(seed)
        k = 0.05 * (params["chubby"] ?? 1)
    }

    func g(_ key: String, _ d: Float = 0) -> Float { p[key] ?? d }

    @discardableResult
    func bone(_ name: String, _ head: V3, _ tail: V3, _ parent: String?, _ role: String, side: Float = 0,
              meta: [String: Float] = [:], tag: String = "") -> String {
        precondition(parent == nil || index[parent!] != nil, "parent missing: \(name)")
        index[name] = bones.count
        bones.append(Bone(name, head, tail, parent, role, side: side, meta: meta, tag: tag))
        return name
    }

    func cone(_ a: V3, _ b: V3, _ r1: Float, _ r2: Float, _ bone: String?, _ slot: Slot = .body,
              k kk: Float? = nil, op: PrimOp = .add) {
        prims.append(Prim(.cone(a: a, b: b, r1: max(r1, Builder.minR), r2: max(r2, Builder.minR)),
                          bone: bone, slot: slot, k: kk ?? k, op: op))
    }

    func ell(_ c: V3, _ r: V3, _ bone: String?, _ slot: Slot = .body, k kk: Float? = nil, op: PrimOp = .add,
             rot: M3? = nil) {
        let rr = simd_max(r, V3(repeating: Builder.minR * 0.8))
        prims.append(Prim(.ellipsoid(c: c, r: rr, rot: rot), bone: bone, slot: slot, k: kk ?? k, op: op))
    }

    func paint(_ c: V3, _ r: V3, _ slot: Slot, _ bone: String? = nil, rot: M3? = nil) {
        prims.append(Prim(.ellipsoid(c: c, r: r, rot: rot), bone: bone, slot: slot, k: 0, op: .paint))
    }

    func jit(_ amount: Float = 1) -> Float { 1 + rng.uniform(-1, 1) * 0.15 * g("asym") * amount }

    @discardableResult
    func chain(_ names: [String], _ pts: [V3], _ radii: [Float], _ parent: String?, _ role: String,
               side: Float = 0, slot: Slot = .body, k kk: Float? = nil, meta: [String: Float] = [:],
               tag: String = "") -> [String] {
        var par = parent
        var out: [String] = []
        for (i, nm) in names.enumerated() {
            var m = meta
            m["index"] = Float(i)
            m["count"] = Float(names.count)
            bone(nm, pts[i], pts[i + 1], par, role, side: side, meta: m, tag: tag)
            cone(pts[i], pts[i + 1], radii[i], radii[i + 1], nm, slot, k: kk)
            par = nm
            out.append(nm)
        }
        return out
    }

    // MARK: parts --------------------------------------------------------------------------
    @discardableResult
    func head(_ parent: String, base: V3, c: V3, size hs: Float, insect: Bool = false) -> String {
        let hb = bone("head", base, c + V3(0, hs * 0.9, 0), parent, "head")
        let sq = g("head_squash", 1)
        let R = V3(hs, hs * 0.92 * sq, hs * 0.95)
        ell(c, R, hb)
        let sn = g("snout_len")
        let jawPivot = c + V3(0, -hs * 0.35, hs * 0.05)
        var eyeFwd: Float = 1
        if sn > 0.05 {
            let sc = c + V3(0, -hs * 0.2, hs * (0.55 + 0.35 * sn))
            let sr = V3(hs * 0.55, hs * 0.42, hs * (0.35 + 0.35 * sn))
            ell(sc, sr, hb)
            let front = sc + V3(0, 0, sr.z)
            let jb = bone("jaw", jawPivot, front + V3(0, -hs * 0.25, 0), hb, "jaw")
            ell(sc + V3(0, -hs * 0.3, -hs * 0.05), sr * V3(0.85, 0.55, 0.95), jb)
            ell(sc + V3(0, -hs * 0.24, hs * 0.05), V3(sr.x * 1.02, hs * 0.025, sr.z * 0.9), hb, .dark,
                k: 0.006, op: .sub)
            let nose = front + V3(0, hs * 0.08, -hs * 0.03)
            for s: Float in [1, -1] {
                ell(nose + V3(s * hs * 0.13, 0, 0), V3(hs * 0.035, hs * 0.025, hs * 0.03), hb, .dark, k: 0.003, op: .sub)
            }
            if g("fangs") > 0.5 {
                for s: Float in [1, -1] {
                    let t = front + V3(s * hs * 0.22, -hs * 0.12, -hs * 0.12)
                    cone(t, t + V3(0, -hs * 0.28, hs * 0.02), hs * 0.07, 0, hb, .tooth, k: 0, op: .hard)
                }
            }
            eyeFwd = 0.55
        } else if !insect {
            let jb = bone("jaw", jawPivot, c + V3(0, -hs * 0.45, hs * 0.9), hb, "jaw")
            let mc = onEllipsoid(c, R, V3(0, -0.35, 1))
            ell(mc + V3(0, 0, -hs * 0.05), V3(hs * 0.28 * g("mouth_w", 1), hs * 0.09, hs * 0.2), jb, .dark,
                k: 0.02, op: .sub)
            if g("fangs") > 0.5 {
                for s: Float in [1, -1] {
                    let t = mc + V3(s * hs * 0.14, hs * 0.07, -hs * 0.06)
                    cone(t, t + V3(0, -hs * 0.18, hs * 0.03), hs * 0.05, 0, hb, .tooth, k: 0, op: .hard)
                }
            }
        } else {
            eyeFwd = 0.7
        }
        eyes(hb, c, R, insect: insect, fwd: eyeFwd)
        horns(hb, c, R)
        ears(hb, c, R)
        return hb
    }

    func eyes(_ hb: String, _ c: V3, _ R: V3, insect: Bool, fwd: Float) {
        let es = g("eye_size", 1), sp = g("eye_spacing", 1)
        for s: Float in [1, -1] {
            let j = jit()
            if insect {
                let d = V3(s * 0.75 * sp, 0.25, 0.65)
                let e = onEllipsoid(c, R, d)
                let er = R.x * 0.45 * es * j
                ell(e - unit(d) * er * 0.35, V3(er, er * 1.1, er), hb, .eye, k: 0, op: .hard)
                ell(e + unit(d) * er * 0.45 + V3(0, er * 0.25, 0), V3(repeating: er * 0.22), hb, .glint, k: 0, op: .hard)
                continue
            }
            let d = fwd >= 1 ? V3(s * 0.42 * sp, 0.18, 1) : V3(s * 0.5 * sp, 0.38, 0.72)
            let e = onEllipsoid(c, R, d)
            let er = R.x * 0.26 * es * j
            let n = unit(d)
            ell(e - n * er * 0.45, V3(er, er * 1.15, er * 0.8), hb, .eye, k: 0, op: .hard)
            let pc = e + n * er * 0.2
            ell(pc, V3(er * 0.55, er * 0.75, er * 0.45), hb, .pupil, k: 0, op: .hard)
            ell(pc + n * er * 0.35 + V3(s * er * 0.1, er * 0.3, 0), V3(repeating: er * 0.18), hb, .glint, k: 0, op: .hard)
        }
    }

    func horns(_ hb: String, _ c: V3, _ R: V3) {
        let n = Int(g("horn_count").rounded())
        let L = g("horn_len", 1) * R.y * 1.1
        let curve = g("horn_curve", 0.5)
        if n <= 0 || L <= 0 { return }
        var bases: [V3] = n == 1 ? [V3(0, 1, 0.25)] : [V3(0.55, 0.8, 0), V3(-0.55, 0.8, 0)]
        if n >= 3 { bases.append(V3(0, 0.6, 0.9)) }
        for b in bases {
            let root = onEllipsoid(c, R, b) - unit(b) * R.y * 0.15
            var d = unit(V3(b.x * 0.6, 1, n > 1 ? -0.2 : 0.3))
            var pts = [root]
            for _ in 0..<3 {
                d = unit(d + V3(sgn(b.x) * 0.15, -0.1 * curve, -0.45 * curve))
                pts.append(pts.last! + d * L / 3 * jit())
            }
            let rr: [Float] = [R.x * 0.2, R.x * 0.14, R.x * 0.08, 0]
            for i in 0..<3 { cone(pts[i], pts[i + 1], rr[i], rr[i + 1], hb, .accent, k: i > 0 ? 0.01 : 0.03) }
        }
    }

    func ears(_ hb: String, _ c: V3, _ R: V3) {
        let es = g("ear_size")
        if es <= 0.05 { return }
        for s: Float in [1, -1] {
            let d = V3(s * 0.8, 0.55, -0.1)
            let base = onEllipsoid(c, R, d) - unit(d) * R.x * 0.1
            let tip = base + unit(V3(s * 0.9, 0.9, -0.25)) * R.x * 0.9 * es * jit()
            cone(base, tip, R.x * 0.25 * min(es, 1.3), 0, hb, .body, k: 0.03)
            paint((base + tip) / 2 + V3(0, 0, R.x * 0.08), V3(R.x * 0.15, R.x * 0.3, R.x * 0.08), .belly, hb)
        }
    }

    func claws(_ bone: String, _ tip: V3, _ dir: V3, _ size: Float, count: Int = 3, spread: V3 = V3(1, 0, 0)) {
        if g("claws", 1) < 0.5 { return }
        for i in 0..<count {
            let o = (Float(i) - Float(count - 1) / 2) * size * 0.9
            let a = tip + spread * o
            cone(a, a + unit(dir) * size * 1.6, size * 0.45, 0, bone, .accent, k: 0.006)
        }
    }

    @discardableResult
    func tail(_ parent: String, start: V3, dir: V3, length: Float, thick: Float, segs: Int) -> [String] {
        if length <= 0.02 { return [] }
        var pts = [start]
        var d = unit(dir)
        let curl = g("tail_curl", 0.3)
        for i in 0..<segs {
            d = unit(d + V3(0, curl * 0.35, 0) * (Float(i) / Float(max(segs - 1, 1))) - V3(0, 0.08, 0))
            pts.append(pts.last! + d * length / Float(segs))
        }
        let radii = (0...segs).map { thick * (1 - 0.85 * Float($0) / Float(segs)) }
        let names = chain((1...segs).map { "tail_\($0)" }, pts, radii, parent, "tail")
        if g("tail_tip") >= 0.5 {
            ell(pts.last! + d * thick * 0.5, V3(thick * 1.1, thick * 0.35, thick * 1.2), names.last!, .accent, k: 0.02)
        }
        return names
    }

    func spike(_ pt: V3, _ up: V3, _ bone: String, _ size: Float) {
        cone(pt - up * size * 0.3, pt + unit(up) * size * 1.2, size * 0.45, 0, bone, .accent, k: 0.015)
    }

    func wing(_ parent: String, shoulder sh: V3, side s: Float, span: Float, chord: Float) {
        let elbow = sh + V3(s * span * 0.32, span * 0.34, -span * 0.08)
        let tip = elbow + V3(s * span * 0.5, span * 0.12, -span * 0.1)
        let sf = s > 0 ? "_L" : "_R"
        let w1 = bone("wing_1" + sf, sh, elbow, parent, "wing", side: s, meta: ["index": 0])
        let w2 = bone("wing_2" + sf, elbow, tip, w1, "wing", side: s, meta: ["index": 1])
        let t = max(chord * 0.07, 0.024)
        cone(sh, elbow, t * 1.5, t * 1.1, w1, .body, k: 0.03)
        cone(elbow, tip, t * 1.1, t * 0.7, w2, .body, k: 0.012)
        cone(tip, tip + unit(tip - elbow) * span * 0.1, t * 0.7, 0, w2, .accent, k: 0)
        let th = max(0.021, chord * 0.035)
        let back = V3(0, -0.35, -1)
        func frameAxes(_ a: V3, _ b: V3) -> (V3, V3, V3) {
            let u = unit(b - a)
            let bz = unit(back - u * simd_dot(back, u))
            return (u, simd_cross(u, bz), bz)
        }
        func lobe(_ a: V3, _ b: V3, _ bn: String, _ depth: Float, _ widen: Float) {
            let (u, n, bz) = frameAxes(a, b)
            let L = simd_distance(a, b)
            ell((a + b) / 2 + bz * depth * 0.5, V3(L * 0.55 * widen, th, depth * 0.55), bn, .membrane, k: 0.012,
                rot: M3(columns: (u, n, bz)))
        }
        lobe(sh + V3(0, -0.01, 0), elbow, w1, chord * 0.95, 1)
        lobe(elbow, tip, w2, chord * 0.85, 1.05)
        let bz2 = frameAxes(elbow, tip).2
        for f: Float in [0.3, 0.65] {
            let a = elbow + (tip - elbow) * (f - 0.2)
            cone(a, a + (tip - elbow) * 0.2 + bz2 * chord * (0.95 - f * 0.35), t * 0.75, t * 0.35, w2, .body, k: 0.008)
        }
        for (f, bn, a, b) in [(Float(0.5), w1, sh, elbow), (0.25, w2, elbow, tip), (0.75, w2, elbow, tip)] {
            let bz = frameAxes(a, b).2
            let q = a + (b - a) * f + bz * chord * (bn == w1 ? 1.0 : 0.95)
            ell(q, V3(chord * 0.22, chord * 0.22, chord * 0.2), bn, .membrane, k: 0.01, op: .sub)
        }
    }
}

import Foundation
import simd

// Auto-rigging for image-based monsters.
// The front silhouette is thinned to a skeleton; branches that leave the main body become limbs
// (legs that reach the ground, arms at the sides, ears/horns/tips on top, tentacles below).
// Each limb gets a bone chain; skin weights come from proxy shapes (body slices + limb cones)
// through the same SDF-ownership skinning the procedural monsters use.

enum LimbKind: String { case leg, arm, top, tentacle, wing, tail }

/// What the user told us in words. Keywords in Japanese or English; anything else is ignored.
struct RigHints {
    var wings = false, noWings = false
    var tentacles = false, noLegs = false, noArms = false, arms = false
    var quadruped = false, insect = false, biped = false
    var tail = false
    var text: String

    init(_ raw: String) {
        text = raw
        let t = raw.lowercased()
        func has(_ ws: [String]) -> Bool { ws.contains { t.contains($0) } }
        noWings = has(["翼なし", "翼が無", "翼がな", "羽なし", "羽がな", "no wing"])
        wings = !noWings && has(["翼", "羽", "はね", "ハネ", "つばさ", "wing", "コウモリ", "ドラゴン", "鳥"])
        tentacles = has(["触手", "しょくしゅ", "tentacle", "タコ", "イカ", "クラゲ"])
        noLegs = has(["脚なし", "足なし", "脚がな", "足がな", "no leg"])
        noArms = has(["腕なし", "手なし", "腕がな", "手がな", "no arm"])
        arms = !noArms && has(["腕", "手", "arm", "hand"])
        quadruped = has(["四足", "4本足", "４本足", "四本足", "四つ足", "4足", "quadruped", "獣"])
        insect = has(["六本足", "6本足", "６本足", "多足", "虫", "昆虫", "クモ", "蜘蛛", "insect", "spider"])
        biped = has(["二足", "2本足", "２本足", "二本足", "biped", "人型"])
        tail = has(["しっぽ", "尻尾", "尾", "tail"])
    }
    var isEmpty: Bool { text.trimmingCharacters(in: .whitespaces).isEmpty }
}

struct Limb {
    var path: [SIMD2<Float>]   // pixel coords, from inside the body to the tip
    var radius: [Float]        // half-width in pixels along the path
    var kind: LimbKind
    var rootIndex: Int         // index in `path` where the limb leaves the body
    var zOff: Float = 0        // depth offset (marked limbs on separate layers)
    var marked = false         // drawn by the user: never replaced
    var markIndex = -1
    var length: Float { Float(path.count - rootIndex) }
    var root: SIMD2<Float> { path[rootIndex] }
    var tip: SIMD2<Float> { path[path.count - 1] }
}

/// Zhang-Suen thinning: 1-pixel-wide skeleton that keeps the shape's connectivity.
func thinMask(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
    var img = m
    for y in 0..<h { img[y * w] = false; img[y * w + w - 1] = false }
    for x in 0..<w { img[x] = false; img[(h - 1) * w + x] = false }
    var changed = true
    var del = [Int]()
    while changed {
        changed = false
        for step in 0..<2 {
            del.removeAll(keepingCapacity: true)
            for y in 1..<(h - 1) {
                for x in 1..<(w - 1) where img[y * w + x] {
                    let p2 = img[(y - 1) * w + x], p3 = img[(y - 1) * w + x + 1], p4 = img[y * w + x + 1]
                    let p5 = img[(y + 1) * w + x + 1], p6 = img[(y + 1) * w + x], p7 = img[(y + 1) * w + x - 1]
                    let p8 = img[y * w + x - 1], p9 = img[(y - 1) * w + x - 1]
                    let nbr = [p2, p3, p4, p5, p6, p7, p8, p9]
                    let b = nbr.filter { $0 }.count
                    guard b >= 2 && b <= 6 else { continue }
                    var a = 0
                    for i in 0..<8 where !nbr[i] && nbr[(i + 1) % 8] { a += 1 }
                    guard a == 1 else { continue }
                    if step == 0 {
                        if p2 && p4 && p6 { continue }
                        if p4 && p6 && p8 { continue }
                    } else {
                        if p2 && p4 && p8 { continue }
                        if p2 && p6 && p8 { continue }
                    }
                    del.append(y * w + x)
                }
            }
            if !del.isEmpty { changed = true }
            for i in del { img[i] = false }
        }
    }
    return img
}

/// Finds limbs in the front view. `ground`: legs are recognised by reaching the floor.
func detectLimbs(_ v: PreparedView, hints: RigHints = RigHints("")) -> (limbs: [Limb], core: SIMD2<Float>, coreR: Float) {
    let w = v.mask.w, h = v.mask.h
    let sk = thinMask(v.mask.m, w, h)
    if let dir = ProcessInfo.processInfo.environment["MF_DEBUG_DIR"] {
        var bytes = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) { bytes[i] = sk[i] ? 255 : (v.mask.m[i] ? 100 : 0) }
        try? Data(bytes).write(to: URL(fileURLWithPath: dir).appendingPathComponent("skel_\(w)x\(h)_\(Int(v.heightPx)).u8"))
    }
    var best = -1
    var bestD: Float = -1
    for i in 0..<(w * h) where sk[i] && v.sdist[i] > bestD { bestD = v.sdist[i]; best = i }
    guard best >= 0 else { return ([], SIMD2(0, 0), 0) }
    let C = SIMD2<Float>(Float(best % w), Float(best / w))
    let Rb = bestD
    // BFS over the skeleton from the core
    var parent = [Int](repeating: -2, count: w * h)
    var q = [best]
    parent[best] = -1
    var head = 0
    var nbCount = [Int](repeating: 0, count: w * h)
    while head < q.count {
        let p = q[head]; head += 1
        let x = p % w, y = p / w
        for dy in -1...1 { for dx in -1...1 where dx != 0 || dy != 0 {
            let nx = x + dx, ny = y + dy
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
            let n = ny * w + nx
            guard sk[n] else { continue }
            nbCount[p] += 1
            if parent[n] == -2 { parent[n] = p; q.append(n) }
        } }
    }
    let H = v.heightPx
    func inBody(_ p: Int) -> Bool {
        let d = SIMD2<Float>(Float(p % w), Float(p / w)) - C
        return v.sdist[p] > 0.55 * Rb || simd_length(d) < Rb * 1.05
    }
    var cands: [Limb] = []
    for e in q where nbCount[e] == 1 && e != best {
        var path = [Int]()
        var c = e
        while c >= 0 { path.append(c); c = parent[c] }
        path.reverse()  // core -> tip
        guard let lastBody = path.lastIndex(where: inBody), lastBody < path.count - 1 else { continue }
        let limbPx = Array(path[(lastBody + 1)...])
        let rbar = limbPx.map { max(v.sdist[$0], 1) }.reduce(0, +) / Float(limbPx.count)
        // reach a little into the body so the first bone starts inside it
        let into = max(0, lastBody - Int(max(rbar, 2)))
        let pts = Array(path[into...])
        let limb = Limb(path: pts.map { SIMD2(Float($0 % w), Float($0 / w)) },
                        radius: pts.map { max(v.sdist[$0], 1) }, kind: .arm, rootIndex: lastBody - into)
        guard limb.length >= max(2.2 * rbar, 0.07 * H, 6) else { continue }
        cands.append(limb)
    }
    // longest first. A branch that shares its first stretch with an accepted limb (two tentacles
    // forking from one stem) keeps only its own part; tiny forks (fingers, split tips) are dropped.
    cands.sort { $0.length > $1.length }
    var used = Set<Int>()
    var limbs: [Limb] = []
    for var l in cands {
        let px = l.path.map { Int($0.y) * w + Int($0.x) }
        // first pixel after the root that nobody owns yet
        var k = l.rootIndex
        while k < px.count && used.contains(px[k]) { k += 1 }
        let own = px.count - k
        let rbar = l.radius[l.rootIndex...].reduce(0, +) / Float(l.path.count - l.rootIndex)
        guard own >= Int(max(2.2 * rbar, 0.07 * H, 6)) else { continue }
        if k > l.rootIndex {  // starts where it forks off
            let start = max(0, k - Int(max(rbar, 2)))
            l = Limb(path: Array(l.path[start...]), radius: Array(l.radius[start...]), kind: l.kind, rootIndex: k - start)
        }
        px[k...].forEach { used.insert($0) }
        limbs.append(l)
    }
    // classify
    let floorY = Float(v.y1)
    for i in limbs.indices {
        let r = limbs[i].root, t = limbs[i].tip, len = limbs[i].length
        // the skeleton ends about one radius short of the outline
        let rTip = limbs[i].radius[limbs[i].rootIndex...].reduce(0, +) / Float(limbs[i].path.count - limbs[i].rootIndex)
        let nearGround = t.y + rTip >= floorY - 0.08 * H
        let lateral = abs(r.x - C.x) > 0.5 * Rb && r.y < C.y + 0.5 * Rb
        let dx = t.x - r.x, dy = t.y - r.y
        let outward = (dx > 0) == (r.x > C.x) && abs(r.x - C.x) > 0.35 * Rb
        // wings spread out sideways (and usually up) from the upper body, wide and long
        let wingShape = outward && abs(dx) >= 0.8 * abs(dy) && dy <= 0.3 * len && len > 0.6 * Rb && r.y < C.y + 0.3 * Rb
        if nearGround && r.y > C.y && len < 0.65 * H {
            limbs[i].kind = .leg
        } else if wingShape && !hints.noWings {
            limbs[i].kind = .wing
        } else if r.y < C.y - 0.2 * Rb && dy < 0 {
            limbs[i].kind = .top        // ears, horns, a pointed tip
        } else if lateral {
            limbs[i].kind = .arm
        } else if r.y > C.y {
            limbs[i].kind = .tentacle   // hangs from the lower body
        } else {
            limbs[i].kind = .arm
        }
        // words from the user win over the shape guess
        if hints.wings && (limbs[i].kind == .arm || limbs[i].kind == .top) && outward && r.y < C.y + 0.3 * Rb
            && !(limbs[i].kind == .top && abs(dx) < 0.5 * abs(dy)) {
            limbs[i].kind = .wing
        }
        // told it has arms (and no wings): side limbs that looked like wings or ears are arms
        if hints.arms && !hints.wings && outward && (limbs[i].kind == .wing || (limbs[i].kind == .top && lateral || limbs[i].kind == .top && abs(dx) > 0.5 * abs(dy))) {
            limbs[i].kind = .arm
        }
        if hints.noArms && limbs[i].kind == .arm { limbs[i].kind = r.y > C.y ? .tentacle : .top }
        if hints.tentacles && r.y > C.y - 0.2 * Rb && (limbs[i].kind == .leg || limbs[i].kind == .arm) { limbs[i].kind = .tentacle }
        if hints.noLegs && limbs[i].kind == .leg { limbs[i].kind = .tentacle }
        if (hints.insect || hints.quadruped || hints.biped) && limbs[i].kind == .tentacle && nearGround { limbs[i].kind = .leg }
    }
    // if the user says it has wings but nothing looked like one, the highest side pair is
    if hints.wings && !limbs.contains(where: { $0.kind == .wing }) {
        let side = limbs.indices.filter { limbs[$0].kind != .leg && abs(limbs[$0].root.x - C.x) > 0.3 * Rb }
            .sorted { limbs[$0].root.y < limbs[$1].root.y }
        for i in side.prefix(2) { limbs[i].kind = .wing }
    }
    if ProcessInfo.processInfo.environment["MF_DEBUG"] != nil {
        print("  limbs C=\(C) Rb=\(Rb) floor=\(floorY) H=\(H) cands=\(cands.count)")
        for l in limbs { print("    \(l.kind) root=\(l.root) tip=\(l.tip) len=\(l.length)") }
    }
    let lower = limbs.indices.filter { limbs[$0].kind == .leg || limbs[$0].kind == .tentacle }
    let legCount = lower.filter { limbs[$0].kind == .leg }.count
    if hints.insect || hints.quadruped || hints.biped {
        // the user said it walks: keep its legs as legs
    } else if lower.count >= 3 {
        for i in lower { limbs[i].kind = .tentacle }       // many lower limbs: tentacles, not legs
    } else if legCount == 1 {
        for i in lower { limbs[i].kind = .tentacle }       // a single stump: let it sway
    }
    return (limbs, C, Rb)
}

/// Bones + proxy shapes for an image monster with limbs. Returns nil when no limb was found
/// (the blob rig is used then).
struct ImageRigResult {
    let bones: [Bone]
    let prims: [Prim]
    let animKind: BodyType
    let summary: String
    /// drawn part index -> its bone chain (root to tip), where along the stroke each bone starts,
    /// and the body bone it hangs from
    var chains: [Int: (bones: [String], fracs: [Float], parent: String)] = [:]
}

func buildImageRig(_ v: PreparedView, H: Float, s: Float, cx: Float, by1: Float, hints: RigHints,
                   marks: [(String, [SIMD2<Float>], [Float], Float)] = [],
                   zAt: (Float) -> Float, depthAt: (Float) -> Float) -> ImageRigResult? {
    var (limbs, C, Rb) = detectLimbs(v, hints: hints)
    // strokes the user drew (base -> tip) are parts for certain: they replace the guesses they cover
    let w = v.mask.w, h = v.mask.h
    func sd(_ p: SIMD2<Float>) -> Float {
        let x = min(max(Int(p.x.rounded()), 0), w - 1), y = min(max(Int(p.y.rounded()), 0), h - 1)
        return v.sdist[y * w + x]
    }
    for (mi, (kindName, raw, radii, zOff)) in marks.enumerated() {
        guard raw.count >= 2, let kind = LimbKind(rawValue: kindName) else { continue }
        // resample the stroke to ~1 px steps
        var pts: [SIMD2<Float>] = [raw[0]]
        for p in raw.dropFirst() where radii.isEmpty {  // tube strokes come already resampled
            let a = pts.last!, d = simd_distance(a, p)
            let n = max(Int(d), 1)
            for k in 1...n { pts.append(a + (p - a) * (Float(k) / Float(n))) }
        }
        if !radii.isEmpty { pts = raw }
        guard pts.count >= 4 else { continue }
        let radius = radii.count == pts.count ? radii : pts.map { max(sd($0), 1.5) }
        // drop detected (not drawn) limbs that run along this stroke
        limbs.removeAll { l in
            if l.marked { return false }
            let own = l.path[l.rootIndex...]
            let near = own.filter { q in pts.contains { simd_distance($0, q) < max(sd(q), 3) * 1.5 } }.count
            return Float(near) > 0.3 * Float(own.count)
        }
        var l = Limb(path: pts, radius: radius, kind: kind, rootIndex: 0)
        l.zOff = zOff
        l.marked = true
        l.markIndex = mi
        limbs.append(l)
    }
    guard !limbs.isEmpty else { return nil }
    func world(_ p: SIMD2<Float>) -> V3 { V3((p.x - cx) * s, (by1 - p.y) * s, zAt(p.y)) }
    func at(_ l: Limb, _ f: Float) -> (V3, Float) {
        // point at fraction f along the limb part (0 = root inside body, 1 = tip)
        let n = l.path.count - 1
        let fi = min(max(f, 0), 1) * Float(n)
        let i0 = Int(fi), i1 = min(i0 + 1, n), k = fi - Float(i0)
        let p = l.path[i0] * (1 - k) + l.path[i1] * k
        let r = l.radius[i0] * (1 - k) + l.radius[i1] * k
        return (world(p) + V3(0, 0, l.zOff), r * s)
    }
    let legs = limbs.filter { $0.kind == .leg }
    // walking style: two legs -> biped; told 4-legged -> quadruped (front pair visible);
    // three or more legs (or told insect) -> insect
    let animKind: BodyType
    if hints.quadruped && legs.count >= 3 { animKind = .quadruped }
    else if legs.count >= 3 || (hints.insect && legs.count >= 2) { animKind = .insect }
    else if legs.count == 2 && hints.quadruped { animKind = .quadruped }
    else if legs.count == 2 { animKind = .biped }
    else { animKind = .image }
    let legged = animKind != .image
    var bones: [Bone] = []
    var prims: [Prim] = []
    func bone(_ name: String, _ a: V3, _ b: V3, _ parent: String?, _ role: String, side: Float = 0,
              meta: [String: Float] = [:], tag: String = "") {
        bones.append(Bone(name, a, b, parent, role, side: side, meta: meta, tag: tag))
    }
    // body bones + body slice proxies (ellipsoids sized from the silhouette rows)
    let rows = (v.y0...v.y1)
    func rowExtent(_ py: Float) -> (Float, Float) {
        let y = min(max(Int(py.rounded()), v.y0), v.y1)
        var l = -1, r = -1
        for x in 0..<v.mask.w where v.mask.m[y * v.mask.w + x] { if l < 0 { l = x }; r = x }
        return l < 0 ? (cx, cx) : (Float(l), Float(r))
    }
    func slice(_ y0w: Float, _ y1w: Float, _ boneName: String) {
        // world heights -> pixel rows; core body only (exclude limbs by using the core width)
        let pyA = by1 - y0w / s, pyB = by1 - y1w / s
        let pyM = (pyA + pyB) / 2
        let (l, r) = rowExtent(pyM)
        let half = max(min((r - l) / 2, Rb * 1.3), Rb * 0.4) * s
        let c = V3(((l + r) / 2 - cx) * s, (y0w + y1w) / 2, zAt(pyM))
        let ry = max(abs(y1w - y0w) / 2, 0.02 * H) * 1.15
        prims.append(Prim(.ellipsoid(c: c, r: V3(half, ry, max(depthAt(pyM), 0.02 * H)), rot: nil), bone: boneName, k: 0.02))
    }
    _ = rows
    var bodyFor: (Float) -> String
    if legged {
        // hips at the hind legs (for four legs: the lower pair)
        let ys = legs.map { world($0.root).y }.sorted()
        let hind = animKind == .quadruped ? Array(ys.prefix(max(ys.count / 2, 1))) : ys
        let hipY = hind.reduce(0, +) / Float(hind.count)
        let y1 = hipY + (H - hipY) * 0.15, y2 = hipY + (H - hipY) * 0.45, y3 = hipY + (H - hipY) * 0.72
        bone("hips", V3(0, hipY, 0), V3(0, y1, 0), nil, "root")
        bone("spine", V3(0, y1, 0), V3(0, y2, 0), "hips", "spine")
        bone("chest", V3(0, y2, 0), V3(0, y3, 0), "spine", "chest")
        bone("head", V3(0, y3, 0), V3(0, H, 0), "chest", "head")
        slice(0, y1, "hips"); slice(y1, y2, "spine"); slice(y2, y3, "chest"); slice(y3, H, "head")
        bodyFor = { y in y < y1 ? "hips" : y < y2 ? "spine" : y < y3 ? "chest" : "head" }
    } else {
        bone("root", V3(0, 0, 0), V3(0, 0.15 * H, 0), nil, "root")
        bone("body", V3(0, 0, 0), V3(0, 0.5 * H, 0), "root", "body")
        bone("top", V3(0, 0.5 * H, 0), V3(0, H, 0), "body", "top")
        slice(0, 0.2 * H, "root"); slice(0.2 * H, 0.55 * H, "body"); slice(0.55 * H, H, "top")
        bodyFor = { y in y < 0.2 * H ? "root" : y < 0.55 * H ? "body" : "top" }
    }
    var counts: [LimbKind: Int] = [:]
    var chains: [Int: (bones: [String], fracs: [Float], parent: String)] = [:]
    var sideCounts: [String: Int] = [:]
    let coreX = (C.x - cx) * s
    for l in limbs {
        let n = counts[l.kind, default: 0]
        counts[l.kind] = n + 1
        let (rootW, _) = at(l, Float(l.rootIndex) / Float(max(l.path.count - 1, 1)))
        let side: Float = rootW.x >= coreX ? 1 : -1
        let sf = side > 0 ? "_L" : "_R"
        let par = bodyFor(rootW.y)
        let f0 = Float(l.rootIndex) / Float(max(l.path.count - 1, 1))
        func pt(_ f: Float) -> (V3, Float) { at(l, f0 + (1 - f0) * f) }
        func cone(_ a: (V3, Float), _ b: (V3, Float), _ boneName: String) {
            prims.append(Prim(.cone(a: a.0, b: b.0, r1: max(a.1, 0.01 * H), r2: max(b.1, 0.008 * H)), bone: boneName, k: 0.01))
        }
        let start = at(l, 0)  // inside the body
        switch l.kind {
        case .leg:
            let key = "leg" + sf
            let k = sideCounts[key, default: 0]
            sideCounts[key] = k + 1
            let nm = k == 0 ? sf : "\(sf)\(k + 1)"
            let knee = pt(0.5)
            let tip = pt(1)
            let footH = max(tip.1, 0.03 * H)
            let ankle = (V3(tip.0.x, max(footH, tip.0.y), tip.0.z), tip.1)
            let toe = ankle.0 + V3(0, -footH * 0.7, max(tip.1 * 1.6, 0.05 * H))
            let tag: String
            switch animKind {
            case .quadruped:
                let front = legs.count < 3 || world(l.root).y > legs.map { world($0.root).y }.sorted()[legs.count / 2 - 1] + 1e-4
                tag = (front ? "F" : "B") + (side > 0 ? "L" : "R")
            case .insect: tag = (side > 0 ? "L" : "R") + "\(k)"
            default: tag = side > 0 ? "L" : "R"
            }
            let meta: [String: Float] = ["index": 0, "count": 2, "pole_z": 1, "pair": Float(k)]
            bone("thigh" + nm, start.0, knee.0, par, "leg", side: side, meta: meta, tag: tag)
            bone("shin" + nm, knee.0, ankle.0, "thigh" + nm, "leg", side: side, meta: ["index": 1, "count": 2, "pole_z": 1], tag: tag)
            bone("foot" + nm, ankle.0, toe, "shin" + nm, "foot", side: side)
            if l.markIndex >= 0 { chains[l.markIndex] = (["thigh" + nm, "shin" + nm, "foot" + nm], [0, 0.5, 0.93, 1], par) }
            cone(start, knee, "thigh" + nm); cone(knee, ankle, "shin" + nm)
            cone(ankle, (toe, tip.1 * 0.8), "foot" + nm)
        case .arm:
            let key = "arm" + sf
            let k = sideCounts[key, default: 0]
            sideCounts[key] = k + 1
            let nm = k == 0 ? sf : "\(sf)\(k + 1)"
            let el = pt(0.5), wr = pt(0.85), tip = pt(1)
            bone("upper_arm" + nm, start.0, el.0, par, "arm", side: side, meta: ["index": 0, "count": 2])
            bone("forearm" + nm, el.0, wr.0, "upper_arm" + nm, "arm", side: side, meta: ["index": 1, "count": 2])
            bone("hand" + nm, wr.0, tip.0, "forearm" + nm, "hand", side: side)
            if l.markIndex >= 0 { chains[l.markIndex] = (["upper_arm" + nm, "forearm" + nm, "hand" + nm], [0, 0.5, 0.85, 1], par) }
            cone(start, el, "upper_arm" + nm); cone(el, wr, "forearm" + nm); cone(wr, tip, "hand" + nm)
        case .wing:
            let key = "wing" + sf
            let k = sideCounts[key, default: 0]
            sideCounts[key] = k + 1
            let nm = k == 0 ? sf : "\(sf)\(k + 1)"
            // shoulder (flap) -> elbow (fold) -> tip; membrane weights follow the nearest wing bone
            let mid = pt(0.45), tip = pt(1)
            bone("wing" + nm, start.0, mid.0, par, "wing", side: side, meta: ["index": 0, "count": 2])
            bone("wingtip" + nm, mid.0, tip.0, "wing" + nm, "wing", side: side, meta: ["index": 1, "count": 2])
            if l.markIndex >= 0 { chains[l.markIndex] = (["wing" + nm, "wingtip" + nm], [0, 0.45, 1], par) }
            cone(start, mid, "wing" + nm); cone(mid, tip, "wingtip" + nm)
        case .top, .tentacle, .tail:
            let role = l.kind == .top ? "antenna" : l.kind == .tail ? "tail" : "tentacle"
            let rbar = l.radius.reduce(0, +) / Float(l.radius.count)
            // long, thin limbs get more bones so they can curl smoothly
            let segs = l.kind == .tentacle ? min(max(Int((l.length / max(2.5 * rbar, 1)).rounded()), 3), 8)
                : l.kind == .tail ? min(max(Int((l.length / max(2.5 * rbar, 1)).rounded()), 3), 6)
                : min(max(Int((l.length / max(3 * rbar, 1)).rounded()), 2), 4)
            var prev = par
            var a = start
            var names: [String] = []
            for k in 0..<segs {
                let b = pt(Float(k + 1) / Float(segs))
                let name = "\(role)\(n)_\(k)"
                bone(name, a.0, b.0, prev, role, side: side, meta: ["index": Float(k), "count": Float(segs), "chain": Float(n)])
                names.append(name)
                cone(a, b, name)
                prev = name
                a = b
            }
            if l.markIndex >= 0 { chains[l.markIndex] = (names, (0...segs).map { Float($0) / Float(segs) }, par) }
        }
    }
    var summary = [LimbKind.leg, .arm, .wing, .tail, .top, .tentacle].compactMap { k -> String? in
        guard let c = counts[k], c > 0 else { return nil }
        return "\(["leg": "脚", "arm": "腕", "wing": "翼", "top": "頭の突起", "tentacle": "触手", "tail": "尻尾"][k.rawValue]!)\(c)"
    }.joined(separator: " ")
    if animKind == .quadruped { summary += " 四足歩行" } else if animKind == .insect { summary += " 多足歩行" }
    if hints.tail && counts[.tail] == nil { summary += " ※しっぽは画像に印を付けると入ります" }
    if hints.wings && counts[.wing] == nil { summary += " ※翼が見つかりません" }
    return ImageRigResult(bones: bones, prims: prims, animKind: animKind, summary: summary, chains: chains)
}

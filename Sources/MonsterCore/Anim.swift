import Foundation
import simd

let TAU: Float = 2 * .pi

func frameM(_ d: V3, _ pole: V3) -> M3 {
    let e1 = unit(d)
    var p = pole - simd_dot(pole, e1) * e1
    if simd_length(p) < 1e-6 {
        p = abs(e1.z) < 0.9 ? V3(0, 0, 1) : V3(0, 1, 0)
        p = p - simd_dot(p, e1) * e1
    }
    let e2 = unit(p)
    return M3(columns: (e1, e2, simd_cross(e1, e2)))
}

struct LegInfo {
    let upper: String, lower: String, foot: String
    let side: Float
    let pole: V3
    let front: Bool
    let pair: Int
    let ankle: V3
    let tag: String
    let L1: Float, L2: Float
    var walk: Float = 0
    var run: Float = 0
}

struct ArmInfo { let upper: String, lower: String, hand: String?, side: Float }

final class Rig {
    let kind: BodyType
    let bones: [Bone]
    let names: [String]
    let idx: [String: Int]
    let parent: [Int]
    let head: [V3]
    let restT: [V3]
    let root: String
    let H: Float
    let spine: [String]
    let neck: [String]
    let headb: String?
    let jaw: String?
    let tail: [String]
    let wingL: [String]
    let wingR: [String]
    let antenna: [Bone]
    let mandible: [Bone]
    var arms: [ArmInfo] = []
    /// tentacle chains (image monsters), each root -> tip
    var tentacles: [[String]] = []
    var legs: [LegInfo] = []
    var legLen: Float = 0.3

    init(_ bones: [Bone], kind: BodyType) {
        self.kind = kind
        self.bones = bones
        names = bones.map { $0.name }
        var ix: [String: Int] = [:]
        for (i, b) in bones.enumerated() { ix[b.name] = i }
        idx = ix
        parent = bones.map { $0.parent.flatMap { ix[$0] } ?? -1 }
        head = bones.map { $0.head }
        var rt: [V3] = []
        for (i, b) in bones.enumerated() {
            let p = bones.map { $0.parent.flatMap { ix[$0] } ?? -1 }[i]
            rt.append(p >= 0 ? b.head - bones[p].head : b.head)
        }
        restT = rt
        root = bones[0].name
        H = bones[0].head.y
        spine = bones.filter { $0.role == "spine" || $0.role == "chest" }.map { $0.name }
        neck = bones.filter { $0.role == "neck" }.map { $0.name }
        headb = ix["head"] != nil ? "head" : nil
        jaw = ix["jaw"] != nil ? "jaw" : nil
        tail = bones.filter { $0.role == "tail" }.map { $0.name }
        wingL = bones.filter { $0.role == "wing" && $0.side > 0 }.map { $0.name }
        wingR = bones.filter { $0.role == "wing" && $0.side < 0 }.map { $0.name }
        antenna = bones.filter { $0.role == "antenna" }
        mandible = bones.filter { $0.role == "mandible" }
        for b in bones where b.role == "arm" && b.meta["index"] == 0 {
            guard let fore = bones.first(where: { $0.parent == b.name }) else { continue }
            let hand = bones.first(where: { $0.parent == fore.name && $0.role == "hand" })
            arms.append(ArmInfo(upper: b.name, lower: fore.name, hand: hand?.name, side: b.side))
        }
        for b in bones where b.role == "leg" && b.meta["index"] == 0 {
            guard let low = bones.first(where: { $0.parent == b.name }),
                  let foot = bones.first(where: { $0.parent == low.name && $0.role == "foot" }) else { continue }
            let pole = V3(0, b.meta["pole_y"] ?? 0, b.meta["pole_z"] ?? (b.meta["pole_y"] != nil ? 0 : 1))
            var leg = LegInfo(upper: b.name, lower: low.name, foot: foot.name, side: b.side, pole: pole,
                              front: b.tag.hasPrefix("F"), pair: Int(b.meta["pair"] ?? 0), ankle: low.tail,
                              tag: b.tag, L1: simd_distance(b.tail, b.head), L2: simd_distance(low.tail, low.head))
            switch kind {
            case .biped:
                leg.walk = b.side > 0 ? 0 : 0.5
                leg.run = leg.walk
            case .insect:
                leg.walk = Float((leg.pair + (b.side > 0 ? 0 : 1)) % 2) * 0.5
                leg.run = leg.walk
            default:
                leg.walk = ["BL": 0, "FL": 0.25, "BR": 0.5, "FR": 0.75][b.tag] ?? 0
                leg.run = ["FL": 0, "BR": 0, "FR": 0.5, "BL": 0.5][b.tag] ?? 0
            }
            legs.append(leg)
        }
        if !legs.isEmpty { legLen = legs.map { $0.L1 + $0.L2 }.reduce(0, +) / Float(legs.count) }
        var chains: [Int: [Bone]] = [:]
        for b in bones where b.role == "tentacle" { chains[Int(b.meta["chain"] ?? 0), default: []].append(b) }
        tentacles = chains.keys.sorted().map { k in chains[k]!.sorted { ($0.meta["index"] ?? 0) < ($1.meta["index"] ?? 0) }.map(\.name) }
    }

    var winged: Bool { !wingL.isEmpty || !wingR.isEmpty }
    /// slime-like rig (root/body/top): squash & stretch animation set
    var blob: Bool { kind == .slime || kind == .image }
    /// an image body with arms but no legs (a long dress, a robe, a ghost): it stands upright
    /// and glides instead of squashing and hopping like a slime
    var upright: Bool { kind == .image && !arms.isEmpty }
}

final class Pose {
    let rig: Rig
    var rot: [String: V3] = [:]
    var scale: [String: V3] = [:]
    var rootT = V3(0, 0, 0)
    var feet: [String: V3] = [:]
    var footRot: [String: Float] = [:]

    init(_ rig: Rig) { self.rig = rig }

    func r(_ name: String?, _ x: Float = 0, _ y: Float = 0, _ z: Float = 0) {
        guard let n = name, rig.idx[n] != nil else { return }
        rot[n] = (rot[n] ?? V3(0, 0, 0)) + V3(x, y, z)
    }

    func chain(_ names: [String], _ x: Float = 0, _ y: Float = 0, _ z: Float = 0, wave: Float? = nil,
               u: Float = 0, lag: Float = 0.7) {
        let k = 1 / Float(max(names.count, 1))
        for (i, n) in names.enumerated() {
            if let w = wave {
                let s = sin(TAU * u * w - Float(i) * lag)
                r(n, x * k * s, y * k * s, z * k * s)
            } else {
                r(n, x * k, y * k, z * k)
            }
        }
    }

    func sc(_ name: String, _ s: V3) { scale[name] = s }
}

struct Solved {
    var t: [V3]
    var q: [simd_quatf]
    var s: [V3]
    var G: [M4]
}

func m4(_ R: M3, _ s: V3, _ t: V3) -> M4 {
    M4(columns: (SIMD4(R.columns.0 * s.x, 0), SIMD4(R.columns.1 * s.y, 0), SIMD4(R.columns.2 * s.z, 0), SIMD4(t, 1)))
}

func upper3(_ M: M4) -> M3 {
    M3(columns: (V3(M.columns.0.x, M.columns.0.y, M.columns.0.z), V3(M.columns.1.x, M.columns.1.y, M.columns.1.z),
                 V3(M.columns.2.x, M.columns.2.y, M.columns.2.z)))
}

func xform(_ M: M4, _ p: V3) -> V3 {
    let r = M * SIMD4(p, 1)
    return V3(r.x, r.y, r.z)
}

func solve(_ rig: Rig, _ pose: Pose) -> Solved {
    let nb = rig.names.count
    var G = [M4](repeating: matrix_identity_float4x4, count: nb)
    var t = rig.restT
    var Rl = [M3](repeating: matrix_identity_float3x3, count: nb)
    var sl = [V3](repeating: V3(1, 1, 1), count: nb)
    t[0] += pose.rootT
    var ik: [String: LegInfo] = [:]
    for leg in rig.legs where pose.feet[leg.upper] != nil { ik[leg.upper] = leg }
    var override: [String: M3] = [:]
    for i in 0..<nb {
        let n = rig.names[i]
        let p = rig.parent[i]
        let PG = p >= 0 ? G[p] : matrix_identity_float4x4
        var PR = upper3(PG)
        PR = M3(columns: (unit(PR.columns.0), unit(PR.columns.1), unit(PR.columns.2)))
        var R: M3
        if let o = override[n] {
            R = o
        } else if let leg = ik[n], let T = pose.feet[n] {
            let hip = xform(PG, t[i])
            let L1 = leg.L1, L2 = leg.L2
            let d = T - hip
            let dist = min(max(simd_length(d), abs(L1 - L2) + 1e-4), (L1 + L2) * 0.999)
            let u = unit(d)
            let a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
            let h = sqrt(max(L1 * L1 - a * a, 0))
            let poleW = PR * leg.pole
            var v = poleW - simd_dot(poleW, u) * u
            v = simd_length(v) > 1e-6 ? unit(v) : unit(simd_cross(u, V3(1, 0, 0)))
            let K = hip + u * a + v * h
            let T2 = hip + u * dist
            let ub = rig.bones[i]
            let lb = rig.bones[rig.idx[leg.lower]!]
            let Rug = frameM(K - hip, v) * frameM(ub.tail - ub.head, leg.pole).transpose
            let Rlg = frameM(T2 - K, v) * frameM(lb.tail - lb.head, leg.pole).transpose
            R = PR.transpose * Rug
            override[leg.lower] = Rug.transpose * Rlg
            override[leg.foot] = Rlg.transpose * rotX(pose.footRot[n] ?? 0)
        } else {
            R = euler(pose.rot[n] ?? V3(0, 0, 0))
        }
        if let e = pose.rot[n], override[n] != nil || ik[n] != nil { R = R * euler(e) }
        Rl[i] = R
        let s = pose.scale[n] ?? V3(1, 1, 1)
        sl[i] = s
        G[i] = PG * m4(R, s, t[i])
    }
    return Solved(t: t, q: Rl.map { simd_normalize(simd_quatf($0)) }, s: sl, G: G)
}

// MARK: - helpers -------------------------------------------------------------------------
private func gait(_ p: Pose, _ u: Float, run: Bool, stride: Float, lift: Float, duty: Float) {
    for leg in p.rig.legs {
        let ph = (u + (run ? leg.run : leg.walk)).truncatingRemainder(dividingBy: 1)
        var y: Float = 0, z: Float, pitch: Float = 0
        if ph < duty {
            z = stride * (0.5 - ph / duty)
        } else {
            let s = (ph - duty) / (1 - duty)
            z = stride * (-0.5 + smooth01(s))
            y = lift * sin(.pi * s)
            pitch = p.rig.kind == .insect ? 0 : 0.5 * sin(.pi * s)
        }
        p.feet[leg.upper] = leg.ankle + V3(0, y, z)
        p.footRot[leg.upper] = pitch
    }
}

private func plant(_ p: Pose, dy: Float = 0, dz: Float = 0, spread: Float = 0) {
    for leg in p.rig.legs { p.feet[leg.upper] = leg.ankle + V3(leg.side * spread, dy, dz) }
}

private func arms(_ p: Pose, _ x: Float = 0, _ y: Float = 0, _ z: Float = 0, _ elbow: Float = 0) {
    for a in p.rig.arms {
        p.r(a.upper, x, a.side * y, a.side * z)
        p.r(a.lower, elbow, 0, 0)
    }
}

private func wings(_ p: Pose, _ flap: Float = 0, _ fold: Float = 0, _ sweep: Float = 0) {
    for (s, ws) in [(Float(1), p.rig.wingL), (Float(-1), p.rig.wingR)] where !ws.isEmpty {
        p.r(ws[0], 0, s * sweep, s * flap)
        if ws.count > 1 { p.r(ws[1], 0, s * fold, s * flap * 0.6) }
    }
}

private func look(_ p: Pose, _ pitch: Float = 0, _ yaw: Float = 0, _ jaw: Float = 0) {
    p.chain(p.rig.neck, pitch * 0.5, yaw * 0.5)
    p.r(p.rig.headb, pitch * 0.5, yaw * 0.5)
    p.r(p.rig.jaw, jaw)
    for m in p.rig.mandible { p.r(m.name, 0, -m.side * jaw * 0.8, 0) }
}

private func tailWave(_ p: Pose, _ u: Float, _ amp: Float, _ freq: Float = 1, _ lift: Float = 0) {
    p.chain(p.rig.tail, 0, amp * Float(p.rig.tail.count) * 0.5, 0, wave: freq, u: u)
    p.chain(p.rig.tail, lift, 0, 0)
}

private func antenna(_ p: Pose, _ u: Float, _ amp: Float = 0.2, _ freq: Float = 1) {
    for a in p.rig.antenna {
        p.r(a.name, amp * sin(TAU * u * freq + a.side), 0, a.side * amp * 0.5 * sin(TAU * u * freq))
    }
}

/// lean(pitch, roll, yaw): bipeds bend the spine, others tilt the root
private func lean(_ p: Pose, _ pitch: Float = 0, _ roll: Float = 0, _ yaw: Float = 0) {
    if p.rig.kind == .biped { p.chain(p.rig.spine, pitch, yaw, roll) } else { p.r(p.rig.root, pitch, yaw, roll) }
}

private func squash(_ p: Pose, _ amt: Float) {
    if p.rig.upright {   // no rubbery squash: a gentle breath and sway
        p.r(p.rig.root, 0.15 * amt, 0, 0.1 * amt)
        return
    }
    let sy = 1 + amt
    let sxz = 1 / sqrt(max(sy, 0.2))
    p.sc(p.rig.root, V3(sxz, sy, sxz))
}

private func slimeHop(_ p: Pose, _ u: Float, _ height: Float, _ amt: Float, _ freq: Float = 1) {
    if p.rig.upright {
        // gliding step: small bob twice per cycle, hips sway side to side, slight forward lean
        let a = TAU * u * freq
        p.rootT.y = 0.25 * height * abs(sin(a))
        p.rootT.x = 0.02 * p.rig.H * sin(a)
        p.r(p.rig.root, 0.04 + 0.3 * amt * 0.1, 0.06 * sin(a), 0.05 * sin(a))
        return
    }
    let ph = (u * freq).truncatingRemainder(dividingBy: 1)
    let air = sin(.pi * clamp01((ph - 0.2) / 0.6))
    let land = env(ph, 0, 0.08, 0.12, 0.25) + env(ph, 0.75, 0.88, 0.95, 1)
    p.rootT.y = height * air
    squash(p, amt * air * 0.6 - amt * land)
    p.r("top", -0.25 * air + 0.2 * land)
}

// MARK: - clips --------------------------------------------------------------------------
private func cIdle(_ p: Pose, _ u: Float) {
    let rig = p.rig, b = sin(TAU * u)
    if rig.blob {
        squash(p, 0.05 * b)
        p.r("top", 0.04 * sin(TAU * u - 0.6), 0, 0.03 * cos(TAU * u))
        return
    }
    p.rootT.y = -0.01 * rig.H * (1 - b)
    plant(p)
    p.chain(rig.spine, 0.03 * b)
    look(p, -0.04 * b, 0.05 * sin(TAU * u * 0.5))
    tailWave(p, u, 0.25)
    wings(p, 0.08 * b, 0.05)
    antenna(p, u, 0.15)
    arms(p, 0.05 * b, 0, 0, -0.1)
}

private func cWalk(_ p: Pose, _ u: Float) {
    let rig = p.rig
    if rig.blob { slimeHop(p, u, 0.08, 0.2); return }
    let L = rig.legLen
    let stride: Float = (rig.kind == .biped ? 0.45 : rig.kind == .insect ? 0.35 : 0.5) * L
    gait(p, u, run: false, stride: stride, lift: 0.18 * L, duty: rig.kind == .insect ? 0.5 : 0.6)
    p.rootT.y = -0.03 * L * cos(TAU * u * 2) - 0.03 * L
    lean(p, 0.04, 0.03 * sin(TAU * u), 0.06 * sin(TAU * u))
    for a in rig.arms {
        p.r(a.upper, 0.45 * sin(TAU * u + (a.side > 0 ? 0 : .pi)))
        p.r(a.lower, -0.25)
    }
    look(p, 0.03 * cos(TAU * u * 2), -0.05 * sin(TAU * u))
    tailWave(p, u, 0.35)
    wings(p, 0.05 * sin(TAU * u * 2), 0.1)
    antenna(p, u, 0.2, 2)
}

private func cRun(_ p: Pose, _ u: Float) {
    let rig = p.rig
    if rig.blob { slimeHop(p, u, 0.16, 0.35, 2); return }
    let L = rig.legLen
    gait(p, u, run: true, stride: 0.8 * L, lift: 0.32 * L, duty: 0.4)
    p.rootT.y = 0.05 * L * abs(sin(TAU * u)) - 0.06 * L
    lean(p, rig.kind == .biped ? 0.2 : 0.04 * sin(TAU * u * 2))
    for a in rig.arms {
        p.r(a.upper, 0.8 * sin(TAU * u + (a.side > 0 ? 0 : .pi)))
        p.r(a.lower, -0.9)
    }
    look(p, -0.1)
    tailWave(p, u, 0.3, 2, 0.15)
    wings(p, 0.15 * sin(TAU * u * 2), 0.3, -0.2)
    antenna(p, u, 0.3, 2)
}

private func cJump(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let crouch = env(u, 0, 0.18, 0.22, 0.3) + env(u, 0.78, 0.84, 0.9, 1) * 0.8
    let air = sin(.pi * clamp01((u - 0.28) / 0.5))
    if rig.blob {
        p.rootT.y = 0.45 * air
        squash(p, 0.35 * air * (1 - air) * 2 + 0.2 * air - 0.3 * crouch)
        p.r("top", -0.3 * air + 0.3 * crouch)
        return
    }
    let H = rig.H
    p.rootT.y = -0.25 * H * crouch + 0.7 * H * air
    plant(p, dy: max(p.rootT.y, 0) - 0.15 * H * air)
    lean(p, 0.15 * crouch - 0.1 * air)
    arms(p, -1.2 * air, 0, 0.6 * air, -0.4)
    look(p, 0.15 * crouch - 0.2 * air)
    tailWave(p, u, 0.2, 1, 0.4 * air)
    wings(p, 0.8 * air - 0.3 * crouch, 0.2)
    for leg in rig.legs { p.footRot[leg.upper] = 0.5 * air }
}

private func cFly(_ p: Pose, _ u: Float) {
    let rig = p.rig, b = sin(TAU * u)
    if rig.blob {
        p.rootT.y = 0.25 + 0.05 * b
        squash(p, 0.06 * b)
        p.r("top", 0.15 * sin(TAU * u - 1), 0, 0.1 * cos(TAU * u))
        return
    }
    let H = rig.H
    if rig.winged {
        p.rootT.y = H - 0.08 * H * b
        wings(p, 0.9 * sin(TAU * u + 0.5), 0.35 * sin(TAU * u - 0.6))
        lean(p, 0.15)
    } else {
        p.rootT.y = 0.4 * H + 0.05 * H * b
    }
    for leg in rig.legs {
        let fwd = leg.front || rig.kind == .biped
        p.r(leg.upper, fwd ? -0.7 : 0.8)
        p.r(leg.lower, fwd ? 1.0 : -1.0)
        if rig.kind == .insect { p.r(leg.upper, 0, 0, leg.side * 0.4) }
    }
    arms(p, 0.2 * b, 0, 0.3, -0.3)
    tailWave(p, u, 0.3, 1, 0.1)
    look(p, -0.05)
    antenna(p, u, 0.3)
}

private func cAttack(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let wind = env(u, 0, 0.3, 0.35, 0.45), hit = env(u, 0.35, 0.45, 0.6, 0.9)
    if rig.blob {
        p.rootT.z = -0.05 * wind + 0.22 * hit
        squash(p, 0.2 * wind - 0.2 * hit)
        p.r("top", -0.4 * wind + 0.6 * hit)
        return
    }
    p.rootT.z = (-0.05 * wind + 0.15 * hit) * rig.H
    plant(p)
    lean(p, -0.2 * wind + 0.3 * hit, 0, -0.3 * wind + 0.4 * hit)
    arms(p, -1.6 * wind + 0.4 * hit, 0, 0.5 * wind, -0.6 * wind)
    look(p, -0.2 * wind + 0.2 * hit, 0, 0.4 * hit)
    tailWave(p, u, 0.2, 1, 0.3 * wind)
    wings(p, 0.6 * wind - 0.2 * hit)
    for m in rig.mandible { p.r(m.name, 0, m.side * (0.5 * wind - 0.4 * hit), 0) }
}

private func cBite(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let wind = env(u, 0, 0.3, 0.35, 0.42), snap = env(u, 0.35, 0.42, 0.55, 0.9)
    let jaw = 0.7 * env(u, 0.05, 0.32, 0.38, 0.45)
    if rig.blob {
        p.rootT.z = 0.2 * snap
        squash(p, 0.25 * wind - 0.15 * snap)
        p.r("top", 0.4 * snap)
        return
    }
    p.rootT.z = (-0.03 * wind + 0.12 * snap) * rig.H
    plant(p)
    lean(p, -0.15 * wind + 0.25 * snap)
    look(p, -0.35 * wind + 0.45 * snap, 0, jaw)
    arms(p, -0.3 * snap, 0, 0.2, -0.3)
    tailWave(p, u, 0.2, 1, 0.2 * wind)
}

private func cClaw(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let wind = env(u, 0, 0.3, 0.33, 0.4), swipe = env(u, 0.33, 0.43, 0.55, 0.9)
    if rig.blob {
        p.r("top", 0, 0, 0.6 * wind - 0.9 * swipe)
        squash(p, 0.1 * wind)
        p.rootT.z = 0.1 * swipe
        return
    }
    plant(p)
    if let a = rig.arms.first(where: { $0.side < 0 }) {
        p.r(a.upper, -1.8 * wind + 0.6 * swipe, -0.6 * wind + 0.55 * swipe, -0.8 * wind)
        p.r(a.lower, -0.8 * wind + 0.2 * swipe)
        lean(p, 0.2 * swipe, 0, 0.4 * wind - 0.6 * swipe)
    } else {
        if let leg = rig.legs.first(where: { $0.side < 0 && ($0.front || $0.pair == 0) }) {
            p.feet[leg.upper] = leg.ankle + V3(0, 0.5 * rig.legLen * wind + 0.15 * swipe * rig.legLen,
                                              0.35 * rig.legLen * swipe)
        }
        lean(p, -0.15 * wind + 0.15 * swipe)
        p.rootT.y = 0.05 * rig.H * wind
    }
    look(p, 0.1 * swipe, -0.2 * wind, 0.3 * swipe)
    tailWave(p, u, 0.3)
    wings(p, 0.5 * wind)
}

private func cTackle(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let back = env(u, 0, 0.25, 0.3, 0.38), dash = env(u, 0.3, 0.42, 0.55, 0.95)
    if rig.blob {
        p.rootT.z = -0.06 * back + 0.35 * dash
        p.rootT.y = 0.08 * dash
        let s = 1 + 0.3 * dash - 0.15 * back
        p.sc(rig.root, V3(1 / sqrt(s), 1 / sqrt(s), s))
        return
    }
    let H = rig.H
    p.rootT.z = (-0.1 * back + 0.45 * dash) * H
    p.rootT.y = -0.12 * H * back
    for leg in rig.legs { p.feet[leg.upper] = leg.ankle + V3(0, 0, 0.3 * H * dash) }
    lean(p, 0.15 * back + 0.35 * dash)
    look(p, 0.25 * back + 0.1 * dash)
    arms(p, 0.6 * dash, 0, -0.3 * dash, -0.8)
    wings(p, 0.1 * dash, 0.35 * dash, 0.6 * dash)
    tailWave(p, u, 0.1, 1, -0.2 * dash)
}

private func cCast(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let raise = env(u, 0, 0.3, 0.75, 0.95)
    let pulse = sin(TAU * u * 3) * raise
    if rig.blob {
        squash(p, 0.25 * raise + 0.05 * pulse)
        p.rootT.y = 0.1 * raise
        p.r("top", 0.15 * pulse, 0, 0.25 * sin(TAU * u * 2) * raise)
        return
    }
    p.rootT.y = 0.12 * rig.H * raise + 0.02 * rig.H * pulse
    plant(p, dy: p.rootT.y * 0.8)
    lean(p, -0.2 * raise)
    arms(p, -1.4 * raise, 0.3 * raise, 0.9 * raise, -0.2 * raise + 0.1 * pulse)
    look(p, -0.35 * raise, 0, 0.25 * raise)
    wings(p, 0.7 * raise + 0.1 * pulse, -0.2)
    tailWave(p, u, 0.3, 2, 0.3 * raise)
    antenna(p, u, 0.4 * raise, 3)
}

private func cBreath(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let inhale = env(u, 0, 0.3, 0.32, 0.4), blow = env(u, 0.32, 0.4, 0.8, 0.95)
    if rig.blob {
        let s = 1 + 0.25 * inhale
        p.sc(rig.root, V3(s, s, s))
        p.r("top", -0.3 * inhale + 0.3 * blow)
        p.rootT.z = 0.08 * blow
        return
    }
    plant(p)
    lean(p, -0.25 * inhale + 0.25 * blow)
    look(p, -0.5 * inhale + 0.45 * blow + 0.03 * sin(TAU * u * 8) * blow, 0, 0.8 * blow)
    arms(p, 0.3 * inhale - 0.5 * blow, 0, 0.3, -0.4)
    wings(p, 0.6 * inhale, 0.2)
    tailWave(p, u, 0.2, 1, 0.3 * inhale)
    p.rootT.z = -0.05 * rig.H * inhale
}

private func cHit(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let k = env(u, 0, 0.08, 0.15, 0.8)
    let shake = sin(TAU * u * 6) * env(u, 0.05, 0.1, 0.3, 0.5)
    if rig.blob {
        p.rootT.z = -0.12 * k
        p.sc(rig.root, V3(1 + 0.2 * k, 1 - 0.25 * k, 1 - 0.1 * k))
        p.r("top", 0.4 * k, 0, 0.1 * shake)
        return
    }
    p.rootT.z = -0.12 * rig.H * k
    p.rootT.x = 0.02 * rig.H * shake
    plant(p)
    lean(p, -0.35 * k, 0.1 * shake)
    look(p, -0.4 * k, 0.2 * shake, 0.4 * k)
    arms(p, -0.6 * k, 0, 0.7 * k, -0.5 * k)
    wings(p, 0.5 * k, 0.3 * k)
    tailWave(p, u, 0.2, 3, 0.4 * k)
}

private func cDodge(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let k = env(u, 0, 0.25, 0.55, 0.95)
    if rig.blob {
        p.rootT.x = 0.35 * k
        p.rootT.y = 0.12 * sin(.pi * clamp01(u / 0.4))
        p.sc(rig.root, V3(1 + 0.15 * k, 1 - 0.1 * k, 1))
        return
    }
    let H = rig.H
    p.rootT.x = 0.45 * H * k
    p.rootT.y = 0.12 * H * sin(.pi * clamp01(u / 0.35)) - 0.08 * H * k
    for leg in rig.legs { p.feet[leg.upper] = leg.ankle + V3(0.45 * H * smooth01(u / 0.3), 0, 0) }
    lean(p, 0, -0.35 * k, 0)
    look(p, 0, -0.3 * k)
    arms(p, -0.3 * k, 0, 0.5 * k, -0.4)
    wings(p, 0.4 * k, 0.4)
    tailWave(p, u, 0.1, 1)
}

private func cGuard(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let k = smooth01(min(u / 0.2, 1))
    let b = sin(TAU * u * 2) * 0.02
    if rig.blob {
        p.sc(rig.root, V3(1 + 0.15 * k, 1 - 0.3 * k + b, 1 + 0.15 * k))
        p.r("top", 0.3 * k)
        return
    }
    p.rootT.y = -0.15 * rig.H * k
    plant(p)
    lean(p, 0.25 * k)
    arms(p, -1.2 * k, -0.9 * k, 0.1, -1.3 * k)
    look(p, 0.35 * k + b)
    wings(p, 0.35 * k, 0.6 * k, 0.4 * k)
    tailWave(p, u, 0.05, 1, -0.2 * k)
    for a in rig.antenna { p.r(a.name, 0.6 * k) }
}

private func cDeath(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let stag = env(u, 0, 0.15, 0.25, 0.35)
    let fall = smooth01((u - 0.25) / 0.45)
    if rig.blob {
        p.sc(rig.root, V3(1 + 0.4 * fall, 1 - 0.6 * fall + 0.2 * stag, 1 + 0.4 * fall))
        p.r("top", 0.8 * fall)
        return
    }
    let H = rig.H
    p.rootT.z = -0.08 * H * stag
    p.r(rig.root, -0.2 * stag, 0, (rig.winged ? 1.15 : 1.45) * fall)
    let lieH = (rig.kind == .biped ? 0.45 : 0.5) * H * (rig.winged ? 1.3 : 1)
    p.rootT.y = (lieH - H) * fall
    p.rootT.x = -0.2 * H * fall
    for leg in rig.legs {
        p.r(leg.upper, -0.3 * fall * (leg.side > 0 ? 1 : 0.6))
        p.r(leg.lower, 0.5 * fall)
    }
    arms(p, -0.4 * fall, 0, 0.3 * fall, -0.3)
    look(p, 0.4 * stag - 0.2 * fall, 0, 0.5 * fall)
    wings(p, 0.25 * fall, 0.9 * fall, 1.1 * fall)
    tailWave(p, u, 0.1 * (1 - fall))
    for a in rig.antenna { p.r(a.name, 0.8 * fall) }
}

private func cVictory(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let hop = sin(.pi * clamp01((u - 0.1) / 0.35))
    let po = smooth01((u - 0.4) / 0.2)
    if rig.blob {
        p.rootT.y = 0.3 * hop
        squash(p, 0.25 * hop - 0.15 * env(u, 0.42, 0.5, 0.55, 0.65))
        p.r(rig.root, 0, TAU * smooth01(u / 0.5), 0)
        return
    }
    let H = rig.H
    p.rootT.y = 0.5 * H * hop
    plant(p, dy: 0.45 * H * hop)
    arms(p, -2.4 * po, 0, 0.4, -0.2)
    look(p, -0.3 * po, 0, 0.6 * po)
    lean(p, -0.15 * po)
    wings(p, 0.9 * po + 0.2 * sin(TAU * u * 3) * po, 0)
    tailWave(p, u, 0.5, 3, 0.4 * po)
    antenna(p, u, 0.4, 3)
}

private func cJoy(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let hop = abs(sin(TAU * u))
    if rig.blob {
        p.rootT.y = 0.12 * hop
        squash(p, 0.2 * hop - 0.1)
        p.r("top", 0, 0, 0.3 * sin(TAU * u))
        return
    }
    let H = rig.H
    p.rootT.y = 0.15 * H * hop
    plant(p, dy: 0.13 * H * hop)
    lean(p, 0, 0.12 * sin(TAU * u), 0)
    arms(p, -1.0 - 0.3 * sin(TAU * u * 2), 0, 0.5, -0.4)
    look(p, -0.2, 0.25 * sin(TAU * u), 0.4)
    tailWave(p, u, 0.7, 2, 0.4)
    wings(p, 0.5 * sin(TAU * u * 2), 0)
    antenna(p, u, 0.4, 2)
}

private func cAnger(_ p: Pose, _ u: Float) {
    let rig = p.rig
    let shake = sin(TAU * u * 4)
    if rig.blob {
        p.rootT.x = 0.02 * shake
        p.sc(rig.root, V3(1.05 + 0.03 * shake, 0.95, 1.05))
        p.r("top", 0.2, 0, 0.15 * shake)
        return
    }
    let H = rig.H
    p.rootT.y = -0.08 * H
    p.rootT.x = 0.015 * H * shake
    plant(p)
    lean(p, 0.2, 0.05 * shake)
    arms(p, -0.6, 0, 0.6 + 0.1 * shake, -1.2)
    look(p, 0.25, 0.1 * shake, 0.5 + 0.2 * sin(TAU * u * 2))
    wings(p, 0.6 + 0.1 * shake, 0.2)
    tailWave(p, u, 0.4, 4, 0.5)
    for a in rig.antenna { p.r(a.name, -0.4) }
}

private func cSleep(_ p: Pose, _ u: Float) {
    let rig = p.rig, b = sin(TAU * u)
    if rig.blob {
        p.sc(rig.root, V3(1.15 + 0.03 * b, 0.7 + 0.05 * b, 1.15 + 0.03 * b))
        p.r("top", 0.4)
        return
    }
    let H = rig.H
    if rig.kind == .biped {
        p.rootT.y = -0.55 * H
        plant(p, dz: 0.4 * H)
        lean(p, 0.3 + 0.03 * b)
        arms(p, -0.4, 0, 0, -0.6)
    } else {
        p.rootT.y = -0.5 * H
        for leg in rig.legs {
            p.feet[leg.upper] = leg.ankle + V3(leg.side * 0.15 * H, 0, (leg.front ? 0.3 : -0.15) * H)
        }
        p.r(rig.root, 0.02 * b)
    }
    look(p, 0.5 + 0.04 * b, rig.kind == .biped ? 0 : 0.3)
    wings(p, -0.5, 0.6, 0.6)
    tailWave(p, u, 0.05, 1, -0.3)
    for a in rig.antenna { p.r(a.name, 0.9) }
}

struct ClipDef {
    let name: String
    let label: String
    let seconds: Float
    let loop: Bool
    let fn: (Pose, Float) -> Void
}

let CLIPS: [ClipDef] = [
    ClipDef(name: "idle", label: "待機", seconds: 2, loop: true, fn: cIdle),
    ClipDef(name: "walk", label: "歩行", seconds: 1, loop: true, fn: cWalk),
    ClipDef(name: "run", label: "走行", seconds: 0.6, loop: true, fn: cRun),
    ClipDef(name: "jump", label: "ジャンプ", seconds: 1.2, loop: false, fn: cJump),
    ClipDef(name: "fly", label: "飛行", seconds: 0.8, loop: true, fn: cFly),
    ClipDef(name: "attack", label: "通常攻撃", seconds: 0.9, loop: false, fn: cAttack),
    ClipDef(name: "bite", label: "噛みつき", seconds: 0.9, loop: false, fn: cBite),
    ClipDef(name: "claw", label: "爪攻撃", seconds: 0.9, loop: false, fn: cClaw),
    ClipDef(name: "tackle", label: "体当たり", seconds: 1, loop: false, fn: cTackle),
    ClipDef(name: "cast", label: "魔法詠唱", seconds: 1.6, loop: false, fn: cCast),
    ClipDef(name: "breath", label: "ブレス", seconds: 1.8, loop: false, fn: cBreath),
    ClipDef(name: "hit", label: "被ダメージ", seconds: 0.6, loop: false, fn: cHit),
    ClipDef(name: "dodge", label: "回避", seconds: 0.7, loop: false, fn: cDodge),
    ClipDef(name: "guard", label: "防御", seconds: 0.8, loop: false, fn: cGuard),
    ClipDef(name: "death", label: "死亡", seconds: 1.6, loop: false, fn: cDeath),
    ClipDef(name: "victory", label: "勝利", seconds: 1.6, loop: false, fn: cVictory),
    ClipDef(name: "joy", label: "喜び", seconds: 1, loop: true, fn: cJoy),
    ClipDef(name: "anger", label: "怒り", seconds: 1, loop: true, fn: cAnger),
    ClipDef(name: "sleep", label: "睡眠", seconds: 3, loop: true, fn: cSleep),
]

struct BakedClip {
    let name: String
    let loop: Bool
    let times: [Float]
    let frames: [Solved]
}

func bake(_ rig: Rig, fps: Int) -> [BakedClip] {
    CLIPS.map { c in
        let n = max(Int((c.seconds * Float(fps)).rounded()), 2)
        var frames: [Solved] = []
        for f in 0...n {
            let p = Pose(rig)
            c.fn(p, Float(f) / Float(n))
            appendages(p, Float(f) / Float(n), c.name)
            frames.append(solve(rig, p))
        }
        for f in 1..<frames.count {  // keep quaternion hemisphere continuous
            for b in 0..<frames[f].q.count where simd_dot(frames[f].q[b].vector, frames[f - 1].q[b].vector) < 0 {
                frames[f].q[b] = simd_quatf(vector: -frames[f].q[b].vector)
            }
        }
        return BakedClip(name: c.name, loop: c.loop, times: (0...n).map { Float($0) / Float(fps) }, frames: frames)
    }
}

/// Extra motion for limbs the clip itself does not drive: tentacles always; arms and ear/horn
/// chains on blob-type (slime-like) bodies, whose clips only squash and hop.
func appendages(_ p: Pose, _ u: Float, _ clip: String) {
    let rig = p.rig
    let energy: Float = ["idle": 0.5, "walk": 0.8, "run": 1.1, "jump": 1, "fly": 1, "attack": 1.2, "bite": 1, "claw": 1.2,
                         "tackle": 1.1, "cast": 0.9, "breath": 0.8, "hit": 1, "dodge": 1, "guard": 0.5, "death": 0.3,
                         "victory": 1, "joy": 1.2, "anger": 1.2, "sleep": 0.2][clip] ?? 0.6
    // tentacles: a wave travelling from root to tip, stronger toward the tip, each tentacle on
    // its own phase; attacks whip them forward, death/sleep let them droop
    let whipTable: [String: Float] = ["attack": 1.0, "bite": 0.7, "claw": 1.0, "tackle": 0.8, "anger": 0.6]
    let whip: Float = whipTable[clip] ?? 0
    for (ci, chain) in rig.tentacles.enumerated() {
        let ph = Float(ci) * 2.39
        let n = Float(max(chain.count, 1))
        let speed: Float = clip == "run" ? 2 : 1
        for (i, name) in chain.enumerated() {
            let f = Float(i) / n
            let grow = 0.4 + 1.2 * f                      // tips move most
            let w = sin(TAU * u * speed + ph - Float(i) * 0.9)
            let w2 = cos(TAU * u * speed + ph * 0.7 - Float(i) * 0.9)
            p.r(name, 0.32 * energy * grow / n * 2 * w, 0, 0.22 * energy * grow / n * 2 * w2)
        }
        if whip > 0 {
            let hit: Float = env(u, 0.1, 0.35, 0.45, 0.8) * whip
            for (i, name) in chain.enumerated() { p.r(name, -1.4 * hit * (0.5 + Float(i) / n) / n * 2) }
        }
        if clip == "death" || clip == "sleep" { p.chain(chain, 0.6, 0, 0) }  // droop
    }
    guard rig.blob else { return }
    if rig.winged {
        // blob bodies' clips do not move wings: flap here (strong when flying or jumping)
        let amp: Float = ["fly": 0.9, "jump": 0.6, "run": 0.45, "victory": 0.6, "joy": 0.6, "attack": 0.5,
                          "walk": 0.3, "dodge": 0.5, "hit": 0.3, "death": 0, "sleep": 0, "guard": 0.1][clip] ?? 0.15
        let speed: Float = clip == "fly" || clip == "run" ? 2 : 1
        wings(p, amp * sin(TAU * u * speed + 0.5), 0.3 * amp * sin(TAU * u * speed - 0.6))
        if clip == "death" || clip == "sleep" || clip == "guard" { wings(p, -0.35, 0.4) }  // folded
    }
    antenna(p, u, 0.18 * energy, clip == "run" ? 2 : 1)
    tailWave(p, u, 0.3 * energy, clip == "run" ? 2 : 1)
    for a in rig.arms {
        let opp: Float = a.side > 0 ? 0 : .pi
        switch clip {
        case "walk", "run":
            p.r(a.upper, 0.5 * energy * sin(TAU * u * (clip == "run" ? 2 : 1) + opp))
            p.r(a.lower, -0.3)
        case "attack", "claw", "tackle", "anger":
            let hit = env(u, 0.15, 0.4, 0.5, 0.8)
            p.r(a.upper, -1.2 * hit, 0, -a.side * 0.3 * hit)
            p.r(a.lower, -0.6 * hit)
        case "victory", "joy", "cast":
            let up = env(u, 0, 0.2, 0.8, 1)
            p.r(a.upper, 0, 0, a.side * 1.2 * up + a.side * 0.2 * sin(TAU * u * 2))
        case "guard":
            p.r(a.upper, -0.9, 0, -a.side * 0.4)
            p.r(a.lower, -1.0)
        case "death", "sleep":
            p.r(a.upper, 0, 0, -a.side * 0.3)
        default:
            p.r(a.upper, 0.12 * sin(TAU * u + opp), 0, a.side * 0.05 * sin(TAU * u))
        }
    }
}

/// CPU linear-blend skinning (preview + checks)
func skin(_ verts: [V3], _ joints: [SIMD4<UInt16>], _ weights: [SIMD4<Float>], _ G: [M4], _ rig: Rig) -> [V3] {
    let S: [M4] = G.enumerated().map { i, M in
        var IB = matrix_identity_float4x4
        IB.columns.3 = SIMD4(-rig.head[i], 1)
        return M * IB
    }
    var out = [V3](repeating: .zero, count: verts.count)
    for i in 0..<verts.count {
        let p = SIMD4(verts[i], 1)
        var acc = SIMD4<Float>(0, 0, 0, 0)
        let j = joints[i], w = weights[i]
        for k in 0..<4 where w[k] > 0 { acc += w[k] * (S[Int(j[k])] * p) }
        out[i] = V3(acc.x, acc.y, acc.z)
    }
    return out
}

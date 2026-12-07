import Foundation
import simd

struct ParamDef {
    let key: String
    let def: Float
    let min: Float
    let max: Float
    let label: String
    let isInt: Bool
    let group: String
}

enum BodyType: String, CaseIterable, Codable {
    case slime, biped, quadruped, dragon, insect, image
    static var templates: [BodyType] { allCases.filter { $0 != .image } }
    var label: String {
        switch self {
        case .slime: return "軟体"
        case .biped: return "二足"
        case .quadruped: return "四足"
        case .dragon: return "ドラゴン"
        case .insect: return "昆虫"
        case .image: return "画像"
        }
    }
}

let MATERIALS = ["skin", "scale", "fur", "jelly", "metal", "rock", "plant", "bone", "crystal", "fire", "ghost", "chitin"]

private func P(_ k: String, _ d: Float, _ lo: Float, _ hi: Float, _ label: String, _ group: String,
               int: Bool = false) -> ParamDef {
    ParamDef(key: k, def: d, min: lo, max: hi, label: label, isInt: int, group: group)
}

let SCHEMA: [ParamDef] = [
    P("size", 1, 0.5, 2, "全体スケール", "全体"), P("chubby", 1, 0.4, 2, "肉付き", "全体"),
    P("asym", 0, 0, 1, "非対称度", "全体"), P("body_w", 1, 0.6, 1.6, "胴の幅", "全体"),
    P("body_h", 1, 0.6, 1.6, "胴の高さ", "全体"), P("body_d", 1, 0.6, 1.6, "胴の奥行き", "全体"),
    P("body_len", 1, 0.6, 1.6, "胴の長さ", "全体"),
    P("head_size", 1, 0.5, 1.8, "頭の大きさ", "頭・顔"), P("head_squash", 1, 0.7, 1.3, "頭の縦横比", "頭・顔"),
    P("eye_size", 1, 0.5, 1.8, "目の大きさ", "頭・顔"), P("eye_spacing", 1, 0.6, 1.4, "目の間隔", "頭・顔"),
    P("snout_len", 0, 0, 1.5, "鼻先の長さ", "頭・顔"), P("mouth_w", 1, 0.5, 1.6, "口の幅", "頭・顔"),
    P("fangs", 0, 0, 1, "牙", "頭・顔", int: true), P("ear_size", 0, 0, 1.5, "耳の大きさ", "頭・顔"),
    P("horn_count", 0, 0, 3, "角の本数", "頭・顔", int: true), P("horn_len", 1, 0.3, 2, "角の長さ", "頭・顔"),
    P("horn_curve", 0.5, 0, 1.5, "角の曲がり", "頭・顔"), P("crest", 1, 0, 2, "頭頂の飾り(軟体)", "頭・顔", int: true),
    P("neck_len", 1, 0.3, 2, "首の長さ", "首・手足"), P("leg_len", 1, 0.5, 1.6, "脚の長さ", "首・手足"),
    P("leg_thick", 1, 0.6, 1.6, "脚の太さ", "首・手足"), P("arm_len", 1, 0.5, 1.6, "腕の長さ", "首・手足"),
    P("arm_thick", 1, 0.6, 1.6, "腕の太さ", "首・手足"), P("claws", 1, 0, 1, "爪", "首・手足", int: true),
    P("leg_pairs", 3, 2, 4, "脚の対数(昆虫)", "首・手足", int: true), P("antenna_len", 1, 0, 2, "触角の長さ", "首・手足"),
    P("tail_len", 1, 0, 2, "尻尾の長さ", "尻尾・翼"), P("tail_thick", 1, 0.5, 1.8, "尻尾の太さ", "尻尾・翼"),
    P("tail_segs", 4, 2, 8, "尻尾の節数", "尻尾・翼", int: true), P("tail_curl", 0.3, -0.5, 1.5, "尻尾の反り", "尻尾・翼"),
    P("tail_tip", 0, 0, 1, "尻尾の先端飾り", "尻尾・翼", int: true), P("wing_span", 0, 0, 2, "翼の大きさ", "尻尾・翼"),
    P("spikes", 0, 0, 8, "背中のトゲ", "尻尾・翼", int: true),
    P("hue", 0.33, 0, 1, "体色 色相", "色・質感"), P("sat", 0.55, 0, 1, "体色 彩度", "色・質感"),
    P("val", 0.8, 0.2, 1, "体色 明度", "色・質感"), P("accent_hue", 0.08, 0, 1, "アクセント色相", "色・質感"),
    P("eye_hue", 0.6, 0, 1, "目の色相", "色・質感"), P("pattern", 0, 0, 2, "模様(無/斑点/縞)", "色・質感", int: true),
    P("emissive", 0, 0, 1, "発光", "色・質感"),
]
let SCHEMA_GROUPS = ["全体", "頭・顔", "首・手足", "尻尾・翼", "色・質感"]
let SCHEMA_BY_KEY: [String: ParamDef] = Dictionary(uniqueKeysWithValues: SCHEMA.map { ($0.key, $0) })

let TYPE_DEFAULTS: [BodyType: ([String: Float], String)] = [
    .slime: (["hue": 0.55, "eye_size": 1.1, "tail_len": 0, "claws": 0], "jelly"),
    .biped: (["head_size": 1.25, "tail_len": 0.8, "ear_size": 0.6, "hue": 0.08, "fangs": 1], "skin"),
    .quadruped: (["snout_len": 0.6, "head_size": 1.2, "eye_size": 1.1, "ear_size": 0.8, "tail_len": 1,
                  "hue": 0.1, "fangs": 1], "fur"),
    .dragon: (["snout_len": 0.8, "head_size": 1.35, "eye_size": 1.15, "horn_count": 2, "horn_len": 1.2,
               "neck_len": 1.3, "tail_len": 1.5, "tail_segs": 6, "wing_span": 1.3, "spikes": 5, "hue": 0,
               "fangs": 1, "tail_tip": 1, "accent_hue": 0.12, "tail_thick": 1.2], "scale"),
    .image: ([:], "skin"),
    .insect: (["hue": 0.75, "claws": 0, "tail_len": 0, "leg_pairs": 3, "accent_hue": 0.95], "chitin"),
]

func defaultParams(_ t: BodyType) -> ([String: Float], String) {
    var p: [String: Float] = [:]
    for d in SCHEMA { p[d.key] = d.def }
    let (o, mat) = TYPE_DEFAULTS[t]!
    for (k, v) in o { p[k] = v }
    return (p, mat)
}

func clampParams(_ p: inout [String: Float]) {
    for d in SCHEMA {
        guard var v = p[d.key] else { continue }
        v = min(max(v, d.min), d.max)
        if d.isInt { v = v.rounded() }
        p[d.key] = v
    }
}

// MARK: - body types ---------------------------------------------------------------------

private func buildSlime(_ b: Builder) {
    let w = b.g("body_w", 1), h = b.g("body_h", 1), d = b.g("body_d", 1)
    b.bone("root", V3(0, 0, 0), V3(0, 0.15, 0), nil, "root")
    b.bone("body", V3(0, 0, 0), V3(0, 0.42 * h, 0), "root", "body")
    b.bone("top", V3(0, 0.42 * h, 0), V3(0, 0.7 * h, 0), "body", "top")
    let c = V3(0, 0.33 * h, 0)
    let R = V3(0.4 * w, 0.32 * h, 0.37 * d)
    b.ell(c, R, "body", k: 0.08)
    b.ell(V3(0, 0.12, 0), V3(0.46 * w, 0.12, 0.43 * d), "root", k: 0.1)
    b.ell(c + V3(0, 0.16 * h, -0.02), R * V3(0.7, 0.6, 0.7), "top", k: 0.1)
    for i in 0..<3 {
        let a = b.rng.uniform(0.15, 1.45) + Float(i)
        let r = b.rng.uniform(0.04, 0.07)
        for sx: Float in [1, -1] {
            b.ell(V3(sx * cos(a) * 0.42 * w * b.jit(), 0.05, sin(a) * 0.4 * d * (i % 2 == 1 ? 1 : -1)),
                  V3(r * 1.3, r, r * 1.3), "root", k: 0.06)
        }
    }
    let crest = Int(b.g("crest", 1).rounded())
    let top = V3(0, 0.64 * h, -0.02)
    if crest == 1 {
        b.cone(top - V3(0, 0.05, 0), top + V3(0.03, 0.14, -0.03), 0.04, 0.025, "top", k: 0.05)
        b.ell(top + V3(0.04, 0.17, -0.04), V3(0.05, 0.05, 0.05), "top", .accent, k: 0.02)
    } else if crest == 2 {
        for s: Float in [1, -1] { b.ell(top + V3(s * 0.17 * w, -0.03, 0), V3(0.07, 0.1, 0.06), "top", k: 0.07) }
    }
    let fc = V3(0, 0.36 * h, 0)
    for s: Float in [1, -1] {
        let e = fc + V3(s * 0.13 * w * b.g("eye_spacing", 1), 0.06 * h, 0.34 * d)
        let er = 0.075 * b.g("eye_size", 1) * b.jit()
        b.ell(e, V3(er, er * 1.25, er * 0.6), "body", .eye, k: 0, op: .hard)
        b.ell(e + V3(0, -er * 0.15, er * 0.45), V3(er * 0.6, er * 0.85, er * 0.35), "body", .pupil, k: 0, op: .hard)
        b.ell(e + V3(s * er * 0.15, er * 0.3, er * 0.75), V3(repeating: er * 0.22), "body", .glint, k: 0, op: .hard)
    }
    b.ell(fc + V3(0, -0.1 * h, 0.37 * d), V3(0.1 * b.g("mouth_w", 1), 0.035, 0.06), "body", .dark, k: 0.02, op: .sub)
    if b.g("fangs") > 0.5 {
        for s: Float in [1, -1] {
            let t = fc + V3(s * 0.05, -0.08 * h, 0.34 * d)
            b.cone(t, t + V3(0, -0.05, 0.01), 0.022, 0, "body", .tooth, k: 0, op: .hard)
        }
    }
    b.paint(c + V3(0, -0.05, 0.3 * d), V3(0.25 * w, 0.18 * h, 0.15), .belly, "body")
}

private func backSpikes(_ b: Builder, _ anchors: [(String, V3)], up: V3, size: Float) {
    let n = Int(b.g("spikes").rounded())
    if n <= 0 { return }
    for i in 0..<n {
        let fr = Float(i) / Float(max(n - 1, 1))
        let t = fr * Float(anchors.count - 1)
        let i0 = Int(floor(t)), i1 = min(i0 + 1, anchors.count - 1)
        let f = t - Float(i0)
        let pt = anchors[i0].1 * (1 - f) + anchors[i1].1 * f
        let bn = f < 0.5 ? anchors[i0].0 : anchors[i1].0
        b.spike(pt, unit(up), bn, size * (1 - 0.4 * abs(fr - 0.4)))
    }
}

private func buildBiped(_ b: Builder) {
    let w = b.g("body_w", 1), h = b.g("body_h", 1), d = b.g("body_d", 1)
    let L = 0.34 * b.g("leg_len", 1), th = b.g("leg_thick", 1)
    let hipY = L + 0.07, T = 0.36 * h
    b.bone("hips", V3(0, hipY, 0), V3(0, hipY + 0.08, 0), nil, "root")
    b.bone("spine", V3(0, hipY + 0.08, 0), V3(0, hipY + T * 0.6, 0), "hips", "spine")
    b.bone("chest", V3(0, hipY + T * 0.6, 0), V3(0, hipY + T, 0), "spine", "chest")
    b.ell(V3(0, hipY + 0.03, 0), V3(0.19 * w, 0.14, 0.15 * d), "hips")
    b.ell(V3(0, hipY + T * 0.42, 0.015), V3(0.21 * w, 0.2 * h, 0.17 * d), "spine")
    b.ell(V3(0, hipY + T * 0.82, 0), V3(0.19 * w, 0.15, 0.15 * d), "chest")
    b.paint(V3(0, hipY + T * 0.4, 0.16 * d), V3(0.14 * w, 0.2 * h, 0.08), .belly, "spine")
    let nk = 0.07 * b.g("neck_len", 1)
    let top = V3(0, hipY + T, 0)
    b.bone("neck", top, top + V3(0, nk, 0.01), "chest", "neck")
    b.cone(top - V3(0, 0.03, 0), top + V3(0, nk, 0.01), 0.09, 0.08, "neck")
    let hs = 0.2 * b.g("head_size", 1)
    b.head("neck", base: top + V3(0, nk, 0.01), c: top + V3(0, nk + hs * 0.75, 0.03), size: hs)
    let al = b.g("arm_len", 1), at = b.g("arm_thick", 1)
    for s: Float in [1, -1] {
        let sf = s > 0 ? "_L" : "_R"
        let sh = V3(s * 0.19 * w, hipY + T * 0.85, 0)
        let el = sh + unit(V3(s * 0.8, -0.6, 0.08)) * 0.15 * al
        let wr = el + unit(V3(s * 0.55, -0.8, 0.2)) * 0.14 * al
        b.chain(["upper_arm" + sf, "forearm" + sf], [sh, el, wr], [0.06 * at, 0.05 * at, 0.045 * at], "chest", "arm",
                side: s)
        let tip = wr + unit(V3(s * 0.4, -0.9, 0.25)) * 0.07
        b.bone("hand" + sf, wr, tip, "forearm" + sf, "hand", side: s)
        b.ell(wr + (tip - wr) * 0.5, V3(0.055 * at, 0.06 * at, 0.05 * at), "hand" + sf)
        b.claws("hand" + sf, tip, V3(0, -1, 0.3), 0.02, spread: V3(0, 0, 1))
    }
    for s: Float in [1, -1] {
        let sf = s > 0 ? "_L" : "_R"
        let hip = V3(s * 0.1 * w, hipY - 0.02, 0)
        let knee = hip + V3(s * 0.01, -L * 0.5, 0.03)
        let ankle = V3(hip.x + s * 0.015, 0.07, 0)
        let toe = ankle + V3(0, -0.035, 0.12)
        b.chain(["thigh" + sf, "shin" + sf], [hip, knee, ankle], [0.085 * th, 0.065 * th, 0.05 * th], "hips", "leg",
                side: s, meta: ["pole_z": 1], tag: s > 0 ? "L" : "R")
        b.bone("foot" + sf, ankle, toe, "shin" + sf, "foot", side: s)
        b.ell(ankle + V3(0, -0.025, 0.054), V3(0.065 * th, 0.045, 0.09), "foot" + sf)
        b.claws("foot" + sf, toe, V3(0, -0.2, 1), 0.025)
    }
    b.tail("hips", start: V3(0, hipY, -0.1 * d), dir: V3(0, -0.35, -1), length: 0.4 * b.g("tail_len", 1),
           thick: 0.07 * b.g("tail_thick", 1), segs: Int(b.g("tail_segs", 4)))
    backSpikes(b, [("chest", V3(0, hipY + T * 0.8, -0.14 * d)), ("spine", V3(0, hipY + T * 0.45, -0.17 * d)),
                   ("hips", V3(0, hipY + 0.05, -0.15 * d))], up: V3(0, 0.3, -1), size: 0.05)
}

private func quadLeg(_ b: Builder, side s: Float, front: Bool, top: V3, th: Float, parent: String) {
    let sf = front ? (s > 0 ? "_FL" : "_FR") : (s > 0 ? "_BL" : "_BR")
    let knee: V3, ankle: V3, poleZ: Float
    if front {
        knee = top + V3(s * 0.01, -(top.y - 0.07) * 0.5, -0.03)
        ankle = V3(top.x + s * 0.01, 0.08, top.z + 0.01)
        poleZ = -1
    } else {
        knee = top + V3(s * 0.01, -(top.y - 0.07) * 0.45, 0.07)
        ankle = V3(top.x + s * 0.01, 0.1, top.z - 0.05)
        poleZ = 1
    }
    let toe = V3(ankle.x, 0.03, ankle.z + 0.09)
    b.chain(["upper_leg" + sf, "lower_leg" + sf], [top, knee, ankle], [0.08 * th, 0.055 * th, 0.045 * th], parent,
            "leg", side: s, meta: ["pole_z": poleZ, "front": front ? 1 : 0], tag: String(sf.dropFirst()))
    b.bone("foot" + sf, ankle, toe, "lower_leg" + sf, "foot", side: s)
    b.ell(V3(ankle.x, 0.045, ankle.z + 0.035), V3(0.055 * th, 0.045, 0.075), "foot" + sf)
    b.claws("foot" + sf, V3(toe.x, 0.035, toe.z + 0.005), V3(0, -0.3, 1), 0.02)
}

private func buildQuadruped(_ b: Builder, dragon: Bool = false) {
    let w = b.g("body_w", 1), h = b.g("body_h", 1), bl = b.g("body_len", 1)
    let L = 0.3 * b.g("leg_len", 1), th = b.g("leg_thick", 1)
    let y = L + 0.12
    let hz = -0.24 * bl, cz = 0.2 * bl
    b.bone("hips", V3(0, y, hz), V3(0, y + 0.02, hz + 0.1), nil, "root")
    let mid = V3(0, y + 0.02, (hz + cz) / 2)
    b.bone("spine", V3(0, y + 0.02, hz + 0.1), mid, "hips", "spine")
    b.bone("chest", mid, V3(0, y + 0.03, cz), "spine", "chest")
    b.ell(V3(0, y, hz), V3(0.16 * w, 0.16 * h, 0.19), "hips")
    b.ell(mid + V3(0, -0.01, 0), V3(0.18 * w, 0.18 * h, 0.22 * bl), "spine")
    b.ell(V3(0, y + 0.03, cz), V3(0.19 * w, 0.19 * h, 0.18), "chest")
    b.paint(V3(0, y - 0.14 * h, (hz + cz) / 2), V3(0.14 * w, 0.1, 0.4 * bl), .belly, "spine")
    let nl = 0.13 * b.g("neck_len", 1) * (dragon ? 1.4 : 1)
    let base = V3(0, y + 0.08, cz + 0.1)
    let n1 = base + unit(V3(0, 1, 0.75)) * nl
    var top = n1
    var last = "neck_1"
    if dragon {
        let n2 = n1 + unit(V3(0, 0.8, 1)) * nl
        b.chain(["neck_1", "neck_2"], [base, n1, n2], [0.1 * w, 0.085, 0.075], "chest", "neck")
        top = n2
        last = "neck_2"
    } else {
        b.chain(["neck_1"], [base, n1], [0.1 * w, 0.085], "chest", "neck")
    }
    let hs = 0.15 * b.g("head_size", 1)
    b.head(last, base: top, c: top + V3(0, hs * 0.45, hs * 0.55), size: hs)
    for s: Float in [1, -1] {
        quadLeg(b, side: s, front: true, top: V3(s * 0.12 * w, y - 0.02, cz + 0.02), th: th, parent: "chest")
        quadLeg(b, side: s, front: false, top: V3(s * 0.11 * w, y - 0.02, hz), th: th, parent: "hips")
    }
    b.tail("hips", start: V3(0, y + 0.02, hz - 0.14), dir: V3(0, 0.15, -1), length: 0.5 * b.g("tail_len", 1),
           thick: 0.065 * b.g("tail_thick", 1), segs: Int(b.g("tail_segs", 4)))
    backSpikes(b, [("chest", V3(0, y + 0.03 + 0.18 * h, cz)), ("spine", V3(0, y + 0.18 * h, (hz + cz) / 2)),
                   ("hips", V3(0, y + 0.15 * h, hz))], up: V3(0, 1, -0.3), size: 0.05)
    if dragon && b.g("wing_span") > 0.05 {
        for s: Float in [1, -1] {
            b.wing("chest", shoulder: V3(s * 0.12 * w, y + 0.14 * h, cz - 0.02), side: s,
                   span: 0.75 * b.g("wing_span"), chord: 0.35 * b.g("wing_span"))
        }
    }
}

private func buildInsect(_ b: Builder) {
    let w = b.g("body_w", 1), h = b.g("body_h", 1), bl = b.g("body_len", 1)
    let y = 0.3 * b.g("leg_len", 1)
    b.bone("thorax", V3(0, y, 0), V3(0, y, 0.12), nil, "root")
    b.ell(V3(0, y, 0), V3(0.12 * w, 0.1 * h, 0.15 * bl), "thorax", k: 0.03)
    let a0 = V3(0, y + 0.01, -0.13 * bl), a1 = V3(0, y + 0.04, -0.33 * bl), a2 = V3(0, y + 0.03, -0.55 * bl)
    b.bone("abdomen_1", a0, a1, "thorax", "spine")
    b.bone("abdomen_2", a1, a2, "abdomen_1", "tail", meta: ["index": 0, "count": 1])
    b.ell(V3(0, y + 0.03, -0.25 * bl), V3(0.15 * w, 0.13 * h, 0.15 * bl), "abdomen_1", k: 0.02)
    b.ell(V3(0, y + 0.035, -0.44 * bl), V3(0.16 * w, 0.14 * h, 0.15 * bl), "abdomen_2", k: 0.02)
    b.ell(V3(0, y + 0.03, -0.6 * bl), V3(0.11 * w, 0.1 * h, 0.09 * bl), "abdomen_2", k: 0.02)
    for z: Float in [-0.25, -0.44] {
        b.paint(V3(0, y + 0.08, z * bl - 0.06 * bl), V3(0.2 * w, 0.2, 0.03), .accent)
    }
    let hs = 0.1 * b.g("head_size", 1)
    let nb = V3(0, y + 0.02, 0.14 * bl)
    let hc = nb + V3(0, 0.03, hs * 0.9)
    b.head("thorax", base: nb + V3(0, 0.01, 0.03), c: hc, size: hs, insect: true)
    b.cone(nb - V3(0, 0, 0.04), hc, 0.06, 0.05, "head", k: 0.02)
    for s: Float in [1, -1] {
        let sf = s > 0 ? "_L" : "_R"
        let m0 = hc + V3(s * hs * 0.45, -hs * 0.55, hs * 0.6)
        let m1 = m0 + V3(s * 0.02, -0.02, hs * 0.9)
        let m2 = m1 + V3(-s * hs * 0.55, -0.005, hs * 0.35)
        b.bone("mandible" + sf, m0, m2, "head", "mandible", side: s)
        b.cone(m0, m1, 0.028, 0.022, "mandible" + sf, .accent, k: 0.01)
        b.cone(m1, m2, 0.022, 0, "mandible" + sf, .accent, k: 0.01)
        let al = b.g("antenna_len", 1)
        if al > 0.05 {
            let r0 = hc + V3(s * hs * 0.3, hs * 0.8, hs * 0.4)
            let r1 = r0 + V3(s * 0.05, 0.12, 0.06) * al
            let r2 = r1 + V3(s * 0.06, 0.05, 0.1) * al
            b.chain(["antenna_1" + sf, "antenna_2" + sf], [r0, r1, r2], [0.02, 0.02, 0.02], "head", "antenna",
                    side: s, k: 0.01)
            b.ell(r2, V3(0.03, 0.03, 0.03), "antenna_2" + sf, .accent, k: 0.01)
        }
    }
    let n = Int(b.g("leg_pairs", 3).rounded())
    let L = b.g("leg_len", 1), th = b.g("leg_thick", 1)
    for i in 0..<n {
        let z = (0.09 - 0.18 * Float(i) / Float(max(n - 1, 1))) * bl
        let dz = (1 - 2 * Float(i) / Float(max(n - 1, 1))) * 0.12
        for s: Float in [1, -1] {
            let sf = "_\(i + 1)\(s > 0 ? "L" : "R")"
            let c0 = V3(s * 0.1 * w, y - 0.03, z)
            let kn = c0 + V3(s * 0.17 * L, 0.12 * L, dz * 0.6)
            let an = V3(kn.x + s * 0.1 * L, 0.06, z + dz * 1.4)
            let tip = V3(an.x + s * 0.05, 0.01, an.z + dz * 0.3)
            b.chain(["femur" + sf, "tibia" + sf], [c0, kn, an], [0.035 * th, 0.03 * th, 0.022 * th], "thorax", "leg",
                    side: s, k: 0.015, meta: ["pole_y": 1, "pair": Float(i)], tag: String(sf.dropFirst()))
            b.bone("tarsus" + sf, an, tip, "tibia" + sf, "foot", side: s)
            b.cone(an, tip, 0.022 * th, 0, "tarsus" + sf, .accent, k: 0.01)
        }
    }
    backSpikes(b, [("thorax", V3(0, y + 0.1 * h, 0)), ("abdomen_1", V3(0, y + 0.15 * h, -0.25 * bl)),
                   ("abdomen_2", V3(0, y + 0.16 * h, -0.45 * bl))], up: V3(0, 1, -0.2), size: 0.04)
}

func buildBody(_ type: BodyType, _ params: [String: Float], seed: Int) -> Builder {
    let b = Builder(params, seed: seed)
    switch type {
    case .slime: buildSlime(b)
    case .biped: buildBiped(b)
    case .quadruped: buildQuadruped(b)
    case .dragon: buildQuadruped(b, dragon: true)
    case .insect: buildInsect(b)
    case .image: break  // see ImageTo3D.swift
    }
    let s = params["size"] ?? 1
    if abs(s - 1) > 1e-6 {
        for bn in b.bones {
            bn.head *= s
            bn.tail *= s
        }
        for pr in b.prims { pr.scaled(s) }
    }
    return b
}

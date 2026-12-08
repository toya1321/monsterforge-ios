import Foundation
import simd

/// A person (or any human-shaped figure) built from parts instead of an inflated outline:
/// skull, jaw and chin, eye sockets with eyeballs, nose, lips, (pointed) ears, a hair cap with side
/// locks and long back hair, neck, chest and waist. Positions and sizes come from Apple's body pose
/// (eyes, ears, shoulders, hips) and from the picture (hair colour, skin, outline). Arms are tubes
/// along the pose (made by the caller); the lower body (skirt, legs) stays the inflated outline below
/// the waist. Every part belongs to a bone of a human skeleton.
final class PersonModel {
    struct Part { let name: String; let bone: String; let f: (V3) -> Float }
    // pixel-space measurements
    let eyeL: SIMD2<Float>, eyeR: SIMD2<Float>, eyeMid: SIMD2<Float>, eyeD: Float
    let earL: SIMD2<Float>?, earR: SIMD2<Float>?
    let shL: SIMD2<Float>, shR: SIMD2<Float>, shoulderW: Float
    let neckP: SIMD2<Float>
    let chinY: Float, waistY: Float, hipY: Float
    let hairCol: V3?
    var frontHairSD: [Float]? = nil   // signed distance (px, + inside) of side locks (front picture)
    var backHairSD: [Float]? = nil    // long hair seen in the back picture (front-pixel space)
    let w: Int, h: Int
    // world placement (set by place())
    var parts: [Part] = []
    var bones: [Bone] = []
    var headTopW: Float = 0

    init?(pose: [String: (p: SIMD2<Float>, c: Float)], img: RGBAImage, mask: Mask) {
        func pj(_ n: String, _ c: Float = 0.25) -> SIMD2<Float>? { pose[n].flatMap { $0.c >= c ? $0.p : nil } }
        guard let el = pj("left_eye_joint", 0.3), let er = pj("right_eye_joint", 0.3),
              let sl = pj("left_shoulder_1_joint"), let sr = pj("right_shoulder_1_joint") else { return nil }
        w = mask.w; h = mask.h
        // image-left / image-right (Vision's "left" is the person's left = picture right)
        eyeL = el.x < er.x ? el : er; eyeR = el.x < er.x ? er : el
        eyeMid = (el + er) / 2
        eyeD = max(simd_distance(el, er), 3)
        earL = pj("left_ear_joint", 0.2); earR = pj("right_ear_joint", 0.2)
        shL = sl.x < sr.x ? sl : sr; shR = sl.x < sr.x ? sr : sl
        shoulderW = max(simd_distance(sl, sr), 2 * eyeD)
        neckP = pj("neck_1_joint", 0.2) ?? (sl + sr) / 2
        chinY = eyeMid.y + 1.55 * eyeD
        let hips = [pj("left_upLeg_joint", 0.1), pj("right_upLeg_joint", 0.1)].compactMap { $0 }
        let shY = (sl.y + sr.y) / 2
        hipY = hips.isEmpty ? shY + 1.6 * shoulderW : hips.map(\.y).reduce(0, +) / Float(hips.count)
        waistY = shY + 0.72 * (hipY - shY)
        // hair colour: just above the forehead, inside the outline
        func avg(_ c: SIMD2<Float>, _ r: Int) -> V3? {
            var a = V3.zero, n: Float = 0
            for dy in -r...r { for dx in -r...r {
                let x = Int(c.x) + dx, y = Int(c.y) + dy
                guard x >= 0, y >= 0, x < mask.w, y < mask.h, mask.m[y * mask.w + x] else { continue }
                a += img.rgb(x, y); n += 1
            } }
            return n > 0 ? a / n : nil
        }
        hairCol = avg(SIMD2(eyeMid.x, eyeMid.y - 1.7 * eyeD), 2)
        if let hc = hairCol {
            // side locks: hair-coloured pixels beside and below the face
            var m = [Bool](repeating: false, count: w * h)
            for y in 0..<h { for x in 0..<w where mask.m[y * w + x] {
                let fy = Float(y), fx = Float(x)
                guard fy > eyeMid.y - 0.2 * eyeD, fy < waistY + 0.5 * shoulderW,
                      abs(fx - eyeMid.x) > 1.25 * eyeD || fy > chinY + 0.3 * eyeD else { continue }
                if simd_length(img.rgb(x, y) - hc) < 0.2 { m[y * w + x] = true }
            } }
            m = PersonModel.open(m, w, h)
            frontHairSD = PersonModel.signedDist(m, w, h)
        }
    }

    /// long hair seen from behind (back picture's colours, in front-picture pixels)
    func setBackHair(_ backRGB: [V3], _ mask: Mask) {
        guard let hc = hairCol else { return }
        var m = [Bool](repeating: false, count: w * h)
        for y in 0..<h { for x in 0..<w where mask.m[y * w + x] && Float(y) > eyeMid.y - 2 * eyeD {
            if simd_length(backRGB[y * w + x] - hc) < 0.2 { m[y * w + x] = true }
        } }
        backHairSD = PersonModel.signedDist(PersonModel.open(m, w, h), w, h)
    }

    static func open(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        func blur(_ a: [Bool]) -> [Float] { boxBlur(a.map { $0 ? 1 : 0 }, w, h, radius: 1) }
        let e = blur(m).map { $0 > 0.99 }
        return blur(e).map { $0 > 0.01 }
    }
    static func signedDist(_ m: [Bool], _ w: Int, _ h: Int) -> [Float] {
        let din = edt(m, w, h), dout = edt(m.map { !$0 }, w, h)
        return (0..<(w * h)).map { m[$0] ? din[$0] - 0.5 : -(dout[$0] - 0.5) }
    }

    /// world placement. toW: pixel -> world (x, y); zRow: body centre z at a pixel row;
    /// half: body half depth at a row; sample: bilinear lookup of a pixel map
    func place(s: Float, H: Float, toW: (SIMD2<Float>) -> SIMD2<Float>, zRow: @escaping (Float) -> Float,
               half: @escaping (Float) -> Float, sample: @escaping ([Float], Float, Float) -> Float,
               toPix: @escaping (V3) -> (Float, Float)) {
        let e = eyeD * s
        func W(_ p: SIMD2<Float>, _ z: Float) -> V3 { let q = toW(p); return V3(q.x, q.y, z) }
        func ell(_ c: V3, _ r: V3) -> (V3) -> Float {
            { p in let q = (p - c) / r; return (simd_length(q) - 1) * min(r.x, min(r.y, r.z)) }
        }
        func capsule(_ a: V3, _ b: V3, _ r1: Float, _ r2: Float) -> (V3) -> Float {
            { p in
                let ab = b - a, t = min(max(simd_dot(p - a, ab) / max(simd_dot(ab, ab), 1e-9), 0), 1)
                return simd_length(p - (a + ab * t)) - (r1 + (r2 - r1) * t)
            }
        }
        let zc = zRow(eyeMid.y)
        // skull and face
        let skullR = V3(max(0.58 * (earL != nil && earR != nil ? simd_distance(earL!, earR!) : 2.6 * eyeD), 1.3 * eyeD) * s,
                        1.45 * e, 1.5 * e)
        let skullC = W(SIMD2(eyeMid.x, eyeMid.y - 0.55 * eyeD), zc)
        let faceFront = skullC.z + skullR.z
        let jawC = W(SIMD2(eyeMid.x, eyeMid.y + 0.55 * eyeD), skullC.z + 0.35 * e)
        let jawR = V3(min(1.05 * e, skullR.x * 0.85), 1.0 * e, 1.05 * e)
        let chinC = W(SIMD2(eyeMid.x, chinY - 0.3 * eyeD), skullC.z + 0.75 * e)
        let skull = ell(skullC, skullR), jaw = ell(jawC, jawR), chin = ell(chinC, V3(0.45, 0.35, 0.45) * e)
        func surfZ(_ px: SIMD2<Float>) -> Float {   // front of the skull/jaw at a picture point
            var z = skullC.z + skullR.z
            for _ in 0..<1 {
                let q = toW(px)
                let dx = (q.x - skullC.x) / skullR.x, dy = (q.y - skullC.y) / skullR.y
                z = skullC.z + skullR.z * sqrt(max(0.05, 1 - dx * dx - dy * dy))
                let jx = (q.x - jawC.x) / jawR.x, jy = (q.y - jawC.y) / jawR.y
                z = max(z, jawC.z + jawR.z * sqrt(max(0, 1 - jx * jx - jy * jy)))
            }
            return z
        }
        var head: (V3) -> Float = { p in smin(smin(skull(p), jaw(p), 0.5 * e), chin(p), 0.35 * e) }
        // eye sockets, eyeballs
        for ep in [eyeL, eyeR] {
            let sz = surfZ(ep)
            let socket = ell(W(ep, sz + 0.05 * e), V3(0.48, 0.5, 0.3) * e)
            let ball = ell(W(ep, sz - 0.3 * e), V3(0.4, 0.44, 0.4) * e)
            let prev = head
            head = { p in smin(smax(prev(p), -socket(p), 0.12 * e), ball(p), 0.05 * e) }
        }
        // brow ridge: a soft rise above each eye
        for ep in [eyeL, eyeR] {
            let bp = SIMD2(ep.x, ep.y - 0.55 * eyeD)
            let brow = ell(W(bp, surfZ(bp) - 0.12 * e), V3(0.5, 0.14, 0.2) * e)
            let prev = head
            head = { p in smin(prev(p), brow(p), 0.15 * e) }
        }
        // nose
        let np = SIMD2(eyeMid.x, eyeMid.y + 0.62 * eyeD)
        let nose = ell(W(np, surfZ(np) + 0.02 * e), V3(0.13, 0.3, 0.2) * e)
        let ridge = capsule(W(SIMD2(eyeMid.x, eyeMid.y + 0.1 * eyeD), surfZ(eyeMid) - 0.02 * e), W(np, surfZ(np)), 0.07 * e, 0.1 * e)
        // mouth: upper and lower lip, a groove between
        let mp = SIMD2(eyeMid.x, eyeMid.y + 1.15 * eyeD)
        let mz = surfZ(mp)
        let lipU = ell(W(SIMD2(mp.x, mp.y - 0.06 * eyeD), mz - 0.02 * e), V3(0.3, 0.07, 0.1) * e)
        let lipD = ell(W(SIMD2(mp.x, mp.y + 0.08 * eyeD), mz - 0.02 * e), V3(0.26, 0.08, 0.11) * e)
        let groove = ell(W(mp, mz + 0.02 * e), V3(0.3, 0.025, 0.12) * e)
        let headPrev = head
        head = { p in
            var f = smin(headPrev(p), smin(nose(p), ridge(p), 0.05 * e), 0.1 * e)
            f = smin(f, smin(lipU(p), lipD(p), 0.02 * e), 0.06 * e)
            return smax(f, -groove(p), 0.02 * e)
        }
        // ears (pointed if the picture's skin goes out that far)
        var ears: [(V3) -> Float] = []
        for (ear, sign) in [(earL, Float(-1)), (earR, Float(1))] {
            guard var ep = ear else { continue }
            if sign < 0 ? ep.x > eyeMid.x : ep.x < eyeMid.x { ep.x = eyeMid.x + sign * abs(ep.x - eyeMid.x) }
            let root = W(SIMD2(eyeMid.x + sign * 1.25 * eyeD, ep.y), skullC.z - 0.1 * e)
            let tip = W(SIMD2(ep.x + sign * 0.9 * eyeD, ep.y - 0.5 * eyeD), skullC.z - 0.25 * e)
            ears.append(capsule(root, tip, 0.28 * e, 0.05 * e))
        }
        let headF: (V3) -> Float = { p in var f = head(p); for ea in ears { f = smin(f, ea(p), 0.15 * e) }; return f }
        parts.append(Part(name: "head", bone: "head", f: headF))
        headTopW = skullC.y + skullR.y
        // hair: a cap over the skull (open over the face), side locks and long back hair
        let hairT = 0.3 * e
        let faceWin = ell(V3(skullC.x, (jawC.y + skullC.y) / 2 - 0.1 * e, faceFront), V3(1.25 * e, 1.6 * e, 1.1 * e))
        let browLineY = toW(SIMD2(0, eyeMid.y - 0.9 * eyeD)).y
        let cap: (V3) -> Float = { p in
            var f = skull(p) - hairT
            // forehead stays hair (bangs) above the brow line
            if p.y < browLineY { f = smax(f, -faceWin(p), 0.2 * e) }
            return smax(f, -(p.y - (jawC.y - 0.2 * e)), 0.3 * e)   // nothing below the jaw from the cap
        }
        parts.append(Part(name: "hairCap", bone: "head", f: cap))
        if let sd = frontHairSD {
            let th = 0.75 * e
            parts.append(Part(name: "hairSide", bone: "head", f: { p in
                let (px, py) = toPix(p)
                let d2 = -sample(sd, px, py) * s
                let dz = abs(p.z - (zc - 0.25 * e)) - th
                return smax(d2, dz, 0.3 * e)
            }))
        }
        if let sd = backHairSD {
            parts.append(Part(name: "hairBack", bone: "chest", f: { p in
                let (px, py) = toPix(p)
                let d2 = -sample(sd, px, py) * s
                let zb = zRow(py) - half(py) - 0.1 * e
                let dz = abs(p.z - zb) - 0.35 * e
                return smax(d2, dz, 0.3 * e)
            }))
        }
        // neck, chest, waist, shoulders
        let shY = (shL.y + shR.y) / 2
        let neckTop = W(SIMD2(eyeMid.x, chinY - 0.4 * eyeD), skullC.z - 0.1 * e)
        let neckBot = W(SIMD2(neckP.x, shY), zRow(shY))
        parts.append(Part(name: "neck", bone: "neck", f: capsule(neckTop, neckBot, 0.42 * e, 0.5 * e)))
        let sw = shoulderW * s, tl = (waistY - shY) * s
        let chestC = W(SIMD2(neckP.x, shY + 0.35 * (waistY - shY)), zRow(shY + 0.35 * (waistY - shY)))
        parts.append(Part(name: "chest", bone: "chest", f: ell(chestC, V3(0.62 * sw, 0.55 * tl, 0.4 * sw))))
        let waistC = W(SIMD2(neckP.x, waistY - 0.1 * (waistY - shY)), zRow(waistY))
        parts.append(Part(name: "waist", bone: "spine", f: ell(waistC, V3(0.42 * sw, 0.4 * tl, 0.32 * sw))))
        for sp in [shL, shR] {
            parts.append(Part(name: "shoulder", bone: "chest", f: ell(W(sp, zRow(sp.y)), V3(0.24, 0.2, 0.22) * sw)))
        }
        // skeleton (biped): hips -> spine -> chest -> neck -> head; legs hidden in the dress
        let hipW = W(SIMD2(neckP.x, hipY), zRow(hipY))
        let waistW = W(SIMD2(neckP.x, waistY), zRow(waistY))
        let chestW = W(SIMD2(neckP.x, shY), zRow(shY))
        let chinW = W(SIMD2(eyeMid.x, chinY), skullC.z)
        let topW = V3(skullC.x, headTopW + hairT, skullC.z)
        bones = [Bone("hips", hipW, waistW, nil, "root"),
                 Bone("spine", waistW, (waistW + chestW) / 2, "hips", "spine"),
                 Bone("chest", (waistW + chestW) / 2, chestW, "spine", "chest"),
                 Bone("neck", chestW, chinW, "chest", "neck"),
                 Bone("head", chinW, topW, "neck", "head")]
        for side: Float in [1, -1] {
            let sf = side > 0 ? "_L" : "_R"
            let hx = hipW.x + side * 0.22 * sw
            let hip = V3(hx, hipW.y, hipW.z)
            let ankle = V3(hx, 0.05 * H, hipW.z)
            let knee = (hip + ankle) / 2 + V3(0, 0, 0.02 * H)
            let toe = ankle + V3(0, -0.035 * H, 0.08 * H)
            bones.append(Bone("thigh" + sf, hip, knee, "hips", "leg", side: side,
                              meta: ["index": 0, "count": 2, "pole_z": 1, "pair": 0], tag: side > 0 ? "L" : "R"))
            bones.append(Bone("shin" + sf, knee, ankle, "thigh" + sf, "leg", side: side,
                              meta: ["index": 1, "count": 2, "pole_z": 1], tag: side > 0 ? "L" : "R"))
            bones.append(Bone("foot" + sf, ankle, toe, "shin" + sf, "foot", side: side))
        }
    }

    func field(_ p: V3, _ k: Float) -> Float {
        var f = Float.infinity
        for pt in parts { f = smin(f, pt.f(p), k) }
        return f
    }
}

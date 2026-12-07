import Foundation
import simd

/// A stroke on the front picture from the base of a part to its tip. Points are normalised
/// (0...1) to the stored picture. kind: wing, tail, arm, leg, tentacle, top (ear/horn).
struct ImageMark: Codable, Equatable {
    var kind: String
    var points: [[Float]]
}

struct Spec: Codable, Equatable {
    var version: String = "0.1.0"
    var name: String
    var bodyType: BodyType
    var seed: Int
    var params: [String: Float]
    var material: String
    var parents: [String]? = nil
    var evolvedFrom: String? = nil
    var variantOf: String? = nil
    var sourceText: String? = nil
    var imageFront: String? = nil
    var imageSide: String? = nil
    var imageBack: String? = nil
    /// free-text notes for image monsters ("翼がある", "4本足", "触手" …)
    var imageHint: String? = nil
    /// strokes drawn on the front picture: which part is a wing / tail / arm …
    var imageMarks: [ImageMark]? = nil

    static func make(_ t: BodyType, seed: Int, name: String? = nil, overrides: [String: Float] = [:],
                     material: String? = nil) -> Spec {
        var (p, mat) = defaultParams(t)
        for (k, v) in overrides { p[k] = v }
        clampParams(&p)
        return Spec(name: name ?? "\(t.rawValue)_\(seed)", bodyType: t, seed: seed, params: p, material: material ?? mat)
    }
}

enum Quality: String, CaseIterable, Codable {
    case low, medium, high
    var res: Int { self == .low ? 56 : self == .medium ? 64 : 80 }
    var tris: Int { self == .low ? 2500 : self == .medium ? 6000 : 14000 }
    var fps: Int { self == .low ? 15 : self == .medium ? 24 : 30 }
    var label: String { self == .low ? "低" : self == .medium ? "中" : "高" }
}

func typeBudget(_ t: BodyType) -> Float {
    switch t {
    case .dragon: return 1.6
    case .insect: return 1.2
    case .slime: return 0.6
    default: return 1
    }
}

struct LOD {
    var verts: [V3]
    var faces: [Tri]
    var normals: [V3]
}

final class Monster {
    let spec: Spec
    let quality: Quality
    let bones: [Bone]
    let boneNames: [String]
    let prims: [Prim]
    let verts: [V3]
    let faces: [Tri]
    let normals: [V3]
    let slot: [Int]
    let joints: [SIMD4<UInt16>]
    let weights: [SIMD4<Float>]
    let colors: [V3]
    let emissive: [V3]
    let material: MaterialPreset
    let lods: [LOD]
    let sigma: Float
    let buildSeconds: Double
    /// colour slot / skin weights for any vertex set (used for LODs and export)
    let slotsFor: ([V3]) -> [Int]
    let weightsFor: ([V3], [Tri]) -> ([SIMD4<UInt16>], [SIMD4<Float>])
    /// projected texture (image-based monsters); nil = palette colours per face
    var texture: TextureAtlas?
    /// which animation style the skeleton gets (an image monster with two legs walks like a biped)
    var animKind: BodyType
    /// short description of the detected limbs (image monsters)
    var rigSummary: String = ""

    init(spec: Spec, quality: Quality, bones: [Bone], prims: [Prim], main: LOD, slot: [Int],
         joints: [SIMD4<UInt16>], weights: [SIMD4<Float>], colors: [V3], emissive: [V3], material: MaterialPreset,
         lods: [LOD], sigma: Float, seconds: Double, slotsFor: @escaping ([V3]) -> [Int],
         weightsFor: @escaping ([V3], [Tri]) -> ([SIMD4<UInt16>], [SIMD4<Float>])) {
        self.spec = spec
        self.animKind = spec.bodyType
        self.quality = quality
        self.bones = bones
        boneNames = bones.map { $0.name }
        self.prims = prims
        verts = main.verts
        faces = main.faces
        normals = main.normals
        self.slot = slot
        self.joints = joints
        self.weights = weights
        self.colors = colors
        self.emissive = emissive
        self.material = material
        self.lods = lods
        self.sigma = sigma
        buildSeconds = seconds
        self.slotsFor = slotsFor
        self.weightsFor = weightsFor
    }
}

private func addPattern(_ b: Builder, _ mesh: Mesh, seed: Int) {
    let pat = Int(b.g("pattern").rounded())
    if pat == 0 { return }
    var rng = RNG(seed + 7)
    let scale = b.g("size", 1)
    if pat == 1 {
        let ok = mesh.normals.indices.filter { mesh.normals[$0].y > -0.1 }
        if ok.isEmpty { return }
        for _ in 0..<16 {
            let i = ok[rng.int(ok.count)]
            let r = rng.uniform(0.03, 0.055) * scale
            b.paint(mesh.verts[i], V3(r, r, r), .spot)
        }
    } else {
        for bn in b.bones where ["spine", "chest", "root", "body", "tail", "top"].contains(bn.role) {
            let d = bn.tail - bn.head
            let L = simd_length(d)
            if L < 1e-4 { continue }
            let ax = d / L
            var up = V3(0, 1, 0) - ax * ax.y
            if simd_length(up) < 1e-3 { up = V3(0, 0, 1) }
            up = unit(up)
            let side = simd_cross(up, ax)
            for t: Float in [0.3, 0.8] {
                b.paint(bn.head + d * t + up * 0.12 * scale, V3(0.4, 0.2, 0.022) * scale, .spot,
                        rot: M3(columns: (side, up, ax)))
            }
        }
    }
}

private func reduce(_ prims: [Prim], _ src: LOD, cell: Float, target: Int, allPrims: [Prim]) -> LOD {
    let labels = assignSlots(src.verts, allPrims)
    var (v, f) = decimate(src.verts, src.faces, target: target, labels: labels)
    projectToSurface(prims, &v, cell, iters: 2, maxStep: cell * 0.5)
    let n = surfaceNormals(prims, v, cell)
    fixOrientation(v, &f, n)  // final guarantee: no face is wound against the surface normal
    return LOD(verts: v, faces: f, normals: n)
}

/// spec -> sculpt -> decimate (+LODs) -> colour slots -> skin weights
func buildMonster(_ spec: Spec, quality: Quality, lods: Bool = true) -> Monster {
    if spec.bodyType == .image { return buildImageMonster(spec, quality: quality, lods: lods) }
    let t0 = Date()
    let b = buildBody(spec.bodyType, spec.params, seed: spec.seed)
    let size = spec.params["size"] ?? 1
    let mesh = meshSDF(b.prims, resolution: quality.res, refSize: 0.85 * size)
    addPattern(b, mesh, seed: spec.seed)
    let geo = geometryPrims(b.prims)
    let budget = Int(Float(quality.tris) * typeBudget(spec.bodyType))
    let sculpt = LOD(verts: mesh.verts, faces: mesh.faces, normals: mesh.normals)
    let main = reduce(geo, sculpt, cell: mesh.cell, target: budget, allPrims: b.prims)
    var lodList: [LOD] = []
    if lods {
        var src = main
        for r: Float in [0.45, 0.18] {
            let l = reduce(geo, src, cell: mesh.cell, target: Int(Float(budget) * r), allPrims: b.prims)
            lodList.append(l)
            src = l
        }
    }
    let slot = assignSlots(main.verts, b.prims)
    let sigma = 0.022 * size * (spec.params["chubby"] ?? 1)
    let (j, w) = skinWeights(main.verts, main.faces, b.prims, boneNames: b.bones.map { $0.name }, sigma: sigma)
    let (cols, emis) = makePalette(spec.params, material: spec.material)
    return Monster(spec: spec, quality: quality, bones: b.bones, prims: b.prims, main: main, slot: slot, joints: j,
                   weights: w, colors: cols, emissive: emis,
                   material: MATERIAL_PRESETS[spec.material] ?? MATERIAL_PRESETS["skin"]!, lods: lodList,
                   sigma: sigma, seconds: Date().timeIntervalSince(t0),
                   slotsFor: { assignSlots($0, b.prims) },
                   weightsFor: { v, f in skinWeights(v, f, b.prims, boneNames: b.bones.map { $0.name }, sigma: sigma) })
}

/// Mesh ready for rendering/export: one colour slot per face, vertices split at slot borders.
struct RenderMesh {
    var verts: [V3]
    var normals: [V3]
    var uv: [SIMD2<Float>]
    var color: [V3]
    var joints: [SIMD4<UInt16>]
    var weights: [SIMD4<Float>]
    var faces: [Tri]
}

func splitByFaceSlot(_ m: Monster, lod: LOD? = nil) -> RenderMesh {
    let verts = lod?.verts ?? m.verts
    let faces = lod?.faces ?? m.faces
    let normals = lod?.normals ?? m.normals
    let slot: [Int]
    let joints: [SIMD4<UInt16>]
    let weights: [SIMD4<Float>]
    if let l = lod {
        slot = m.slotsFor(l.verts)
        (joints, weights) = m.weightsFor(l.verts, l.faces)
    } else {
        slot = m.slot
        joints = m.joints
        weights = m.weights
    }
    if let tex = m.texture { return splitByTexture(tex, verts, faces, normals, joints, weights) }
    let ns = max(m.colors.count, Slot.allCases.count)
    var map: [Int: Int32] = [:]
    var out = RenderMesh(verts: [], normals: [], uv: [], color: [], joints: [], weights: [], faces: [])
    for t in faces {
        let a = slot[Int(t.x)], b = slot[Int(t.y)], c = slot[Int(t.z)]
        let fs = b == c ? b : a
        var nt = Tri(0, 0, 0)
        for k in 0..<3 {
            let v = Int(t[k])
            let key = v * ns + fs
            if let e = map[key] {
                nt[k] = e
            } else {
                let id = Int32(out.verts.count)
                map[key] = id
                out.verts.append(verts[v])
                out.normals.append(normals[v])
                out.uv.append(slotUV(fs))
                out.color.append(m.colors[fs])
                out.joints.append(joints[v])
                out.weights.append(weights[v])
                nt[k] = id
            }
        }
        out.faces.append(nt)
    }
    return out
}

/// Texture path: faces are split into front/back projection; UVs from the projection.
func splitByTexture(_ tex: TextureAtlas, _ verts: [V3], _ faces: [Tri], _ normals: [V3],
                    _ joints: [SIMD4<UInt16>], _ weights: [SIMD4<Float>]) -> RenderMesh {
    var map: [Int: Int32] = [:]
    var out = RenderMesh(verts: [], normals: [], uv: [], color: [], joints: [], weights: [], faces: [])
    for t in faces {
        let c = (verts[Int(t.x)] + verts[Int(t.y)] + verts[Int(t.z)]) / 3
        let back = tex.behind(c)
        var nt = Tri(0, 0, 0)
        for k in 0..<3 {
            let v = Int(t[k])
            let key = v * 2 + (back ? 1 : 0)
            if let e = map[key] {
                nt[k] = e
            } else {
                let id = Int32(out.verts.count)
                map[key] = id
                let uv = tex.uvOf(verts[v], back)
                out.verts.append(verts[v])
                out.normals.append(normals[v])
                out.uv.append(uv)
                out.color.append(tex.sample(uv))
                out.joints.append(joints[v])
                out.weights.append(weights[v])
                nt[k] = id
            }
        }
        out.faces.append(nt)
    }
    return out
}

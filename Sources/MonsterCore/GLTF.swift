import Foundation
import simd

/// Ramer-Douglas-Peucker keyframe reduction (linear interpolation, vector values)
func rdpKeep(_ times: [Float], _ vals: [[Float]], tol: Float) -> [Int] {
    let n = times.count
    if n <= 2 { return Array(0..<n) }
    var constant = true
    for v in vals where zip(v, vals[0]).contains(where: { abs($0 - $1) >= tol }) { constant = false; break }
    if constant { return [0] }
    var keep = [Bool](repeating: false, count: n)
    keep[0] = true
    keep[n - 1] = true
    var stack = [(0, n - 1)]
    while let (a, b) = stack.popLast() {
        if b - a < 2 { continue }
        var worst: Float = 0
        var wi = -1
        for i in (a + 1)..<b {
            let t = (times[i] - times[a]) / (times[b] - times[a])
            var err: Float = 0
            for c in 0..<vals[i].count {
                let interp = vals[a][c] + (vals[b][c] - vals[a][c]) * t
                err = max(err, abs(vals[i][c] - interp))
            }
            if err > worst { worst = err; wi = i }
        }
        if worst > tol {
            keep[wi] = true
            stack.append((a, wi))
            stack.append((wi, b))
        }
    }
    return keep.indices.filter { keep[$0] }
}

private final class GLBBuffer {
    var data = Data()
    var views: [[String: Any]] = []
    var accessors: [[String: Any]] = []

    func align() { while data.count % 4 != 0 { data.append(0) } }

    func view(_ raw: Data, target: Int? = nil) -> Int {
        align()
        var v: [String: Any] = ["buffer": 0, "byteOffset": data.count, "byteLength": raw.count]
        if let t = target { v["target"] = t }
        data.append(raw)
        views.append(v)
        return views.count - 1
    }

    func floats(_ a: [Float], comps: Int, type: String, target: Int? = nil, minmax: Bool = false) -> Int {
        let raw = a.withUnsafeBufferPointer { Data(buffer: $0) }
        var acc: [String: Any] = ["bufferView": view(raw, target: target), "componentType": 5126,
                                  "count": a.count / comps, "type": type]
        if minmax {
            var lo = [Float](repeating: .infinity, count: comps), hi = [Float](repeating: -.infinity, count: comps)
            for i in 0..<(a.count / comps) {
                for c in 0..<comps {
                    lo[c] = min(lo[c], a[i * comps + c])
                    hi[c] = max(hi[c], a[i * comps + c])
                }
            }
            acc["min"] = lo.map { Double($0) }
            acc["max"] = hi.map { Double($0) }
        }
        accessors.append(acc)
        return accessors.count - 1
    }

    func ints<T: FixedWidthInteger>(_ a: [T], ctype: Int, comps: Int, type: String, target: Int? = nil) -> Int {
        let raw = a.withUnsafeBufferPointer { Data(buffer: $0) }
        accessors.append(["bufferView": view(raw, target: target), "componentType": ctype, "count": a.count / comps,
                          "type": type])
        return accessors.count - 1
    }
}

/// Writes a GLB: skinned mesh, palette texture (+emission), skeleton, all baked clips, spec in extras.
@discardableResult
func writeGLB(_ url: URL, _ m: Monster, baked: [BakedClip], lod: LOD? = nil) throws -> [String: Int] {
    let mm = splitByFaceSlot(m, lod: lod)
    let B = GLBBuffer()
    let nb = m.bones.count
    let ARRAY = 34962, ELEM = 34963
    var pos: [Float] = [], nrm: [Float] = [], uv: [Float] = [], wts: [Float] = []
    var jnt8: [UInt8] = [], jnt16: [UInt16] = []
    for i in 0..<mm.verts.count {
        pos += [mm.verts[i].x, mm.verts[i].y, mm.verts[i].z]
        let n = unit(mm.normals[i])
        nrm += [n.x, n.y, n.z]
        uv += [mm.uv[i].x, mm.uv[i].y]
        let w = mm.weights[i]
        wts += [w.x, w.y, w.z, w.w]
        let j = mm.joints[i]
        if nb < 256 { jnt8 += [UInt8(j.x), UInt8(j.y), UInt8(j.z), UInt8(j.w)] } else { jnt16 += [j.x, j.y, j.z, j.w] }
    }
    var attrs: [String: Any] = [
        "POSITION": B.floats(pos, comps: 3, type: "VEC3", target: ARRAY, minmax: true),
        "NORMAL": B.floats(nrm, comps: 3, type: "VEC3", target: ARRAY),
        "TEXCOORD_0": B.floats(uv, comps: 2, type: "VEC2", target: ARRAY),
        "WEIGHTS_0": B.floats(wts, comps: 4, type: "VEC4", target: ARRAY),
    ]
    attrs["JOINTS_0"] = nb < 256 ? B.ints(jnt8, ctype: 5121, comps: 4, type: "VEC4", target: ARRAY)
        : B.ints(jnt16, ctype: 5123, comps: 4, type: "VEC4", target: ARRAY)
    let indicesAcc: Int
    if mm.verts.count < 65536 {
        indicesAcc = B.ints(mm.faces.flatMap { [UInt16($0.x), UInt16($0.y), UInt16($0.z)] }, ctype: 5123, comps: 1,
                            type: "SCALAR", target: ELEM)
    } else {
        indicesAcc = B.ints(mm.faces.flatMap { [UInt32($0.x), UInt32($0.y), UInt32($0.z)] }, ctype: 5125, comps: 1,
                            type: "SCALAR", target: ELEM)
    }
    let W = PAL_GRID * PAL_CELL
    let baseImage: Data = m.texture.map { pngData(rgba: $0.rgba, width: $0.w, height: $0.h) }
        ?? pngData(rgba: paletteImage(m.colors), width: W, height: W)
    var images: [[String: Any]] = [["bufferView": B.view(baseImage), "mimeType": "image/png",
                                    "name": m.texture == nil ? "palette" : "projection"]]
    var textures: [[String: Any]] = [["source": 0, "sampler": 0]]
    let mat = m.material
    var material: [String: Any] = [
        "name": "\(m.spec.name)_toon",
        "pbrMetallicRoughness": ["baseColorTexture": ["index": 0], "metallicFactor": Double(mat.metal),
                                 "roughnessFactor": Double(mat.rough),
                                 "baseColorFactor": [1.0, 1.0, 1.0, Double(mat.alpha)]],
        "alphaMode": mat.alpha < 1 ? "BLEND" : "OPAQUE",
        "extras": ["monsterforge_material": m.spec.material, "pattern": mat.pattern, "rim": Double(mat.rim)],
    ]
    if m.emissive.contains(where: { simd_length($0) > 0 }) {
        images.append(["bufferView": B.view(pngData(rgba: paletteImage(m.emissive), width: W, height: W)),
                       "mimeType": "image/png", "name": "emission"])
        textures.append(["source": 1, "sampler": 0])
        material["emissiveTexture"] = ["index": 1]
        material["emissiveFactor"] = [1.0, 1.0, 1.0]
    }
    // nodes: 0 root, 1 mesh, 2.. joints
    let J0 = 2
    var nodes: [[String: Any]] = [["name": m.spec.name, "children": [1, J0]], ["name": "Body", "mesh": 0, "skin": 0]]
    let pidx = m.bones.map { b in b.parent.flatMap { p in m.boneNames.firstIndex(of: p) } ?? -1 }
    for (i, b) in m.bones.enumerated() {
        let t = pidx[i] >= 0 ? b.head - m.bones[pidx[i]].head : b.head
        var nd: [String: Any] = ["name": b.name, "translation": [Double(t.x), Double(t.y), Double(t.z)]]
        let kids = pidx.indices.filter { pidx[$0] == i }.map { J0 + $0 }
        if !kids.isEmpty { nd["children"] = kids }
        nodes.append(nd)
    }
    var ibm: [Float] = []
    for b in m.bones {  // column-major 4x4: identity with translation -head
        ibm += [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -b.head.x, -b.head.y, -b.head.z, 1]
    }
    let ibmAcc = B.floats(ibm, comps: 16, type: "MAT4")
    var animations: [[String: Any]] = []
    for clip in baked {
        var samplers: [[String: Any]] = []
        var channels: [[String: Any]] = []
        func add(_ node: Int, _ path: String, _ vals: [[Float]], tol: Float) {
            let keep = rdpKeep(clip.times, vals, tol: tol)
            let ti = B.floats(keep.map { clip.times[$0] }, comps: 1, type: "SCALAR", minmax: true)
            let comps = vals[0].count
            let vi = B.floats(keep.flatMap { vals[$0] }, comps: comps, type: comps == 4 ? "VEC4" : "VEC3")
            samplers.append(["input": ti, "output": vi, "interpolation": "LINEAR"])
            channels.append(["sampler": samplers.count - 1, "target": ["node": node, "path": path]])
        }
        for i in 0..<nb {
            add(J0 + i, "rotation", clip.frames.map { let q = $0.q[i].vector; return [q.x, q.y, q.z, q.w] }, tol: 0.0015)
            if i == 0 { add(J0, "translation", clip.frames.map { [$0.t[0].x, $0.t[0].y, $0.t[0].z] }, tol: 0.0008) }
            if clip.frames.contains(where: { simd_length($0.s[i] - V3(1, 1, 1)) > 1e-4 }) {
                add(J0 + i, "scale", clip.frames.map { [$0.s[i].x, $0.s[i].y, $0.s[i].z] }, tol: 0.0008)
            }
        }
        animations.append(["name": clip.name, "samplers": samplers, "channels": channels, "extras": ["loop": clip.loop]])
    }
    let specJSON = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(m.spec))) ?? [:]
    var gl: [String: Any] = [
        "asset": ["version": "2.0", "generator": "MonsterForge iOS"],
        "scene": 0,
        "scenes": [["nodes": [0], "extras": ["monsterforge_spec": specJSON]]],
        "nodes": nodes,
        "meshes": [["name": "Body", "primitives": [["attributes": attrs, "indices": indicesAcc, "material": 0]]]],
        "skins": [["inverseBindMatrices": ibmAcc, "joints": (0..<nb).map { J0 + $0 }, "skeleton": J0, "name": "Armature"]],
        "materials": [material],
        "textures": textures,
        "images": images,
        "samplers": [m.texture == nil ? ["magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071]
                                      : ["magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071]],
    ]
    if !animations.isEmpty { gl["animations"] = animations }
    B.align()
    gl["accessors"] = B.accessors
    gl["bufferViews"] = B.views
    gl["buffers"] = [["byteLength": B.data.count]]
    var js = try JSONSerialization.data(withJSONObject: gl, options: [])
    while js.count % 4 != 0 { js.append(0x20) }
    var out = Data()
    func u32(_ v: Int) { var x = UInt32(v).littleEndian; out.append(Data(bytes: &x, count: 4)) }
    u32(0x4654_6C67)
    u32(2)
    u32(12 + 8 + js.count + 8 + B.data.count)
    u32(js.count)
    u32(0x4E4F_534A)
    out.append(js)
    u32(B.data.count)
    u32(0x004E_4942)
    out.append(B.data)
    try out.write(to: url)
    return ["vertices": mm.verts.count, "triangles": mm.faces.count, "bones": nb, "bytes": out.count,
            "animations": animations.count]
}

func readSpecFromGLB(_ url: URL) -> Spec? {
    guard let d = try? Data(contentsOf: url), d.count > 20 else { return nil }
    let jl = Int(d.subdata(in: 12..<16).withUnsafeBytes { $0.load(as: UInt32.self) })
    guard let js = try? JSONSerialization.jsonObject(with: d.subdata(in: 20..<(20 + jl))) as? [String: Any],
          let scenes = js["scenes"] as? [[String: Any]], let ex = scenes.first?["extras"] as? [String: Any],
          let spec = ex["monsterforge_spec"],
          let sd = try? JSONSerialization.data(withJSONObject: spec) else { return nil }
    return try? JSONDecoder().decode(Spec.self, from: sd)
}

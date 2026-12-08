import Foundation
setvbuf(stdout, nil, _IONBF, 0)  // keep the log complete if a build crashes
if let m = ProcessInfo.processInfo.environment["MF_DEPTH_MODEL"] { MFDepthModelURL = URL(fileURLWithPath: m) }
if let m = ProcessInfo.processInfo.environment["MF_SHAPE_MODEL_DIR"] { MFShapeModelDir = URL(fileURLWithPath: m, isDirectory: true) }

// macOS command-line harness for CI: generates monsters with the exact same code as the iOS app
// and writes GLB + JSON so they can be validated independently.
// usage: mfcli <outdir> [quality]
let args = CommandLine.arguments
let out = URL(fileURLWithPath: args.count > 1 ? args[1] : "cli_out")
let quality = Quality(rawValue: args.count > 2 ? args[2] : "medium") ?? .medium
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

var specs: [Spec] = BodyType.templates.map { Spec.make($0, seed: 1, name: "test_\($0.rawValue)") }
let (fire, understood) = specFromText("赤い炎のドラゴン 長い尻尾 凶暴", seed: 3, name: "fire_dragon")
print("text ->", understood.joined(separator: " / "))
specs.append(fire)
specs.append(evolve(fire, stage: 3))
specs.append(breed(specs[0], specs[3], seed: 5))
specs.append(contentsOf: colorVariants(specs[0], n: 2))
specs.append(randomize(Spec.make(.insect, seed: 9), seed: 9, amount: 0.5))
specs.append(Spec.make(.insect, seed: 2, name: "spider", overrides: ["leg_pairs": 4, "pattern": 1]))
specs.append(Spec.make(.quadruped, seed: 4, name: "stripes", overrides: ["pattern": 2]))

// image -> 3D tests (original test drawings in tests/images)
MFImageDirectory = URL(fileURLWithPath: args.count > 3 ? args[3] : "tests/images")
specs.append(imageSpec(name: "img_front_only", front: "mossbun_front.png"))
specs.append(imageSpec(name: "img_front_side_back", front: "mossbun_front.png", side: "mossbun_side.png",
                       back: "mossbun_back.png"))
// glossy three views (big highlight on every view): the body colour must stay the mid tone
// user's angel (three views, big feathered wings, long dress)
specs.append(imageSpec(name: "user_angel", front: "user_angel_front.png", side: "user_angel_side.png",
                       back: "user_angel_back.png", params: ["raw": 1], hint: "翼 二足"))
specs.append(imageSpec(name: "user_angel_marked", front: "user_angel_front.png", side: "user_angel_side.png",
                       back: "user_angel_back.png", params: ["raw": 1], hint: "翼", marks: [
    ImageMark(kind: "wing", points: [[0.43, 0.37], [0.38, 0.24], [0.28, 0.13], [0.17, 0.065], [0.09, 0.07], [0.08, 0.17]]),
    ImageMark(kind: "wing", points: [[0.57, 0.37], [0.62, 0.24], [0.72, 0.13], [0.83, 0.065], [0.91, 0.07], [0.92, 0.17]]),
    ImageMark(kind: "arm", points: [[0.60, 0.39], [0.635, 0.45], [0.68, 0.49], [0.78, 0.47]]),
    ImageMark(kind: "arm", points: [[0.45, 0.40], [0.455, 0.48], [0.42, 0.44], [0.39, 0.39]]),
    ImageMark(kind: "ball", points: [[0.358, 0.342], [0.432, 0.342]])]))
specs.append(imageSpec(name: "user_angel_front_only", front: "user_angel_front.png", params: ["raw": 1], hint: "翼 二足"))
specs.append(imageSpec(name: "img_gloss3", front: "glossblob_front.png", side: "glossblob_side.png",
                       back: "glossblob_back.png"))
specs.append(imageSpec(name: "img_gloss3_raw", front: "glossblob_front.png", side: "glossblob_side.png",
                       back: "glossblob_back.png", params: ["raw": 1]))
specs.append(imageSpec(name: "img_thin", front: "mossbun_front.png", params: ["thickness": 0.6, "roundness": 0.5,
                                                                              "colors": 6]))

specs.append(imageSpec(name: "img_shaded_delit", front: "emberpup_front.png"))
specs.append(imageSpec(name: "img_mochi", front: "mochibun_front.png"))
specs.append(imageSpec(name: "img_round_bottom", front: "bobbin_front.png"))
specs.append(imageSpec(name: "img_pixel_art", front: "bobbin_pixel.png"))
specs.append(imageSpec(name: "img_rimshine", front: "rimshine_front.png"))
specs.append(imageSpec(name: "img_underside", front: "pebble_front.png"))
specs.append(imageSpec(name: "img_ragged", front: "ragged_front.png"))
specs.append(imageSpec(name: "img_patterns", front: "spotty_front.png"))
specs.append(imageSpec(name: "img_limbs", front: "limby_front.png"))
specs.append(imageSpec(name: "img_tentacles", front: "tentacle_front.png"))
specs.append(imageSpec(name: "img_wings", front: "winged_front.png"))
specs.append(imageSpec(name: "img_wings_said_none", front: "winged_front.png", hint: "翼なし、腕がある"))
specs.append(imageSpec(name: "img_limbs_quad", front: "limby_front.png", hint: "4本足の獣"))
specs.append(imageSpec(name: "img_tentacles_insect", front: "tentacle_front.png", hint: "6本足の虫"))
specs.append(imageSpec(name: "img_limbs_said_tentacles", front: "limby_front.png", hint: "触手"))
specs.append(imageSpec(name: "img_tight_small", front: "tightcrop_small.png"))
specs.append(imageSpec(name: "img_jelly_auto", front: "jelly_cross.png"))
// the user's free-material samples, with the parts marked as they would be in the app
specs.append(imageSpec(name: "user_gargoyle", front: "user_gargoyle.png", params: ["raw": 1], hint: "4本足、翼、尻尾", marks: [
    ImageMark(kind: "wing", points: [[0.3516, 0.3613], [0.3281, 0.2344], [0.293, 0.1562], [0.2148, 0.2051], [0.1367, 0.332], [0.0879, 0.498]]),
    ImageMark(kind: "wing", points: [[0.6484, 0.3613], [0.6719, 0.2344], [0.707, 0.1562], [0.7852, 0.2051], [0.8633, 0.332], [0.9121, 0.498]]),
    ImageMark(kind: "top", points: [[0.4336, 0.3711], [0.4297, 0.3281], [0.4453, 0.2891]]),
    ImageMark(kind: "top", points: [[0.5664, 0.3711], [0.5703, 0.3281], [0.5547, 0.2891]]),
    ImageMark(kind: "leg", points: [[0.332, 0.4199], [0.2441, 0.5469], [0.2246, 0.6641], [0.2148, 0.752], [0.2051, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.668, 0.4199], [0.7559, 0.5469], [0.7754, 0.6641], [0.7852, 0.752], [0.7949, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.4336, 0.5859], [0.3555, 0.6289], [0.3809, 0.7031], [0.4004, 0.7812]]),
    ImageMark(kind: "leg", points: [[0.5664, 0.5859], [0.6445, 0.6289], [0.6191, 0.7031], [0.5996, 0.7812]]),
    ImageMark(kind: "tail", points: [[0.6641, 0.6836], [0.7812, 0.6875], [0.8887, 0.6445], [0.9082, 0.5859], [0.8594, 0.5625]])]))
specs.append(imageSpec(name: "user_gargX_nowd", front: "user_gargoyle.png", params: ["raw": 1, "wingDepth": 0], hint: "4本足、翼、尻尾", marks: [
    ImageMark(kind: "wing", points: [[0.3516, 0.3613], [0.3281, 0.2344], [0.293, 0.1562], [0.2148, 0.2051], [0.1367, 0.332], [0.0879, 0.498]]),
    ImageMark(kind: "wing", points: [[0.6484, 0.3613], [0.6719, 0.2344], [0.707, 0.1562], [0.7852, 0.2051], [0.8633, 0.332], [0.9121, 0.498]]),
    ImageMark(kind: "top", points: [[0.4336, 0.3711], [0.4297, 0.3281], [0.4453, 0.2891]]),
    ImageMark(kind: "top", points: [[0.5664, 0.3711], [0.5703, 0.3281], [0.5547, 0.2891]]),
    ImageMark(kind: "leg", points: [[0.332, 0.4199], [0.2441, 0.5469], [0.2246, 0.6641], [0.2148, 0.752], [0.2051, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.668, 0.4199], [0.7559, 0.5469], [0.7754, 0.6641], [0.7852, 0.752], [0.7949, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.4336, 0.5859], [0.3555, 0.6289], [0.3809, 0.7031], [0.4004, 0.7812]]),
    ImageMark(kind: "leg", points: [[0.5664, 0.5859], [0.6445, 0.6289], [0.6191, 0.7031], [0.5996, 0.7812]]),
    ImageMark(kind: "tail", points: [[0.6641, 0.6836], [0.7812, 0.6875], [0.8887, 0.6445], [0.9082, 0.5859], [0.8594, 0.5625]])]))
specs.append(imageSpec(name: "user_gargX_noshape", front: "user_gargoyle.png", params: ["raw": 1, "shapeAI": 0], hint: "4本足、翼、尻尾", marks: [
    ImageMark(kind: "wing", points: [[0.3516, 0.3613], [0.3281, 0.2344], [0.293, 0.1562], [0.2148, 0.2051], [0.1367, 0.332], [0.0879, 0.498]]),
    ImageMark(kind: "wing", points: [[0.6484, 0.3613], [0.6719, 0.2344], [0.707, 0.1562], [0.7852, 0.2051], [0.8633, 0.332], [0.9121, 0.498]]),
    ImageMark(kind: "top", points: [[0.4336, 0.3711], [0.4297, 0.3281], [0.4453, 0.2891]]),
    ImageMark(kind: "top", points: [[0.5664, 0.3711], [0.5703, 0.3281], [0.5547, 0.2891]]),
    ImageMark(kind: "leg", points: [[0.332, 0.4199], [0.2441, 0.5469], [0.2246, 0.6641], [0.2148, 0.752], [0.2051, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.668, 0.4199], [0.7559, 0.5469], [0.7754, 0.6641], [0.7852, 0.752], [0.7949, 0.8301]]),
    ImageMark(kind: "leg", points: [[0.4336, 0.5859], [0.3555, 0.6289], [0.3809, 0.7031], [0.4004, 0.7812]]),
    ImageMark(kind: "leg", points: [[0.5664, 0.5859], [0.6445, 0.6289], [0.6191, 0.7031], [0.5996, 0.7812]]),
    ImageMark(kind: "tail", points: [[0.6641, 0.6836], [0.7812, 0.6875], [0.8887, 0.6445], [0.9082, 0.5859], [0.8594, 0.5625]])]))
specs.append(imageSpec(name: "user_demon", front: "user_demon.png", params: ["raw": 1], hint: "二足、翼、尻尾", marks: [
    ImageMark(kind: "wing", points: [[0.3984, 0.4219], [0.3594, 0.2734], [0.332, 0.1367], [0.2344, 0.2148], [0.1367, 0.332], [0.0859, 0.4297]]),
    ImageMark(kind: "wing", points: [[0.6016, 0.4219], [0.6406, 0.2734], [0.668, 0.1367], [0.7656, 0.2148], [0.8633, 0.332], [0.9141, 0.4297]]),
    ImageMark(kind: "top", points: [[0.4375, 0.3125], [0.4297, 0.2734], [0.4297, 0.2422]]),
    ImageMark(kind: "top", points: [[0.5625, 0.3125], [0.5703, 0.2734], [0.5703, 0.2422]]),
    ImageMark(kind: "arm", points: [[0.4219, 0.4492], [0.3516, 0.5], [0.2812, 0.5547], [0.2344, 0.5859], [0.2148, 0.625]]),
    ImageMark(kind: "arm", points: [[0.5781, 0.4492], [0.6562, 0.5], [0.7188, 0.5312], [0.75, 0.5664], [0.7617, 0.6055]]),
    ImageMark(kind: "leg", points: [[0.4688, 0.6172], [0.4062, 0.6836], [0.3984, 0.7422], [0.3906, 0.8008], [0.3594, 0.8516]]),
    ImageMark(kind: "leg", points: [[0.5391, 0.6172], [0.5938, 0.6836], [0.6094, 0.75], [0.6328, 0.8203], [0.6719, 0.8672]]),
    ImageMark(kind: "tail", points: [[0.5703, 0.6562], [0.6445, 0.7227], [0.7422, 0.7539], [0.8281, 0.7266], [0.8516, 0.6562], [0.8359, 0.6172]])]))
specs.append(imageSpec(name: "user_octopus_auto", front: "user_octopus.png", params: ["raw": 1], hint: "触手"))
specs.append(imageSpec(name: "user_octopus", front: "user_octopus.png", params: ["raw": 1], hint: "触手", marks: [
    ImageMark(kind: "tentacle", points: [[0.2778, 0.4917], [0.1944, 0.5472], [0.1667, 0.6194], [0.1944, 0.6861], [0.2306, 0.7139]]),
    ImageMark(kind: "tentacle", points: [[0.3972, 0.4722], [0.35, 0.5639], [0.3139, 0.6389], [0.3333, 0.6944], [0.3611, 0.75], [0.3528, 0.8333]]),
    ImageMark(kind: "tentacle", points: [[0.4333, 0.5083], [0.3972, 0.6028], [0.4167, 0.6944], [0.4389, 0.7306]]),
    ImageMark(kind: "tentacle", points: [[0.4806, 0.4722], [0.4917, 0.6028], [0.5194, 0.6944], [0.5, 0.8056], [0.4528, 0.8417], [0.4722, 0.8694]]),
    ImageMark(kind: "tentacle", points: [[0.575, 0.4722], [0.6111, 0.5833], [0.6472, 0.6472], [0.675, 0.6944], [0.6472, 0.7861]]),
    ImageMark(kind: "tentacle", points: [[0.6667, 0.4917], [0.7417, 0.5361], [0.7778, 0.6028], [0.7306, 0.6583], [0.7861, 0.7222], [0.8139, 0.7583]]),
    ImageMark(kind: "tentacle", points: [[0.7583, 0.5], [0.8333, 0.5194], [0.8694, 0.4917], [0.825, 0.4361], [0.8056, 0.425]])]))
specs.append(imageSpec(name: "user_gargoyle_auto", front: "user_gargoyle.png"))
specs.append(imageSpec(name: "user_demon_auto", front: "user_demon.png"))
specs.append(imageSpec(name: "img_jelly_marked", front: "jelly_cross.png", marks: [
    ImageMark(kind: "tentacle", points: [[0.2857, 0.4041], [0.2763, 0.493], [0.2613, 0.5818], [0.2364, 0.6706], [0.1991, 0.7594], [0.1497, 0.8483], [0.0908, 0.9371], [0.027, 1.0259]]),
    ImageMark(kind: "tentacle", points: [[0.4138, 0.4041], [0.4012, 0.5078], [0.3762, 0.6114], [0.3393, 0.715], [0.2936, 0.8187], [0.2441, 0.9223], [0.1964, 1.0259], [0.1558, 1.1295]]),
    ImageMark(kind: "tentacle", points: [[0.4944, 0.4041], [0.4957, 0.493], [0.489, 0.5818], [0.4795, 0.6706], [0.4728, 0.7594], [0.4741, 0.8483], [0.4869, 0.9371], [0.5122, 1.0259]]),
    ImageMark(kind: "tentacle", points: [[0.5239, 0.4041], [0.489, 0.5078], [0.458, 0.6114], [0.4357, 0.715], [0.4253, 0.8187], [0.4274, 0.9223], [0.4401, 1.0259], [0.4592, 1.1295]]),
    ImageMark(kind: "tentacle", points: [[0.5455, 0.4041], [0.5435, 0.493], [0.5537, 0.5818], [0.5762, 0.6706], [0.6087, 0.7594], [0.6467, 0.8483], [0.6846, 0.9371], [0.717, 1.0259]]),
    ImageMark(kind: "tentacle", points: [[0.6097, 0.4041], [0.6489, 0.5078], [0.6973, 0.6114], [0.7503, 0.715], [0.8022, 0.8187], [0.8475, 0.9223], [0.8823, 1.0259], [0.9045, 1.1295]]),
    ImageMark(kind: "tentacle", points: [[0.7278, 0.4041], [0.7956, 0.493], [0.8612, 0.5818], [0.9194, 0.6706], [0.9665, 0.7594], [1.0009, 0.8483], [1.024, 0.9371], [1.0392, 1.0259]])]))
specs.append(imageSpec(name: "img_tight_marked", front: "tightcrop_small.png",
                       marks: [ImageMark(kind: "tail", points: [[0.62, 0.72], [0.77, 0.70], [0.87, 0.61], [0.93, 0.49], [0.97, 0.40]])]))
specs.append(imageSpec(name: "img_mochi_noground", front: "mochibun_front.png", params: ["ground": 0]))
specs.append(imageSpec(name: "img_shaded_raw", front: "emberpup_front.png", params: ["delight": 0]))

var failures = 0
// MF_ONLY=prefix1,prefix2 generates only the matching specs (quick iterations in CI)
if let only = ProcessInfo.processInfo.environment["MF_ONLY"], !only.isEmpty {
    let ps = only.split(separator: ",").map(String.init)
    specs = specs.filter { s in ps.contains { s.name.hasPrefix($0) } }
}
for spec in specs {
    let t0 = Date()
    print("> \(spec.name)")
    let m = buildMonster(spec, quality: quality)
    let rig = Rig(m.bones, kind: m.animKind)
    let baked = bake(rig, fps: quality.fps)
    do {
        let info = try writeGLB(out.appendingPathComponent("\(spec.name).glb"), m, baked: baked)
        for (i, l) in m.lods.enumerated() {
            try writeGLB(out.appendingPathComponent("\(spec.name)_lod\(i + 1).glb"), m, baked: baked, lod: l)
        }
        try JSONEncoder().encode(spec).write(to: out.appendingPathComponent("\(spec.name).json"))
        // round trip: spec embedded in the GLB must decode back
        if readSpecFromGLB(out.appendingPathComponent("\(spec.name).glb")) != spec {
            print("ERROR spec round trip failed for \(spec.name)")
            failures += 1
        }
        if !m.rigSummary.isEmpty { print("  rig \(spec.name) [\(m.animKind.rawValue)]: \(m.rigSummary) bones=\(m.bones.map(\.name).joined(separator: ","))") }
        print(String(format: "%@ %@: %ld verts %ld tris %ld bones %ld clips %.1fs", spec.name, quality.rawValue,
                     info["vertices"]!, info["triangles"]!, info["bones"]!, info["animations"]!,
                     Date().timeIntervalSince(t0)))
    } catch {
        print("ERROR \(spec.name): \(error)")
        failures += 1
    }
}
exit(failures == 0 ? 0 : 1)

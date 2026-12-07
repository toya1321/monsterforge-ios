import Foundation
setvbuf(stdout, nil, _IONBF, 0)  // keep the log complete if a build crashes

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

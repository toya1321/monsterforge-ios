import Foundation
import SwiftUI
import UIKit

/// App state: current spec, generated monster, library on disk, export.
@MainActor
final class Studio: ObservableObject {
    @Published var spec: Spec = Spec.make(.dragon, seed: 1, name: "dragon_1")
    @Published var quality: Quality = .medium
    @Published var monster: Monster?
    @Published var rig: Rig?
    @Published var baked: [BakedClip] = []
    @Published var clip: String = "idle"
    @Published var busy = false
    @Published var message = ""
    @Published var prompt = "赤い炎のドラゴン 長い尻尾"
    @Published var variation: Float = 0.3
    @Published var library: [Spec] = []
    @Published var exportURL: URL?
    @Published var generation = 0  // bumps when a new monster is ready (preview rebuild)
    // image -> 3D
    @Published var imageFront: String?
    @Published var imageSide: String?
    @Published var imageBack: String?
    @Published var thumbFront: UIImage?
    @Published var thumbSide: UIImage?
    @Published var thumbBack: UIImage?
    @Published var useVision = true
    @Published var imageParams: [String: Float] = IMAGE_PARAM_DEFAULTS

    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var libDir: URL { docs.appendingPathComponent("library", isDirectory: true) }
    var exportDir: URL { docs.appendingPathComponent("export", isDirectory: true) }

    init() {
        try? FileManager.default.createDirectory(at: libDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: exportDir, withIntermediateDirectories: true)
        MFImageDirectory = libDir.appendingPathComponent("images", isDirectory: true)
        try? FileManager.default.createDirectory(at: MFImageDirectory, withIntermediateDirectories: true)
        loadLibrary()
    }

    // MARK: editing
    func setBodyType(_ t: BodyType) {
        spec = Spec.make(t, seed: spec.seed, name: "\(t.rawValue)_\(spec.seed)")
    }

    func binding(_ key: String) -> Binding<Float> {
        Binding(get: { self.spec.params[key] ?? SCHEMA_BY_KEY[key]?.def ?? 0 },
                set: { v in
                    var nv = v
                    if SCHEMA_BY_KEY[key]?.isInt == true { nv = v.rounded() }
                    self.spec.params[key] = nv
                })
    }

    func applyText() {
        let (s, understood) = specFromText(prompt, seed: spec.seed)
        spec = s
        message = "解釈: " + understood.joined(separator: " / ")
    }

    func randomizeSpec() {
        let seed = spec.seed + 1
        spec = randomize(Spec.make(spec.bodyType, seed: seed, material: spec.material), seed: seed, amount: variation)
    }

    // MARK: generation
    func generate(_ s: Spec? = nil) {
        if busy { return }
        let target = s ?? spec
        spec = target
        busy = true
        message = "生成中…"
        let q = quality
        Task.detached(priority: .userInitiated) {
            let m = buildMonster(target, quality: q, lods: false)
            let rig = Rig(m.bones, kind: target.bodyType)
            let baked = bake(rig, fps: q.fps)
            await MainActor.run {
                self.monster = m
                self.rig = rig
                self.baked = baked
                self.busy = false
                self.generation += 1
                self.exportURL = nil
                self.message = String(format: "%@: %ld三角形 / ボーン%ld / %.1f秒", m.spec.name, m.faces.count,
                                      m.bones.count, m.buildSeconds)
                self.save(target)
            }
        }
    }

    // MARK: derive
    func variants() {
        let vs = colorVariants(spec, n: 3)
        for v in vs { save(v) }
        generate(vs[0])
    }

    func evolveCurrent(stage: Int) { generate(evolve(spec, stage: stage)) }

    func breedWith(_ other: Spec) { generate(breed(spec, other, seed: spec.seed + other.seed + 1)) }

    // MARK: library
    func save(_ s: Spec) {
        if let d = try? JSONEncoder().encode(s) {
            try? d.write(to: libDir.appendingPathComponent("\(s.name).json"))
        }
        loadLibrary()
    }

    func loadLibrary() {
        let files = (try? FileManager.default.contentsOfDirectory(at: libDir, includingPropertiesForKeys: nil)) ?? []
        library = files.filter { $0.pathExtension == "json" }
            .compactMap { try? JSONDecoder().decode(Spec.self, from: Data(contentsOf: $0)) }
            .sorted { $0.name < $1.name }
    }

    func delete(_ s: Spec) {
        try? FileManager.default.removeItem(at: libDir.appendingPathComponent("\(s.name).json"))
        loadLibrary()
    }

    // MARK: export
    func exportGLB(withLODs: Bool) {
        let s = spec
        let q = quality
        busy = true
        message = "書き出し中…"
        let dir = exportDir
        Task.detached(priority: .userInitiated) {
            let m = buildMonster(s, quality: q, lods: withLODs)
            let rig = Rig(m.bones, kind: s.bodyType)
            let baked = bake(rig, fps: q.fps)
            let url = dir.appendingPathComponent("\(s.name).glb")
            var msg = ""
            do {
                let info = try writeGLB(url, m, baked: baked)
                for (i, l) in m.lods.enumerated() {
                    try writeGLB(dir.appendingPathComponent("\(s.name)_lod\(i + 1).glb"), m, baked: baked, lod: l)
                }
                msg = "書き出し完了: \(s.name).glb (\((info["bytes"] ?? 0) / 1024)KB) ファイルApp > MonsterForge > export"
            } catch {
                msg = "書き出し失敗: \(error.localizedDescription)"
            }
            await MainActor.run {
                self.busy = false
                self.message = msg
                self.exportURL = url
            }
        }
    }
}

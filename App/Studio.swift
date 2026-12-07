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
    @Published var items: [LibraryItem] = []
    @Published var folders: [String] = []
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
    /// one folder per model:  models/[user folder/]<name>/<name>.json, <name>.glb, <name>_lodN.glb
    var modelsDir: URL { docs.appendingPathComponent("models", isDirectory: true) }
    private let fm = FileManager.default

    init() {
        try? fm.createDirectory(at: libDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        MFImageDirectory = libDir.appendingPathComponent("images", isDirectory: true)
        try? fm.createDirectory(at: MFImageDirectory, withIntermediateDirectories: true)
        migrateOldLayout()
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

    // MARK: library (one folder per model, optional user folders)
    private func isModelDir(_ u: URL) -> Bool {
        fm.fileExists(atPath: u.appendingPathComponent("\(u.lastPathComponent).json").path)
    }

    private func subdirs(_ u: URL) -> [URL] {
        ((try? fm.contentsOfDirectory(at: u, includingPropertiesForKeys: [.isDirectoryKey])) ?? [])
            .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
    }

    func modelDir(_ name: String) -> URL {
        items.first(where: { $0.name == name })?.dir ?? modelsDir.appendingPathComponent(name, isDirectory: true)
    }

    func save(_ s: Spec) {
        let dir = modelDir(s.name)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        if let d = try? JSONEncoder().encode(s) {
            try? d.write(to: dir.appendingPathComponent("\(s.name).json"))
        }
        loadLibrary()
    }

    func loadLibrary() {
        var found: [LibraryItem] = []
        var fs: [String] = []
        func read(_ dir: URL, folder: String) {
            let name = dir.lastPathComponent
            guard let d = try? Data(contentsOf: dir.appendingPathComponent("\(name).json")),
                  let spec = try? JSONDecoder().decode(Spec.self, from: d) else { return }
            let glb = fm.fileExists(atPath: dir.appendingPathComponent("\(name).glb").path)
            found.append(LibraryItem(spec: spec, folder: folder, dir: dir, hasGLB: glb))
        }
        for d in subdirs(modelsDir) {
            if isModelDir(d) { read(d, folder: "") } else {
                fs.append(d.lastPathComponent)
                for m in subdirs(d) where isModelDir(m) { read(m, folder: d.lastPathComponent) }
            }
        }
        items = found.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        folders = fs.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        library = items.map(\.spec)
    }

    /// Deletes the model's whole folder (spec, GLB and LODs).
    func delete(_ s: Spec) { deleteModels([s.name]) }

    func deleteModels(_ names: [String]) {
        for n in names { if let it = items.first(where: { $0.name == n }) { try? fm.removeItem(at: it.dir) } }
        loadLibrary()
        message = "\(names.count)体を削除しました"
    }

    static func cleanFolderName(_ raw: String) -> String {
        var n = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        for c in ["/", ":", "\\"] { n = n.replacingOccurrences(of: c, with: "_") }
        while n.hasPrefix(".") { n.removeFirst() }
        return String(n.prefix(60))
    }

    @discardableResult
    func createFolder(_ raw: String) -> String? {
        let n = Studio.cleanFolderName(raw)
        guard !n.isEmpty else { return nil }
        let u = modelsDir.appendingPathComponent(n, isDirectory: true)
        if isModelDir(u) { message = "その名前はモデル名と重なっています"; return nil }
        try? fm.createDirectory(at: u, withIntermediateDirectories: true)
        loadLibrary()
        return n
    }

    /// folder "" = top level (no folder)
    func move(_ names: [String], to folder: String) {
        let base = folder.isEmpty ? modelsDir : modelsDir.appendingPathComponent(folder, isDirectory: true)
        try? fm.createDirectory(at: base, withIntermediateDirectories: true)
        for n in names {
            guard let it = items.first(where: { $0.name == n }), it.folder != folder else { continue }
            let dst = base.appendingPathComponent(n, isDirectory: true)
            if fm.fileExists(atPath: dst.path) { continue }
            try? fm.moveItem(at: it.dir, to: dst)
        }
        loadLibrary()
        message = "\(names.count)体を「\(folder.isEmpty ? "フォルダなし" : folder)」へ移動しました"
    }

    func renameFolder(_ old: String, to raw: String) {
        let n = Studio.cleanFolderName(raw)
        guard !n.isEmpty, n != old else { return }
        let dst = modelsDir.appendingPathComponent(n, isDirectory: true)
        guard !fm.fileExists(atPath: dst.path) else { message = "同じ名前のフォルダがあります"; return }
        try? fm.moveItem(at: modelsDir.appendingPathComponent(old, isDirectory: true), to: dst)
        loadLibrary()
    }

    /// keepModels: move the models out to the top level first, then remove the folder
    func deleteFolder(_ name: String, keepModels: Bool) {
        let inside = items.filter { $0.folder == name }.map(\.name)
        if keepModels { move(inside, to: "") }
        try? fm.removeItem(at: modelsDir.appendingPathComponent(name, isDirectory: true))
        loadLibrary()
        message = keepModels ? "フォルダ「\(name)」を削除しました(モデルは残しました)" : "フォルダ「\(name)」と中の\(inside.count)体を削除しました"
    }

    /// v0.1.x kept specs in library/*.json and GLBs in export/. Move them into per-model folders.
    private func migrateOldLayout() {
        let oldExport = docs.appendingPathComponent("export", isDirectory: true)
        let olds = ((try? fm.contentsOfDirectory(at: libDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "json" }
        for j in olds {
            let name = j.deletingPathExtension().lastPathComponent
            let dir = modelsDir.appendingPathComponent(name, isDirectory: true)
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let dst = dir.appendingPathComponent("\(name).json")
            if !fm.fileExists(atPath: dst.path) { try? fm.moveItem(at: j, to: dst) } else { try? fm.removeItem(at: j) }
        }
        let glbs = ((try? fm.contentsOfDirectory(at: oldExport, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "glb" }
        for g in glbs {
            var name = g.deletingPathExtension().lastPathComponent
            if let r = name.range(of: "_lod", options: .backwards), Int(name[r.upperBound...]) != nil {
                name = String(name[..<r.lowerBound])
            }
            let dir = modelsDir.appendingPathComponent(name, isDirectory: true)
            guard isModelDir(dir) else { continue }  // GLB without a spec: leave it where it is
            let dst = dir.appendingPathComponent(g.lastPathComponent)
            if !fm.fileExists(atPath: dst.path) { try? fm.moveItem(at: g, to: dst) }
        }
        if ((try? fm.contentsOfDirectory(atPath: oldExport.path)) ?? ["x"]).isEmpty { try? fm.removeItem(at: oldExport) }
    }

    // MARK: export
    func exportGLB(withLODs: Bool) {
        let s = spec
        let q = quality
        busy = true
        message = "書き出し中…"
        save(s)  // make sure the model folder exists
        let dir = modelDir(s.name)
        let where_ = (items.first(where: { $0.name == s.name })?.folder).map { $0.isEmpty ? "" : "\($0) > " } ?? ""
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
                msg = "書き出し完了: \(s.name).glb (\((info["bytes"] ?? 0) / 1024)KB) ファイルApp > MonsterForge > models > \(where_)\(s.name)"
            } catch {
                msg = "書き出し失敗: \(error.localizedDescription)"
            }
            await MainActor.run {
                self.busy = false
                self.message = msg
                self.exportURL = url
                self.loadLibrary()
            }
        }
    }
}

struct LibraryItem: Identifiable {
    let spec: Spec
    let folder: String  // "" = no folder
    let dir: URL
    let hasGLB: Bool
    var name: String { spec.name }
    var id: String { spec.name }
}

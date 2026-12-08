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
    /// free-text notes for the image rig ("翼がある", "4本足" …)
    @Published var imageHint: String = ""
    /// what the on-device language model made of the note
    @Published var aiHintNote: String = ""
    /// strokes drawn on the front picture (wing / tail / arm …)
    @Published var imageMarks: [ImageMark] = []

    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    /// Internal data (not shown in the Files app): specs, thumbnails, source images, folder index.
    let dataDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("MonsterForge", isDirectory: true)
    var specsDir: URL { dataDir.appendingPathComponent("specs", isDirectory: true) }
    var thumbsDir: URL { dataDir.appendingPathComponent("thumbs", isDirectory: true) }
    var indexURL: URL { dataDir.appendingPathComponent("folders.json") }
    /// What the Files app shows (Documents): only exported models,
    ///   <フォルダ名 or 未分類>/<モデル名>/<モデル名>.glb, _lodN.glb, .png
    static let unfiled = "未分類"
    private let fm = FileManager.default
    private var index = LibraryIndex()
    /// set by the preview: renders a fixed-angle picture of the current monster
    var thumbnailer: (() -> UIImage?)?

    init() {
        for d in [specsDir, thumbsDir, dataDir.appendingPathComponent("images", isDirectory: true)] {
            try? fm.createDirectory(at: d, withIntermediateDirectories: true)
        }
        MFImageDirectory = dataDir.appendingPathComponent("images", isDirectory: true)
        // on-device depth model bundled with the app (Depth Anything V2 small, Core ML)
        MFDepthModelURL = Bundle.main.url(forResource: "DepthAnythingV2SmallF16", withExtension: "mlmodelc")
        // TripoSR, if the user downloaded it
        let shapeDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Models/triposr", isDirectory: true)
        MFShapeModelDir = shapeModelInstalled(shapeDir) ? shapeDir : nil
        if let d = try? Data(contentsOf: indexURL), let i = try? JSONDecoder().decode(LibraryIndex.self, from: d) { index = i }
        migrate()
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
            let rig = Rig(m.bones, kind: m.animKind)
            let baked = bake(rig, fps: q.fps)
            await MainActor.run {
                self.monster = m
                self.rig = rig
                self.baked = baked
                self.busy = false
                self.generation += 1
                self.exportURL = nil
                self.message = String(format: "%@: %ld三角形 / ボーン%ld / %.1f秒", m.spec.name, m.faces.count,
                                      m.bones.count, m.buildSeconds) + (m.rigSummary.isEmpty ? "" : " (\(m.rigSummary))")
                self.save(target)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { self.saveThumbnail(target.name) }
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
    func exportDir(for name: String) -> URL {
        let f = index.assign[name] ?? ""
        return docs.appendingPathComponent(f.isEmpty ? Studio.unfiled : f, isDirectory: true)
            .appendingPathComponent(name, isDirectory: true)
    }

    func thumbURL(_ name: String) -> URL { thumbsDir.appendingPathComponent("\(name).png") }

    private func saveIndex() {
        if let d = try? JSONEncoder().encode(index) { try? d.write(to: indexURL) }
    }

    func save(_ s: Spec) {
        if let d = try? JSONEncoder().encode(s) {
            try? d.write(to: specsDir.appendingPathComponent("\(s.name).json"))
        }
        loadLibrary()
    }

    func saveThumbnail(_ name: String) {
        guard monster?.spec.name == name, let img = thumbnailer?(), let d = img.pngData() else { return }
        try? d.write(to: thumbURL(name))
        loadLibrary()
    }

    func loadLibrary() {
        let files = ((try? fm.contentsOfDirectory(at: specsDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "json" }
        let specs = files.compactMap { try? JSONDecoder().decode(Spec.self, from: Data(contentsOf: $0)) }
        items = specs.map { sp in
            let f = index.assign[sp.name] ?? ""
            let glb = fm.fileExists(atPath: exportDir(for: sp.name).appendingPathComponent("\(sp.name).glb").path)
            let t = thumbURL(sp.name)
            return LibraryItem(spec: sp, folder: index.folders.contains(f) ? f : "", hasGLB: glb,
                               thumb: fm.fileExists(atPath: t.path) ? t : nil)
        }
        .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        folders = index.folders.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        library = items.map(\.spec)
    }

    /// Deletes the model, its thumbnail and its exported files.
    func delete(_ s: Spec) { deleteModels([s.name]) }

    func deleteModels(_ names: [String]) {
        for n in names {
            try? fm.removeItem(at: specsDir.appendingPathComponent("\(n).json"))
            try? fm.removeItem(at: thumbURL(n))
            try? fm.removeItem(at: exportDir(for: n))
            index.assign[n] = nil
        }
        saveIndex()
        loadLibrary()
        message = "\(names.count)体を削除しました"
    }

    static func cleanName(_ raw: String) -> String {
        var n = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        for c in ["/", ":", "\\", "?", "*", "\"", "<", ">", "|"] { n = n.replacingOccurrences(of: c, with: "_") }
        while n.hasPrefix(".") { n.removeFirst() }
        return String(n.prefix(60))
    }

    @discardableResult
    func createFolder(_ raw: String) -> String? {
        let n = Studio.cleanName(raw)
        guard !n.isEmpty, n != Studio.unfiled else { message = "その名前は使えません"; return nil }
        if !index.folders.contains(n) { index.folders.append(n) }
        try? fm.createDirectory(at: docs.appendingPathComponent(n, isDirectory: true), withIntermediateDirectories: true)
        saveIndex()
        loadLibrary()
        return n
    }

    /// folder "" = 未分類. Exported files move along.
    func move(_ names: [String], to folder: String) {
        for n in names {
            let from = exportDir(for: n)
            index.assign[n] = folder.isEmpty ? nil : folder
            let to = exportDir(for: n)
            if from != to, fm.fileExists(atPath: from.path) {
                try? fm.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? fm.moveItem(at: from, to: to)
            }
        }
        saveIndex()
        loadLibrary()
        message = "\(names.count)体を「\(folder.isEmpty ? Studio.unfiled : folder)」へ移動しました"
    }

    func renameFolder(_ old: String, to raw: String) {
        let n = Studio.cleanName(raw)
        guard !n.isEmpty, n != old, n != Studio.unfiled else { return }
        guard !index.folders.contains(n) else { message = "同じ名前のフォルダがあります"; return }
        let from = docs.appendingPathComponent(old, isDirectory: true), to = docs.appendingPathComponent(n, isDirectory: true)
        if fm.fileExists(atPath: from.path) { try? fm.moveItem(at: from, to: to) }
        index.folders = index.folders.map { $0 == old ? n : $0 }
        for (k, v) in index.assign where v == old { index.assign[k] = n }
        saveIndex()
        loadLibrary()
    }

    func deleteFolder(_ name: String, keepModels: Bool) {
        let inside = items.filter { $0.folder == name }.map(\.name)
        if keepModels { move(inside, to: "") } else { deleteModels(inside) }
        try? fm.removeItem(at: docs.appendingPathComponent(name, isDirectory: true))
        index.folders.removeAll { $0 == name }
        saveIndex()
        loadLibrary()
        message = keepModels ? "フォルダ「\(name)」を削除しました(モデルは\(Studio.unfiled)へ)" : "フォルダ「\(name)」と中の\(inside.count)体を削除しました"
    }

    func renameModel(_ old: String, to raw: String) {
        let n = Studio.cleanName(raw)
        guard !n.isEmpty, n != old else { return }
        guard !items.contains(where: { $0.name == n }) else { message = "同じ名前のモデルがあります"; return }
        guard var sp = items.first(where: { $0.name == old })?.spec else { return }
        let oldExport = exportDir(for: old)
        sp.name = n
        if let d = try? JSONEncoder().encode(sp) { try? d.write(to: specsDir.appendingPathComponent("\(n).json")) }
        try? fm.removeItem(at: specsDir.appendingPathComponent("\(old).json"))
        try? fm.moveItem(at: thumbURL(old), to: thumbURL(n))
        index.assign[n] = index.assign[old]
        index.assign[old] = nil
        saveIndex()
        if fm.fileExists(atPath: oldExport.path) {
            let newExport = exportDir(for: n)
            try? fm.moveItem(at: oldExport, to: newExport)
            for f in (try? fm.contentsOfDirectory(atPath: newExport.path)) ?? [] where f.hasPrefix(old) {
                try? fm.moveItem(at: newExport.appendingPathComponent(f),
                                 to: newExport.appendingPathComponent(n + f.dropFirst(old.count)))
            }
        }
        if spec.name == old { spec.name = n }
        loadLibrary()
        message = "「\(old)」を「\(n)」に変更しました"
    }

    /// A readable, unused default name such as 画像_1207_2149
    func newImageModelName() -> String {
        let f = DateFormatter()
        f.dateFormat = "MMdd_HHmm"
        let base = "画像_" + f.string(from: Date())
        var n = base, i = 2
        while items.contains(where: { $0.name == n }) { n = "\(base)_\(i)"; i += 1 }
        return n
    }

    /// Older versions kept specs/GLBs in Documents (library/, export/, models/). Move them to the new layout.
    private func migrate() {
        let lib = docs.appendingPathComponent("library", isDirectory: true)
        let models = docs.appendingPathComponent("models", isDirectory: true)
        let export = docs.appendingPathComponent("export", isDirectory: true)
        func list(_ u: URL) -> [URL] { (try? fm.contentsOfDirectory(at: u, includingPropertiesForKeys: nil)) ?? [] }
        func isDir(_ u: URL) -> Bool { var d: ObjCBool = false; return fm.fileExists(atPath: u.path, isDirectory: &d) && d.boolValue }
        func takeSpec(_ j: URL) {
            let dst = specsDir.appendingPathComponent(j.lastPathComponent)
            if fm.fileExists(atPath: dst.path) { try? fm.removeItem(at: j) } else { try? fm.moveItem(at: j, to: dst) }
        }
        func takeGLB(_ g: URL, model: String) {
            let dir = exportDir(for: model)
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let dst = dir.appendingPathComponent(g.lastPathComponent)
            if fm.fileExists(atPath: dst.path) { try? fm.removeItem(at: g) } else { try? fm.moveItem(at: g, to: dst) }
        }
        var changed = false
        // v0.1.0-0.1.47: library/*.json, library/images/*, export/*.glb
        for j in list(lib) where j.pathExtension == "json" { takeSpec(j); changed = true }
        for img in list(lib.appendingPathComponent("images")) {
            let dst = MFImageDirectory.appendingPathComponent(img.lastPathComponent)
            if !fm.fileExists(atPath: dst.path) { try? fm.moveItem(at: img, to: dst) }
            changed = true
        }
        for g in list(export) where g.pathExtension == "glb" {
            var name = g.deletingPathExtension().lastPathComponent
            if let r = name.range(of: "_lod", options: .backwards), Int(name[r.upperBound...]) != nil { name = String(name[..<r.lowerBound]) }
            takeGLB(g, model: name); changed = true
        }
        // v0.1.48: models/[folder/]<name>/{<name>.json, *.glb}
        func takeModelDir(_ d: URL, folder: String) {
            let name = d.lastPathComponent
            if !folder.isEmpty { index.assign[name] = folder }
            for f in list(d) {
                if f.pathExtension == "json" { takeSpec(f) } else if f.pathExtension == "glb" { takeGLB(f, model: name) }
            }
            try? fm.removeItem(at: d)
        }
        for d in list(models) where isDir(d) {
            if fm.fileExists(atPath: d.appendingPathComponent("\(d.lastPathComponent).json").path) {
                takeModelDir(d, folder: "")
            } else {
                let f = d.lastPathComponent
                if f != Studio.unfiled && !index.folders.contains(f) { index.folders.append(f) }
                for m in list(d) where isDir(m) { takeModelDir(m, folder: f) }
                try? fm.removeItem(at: d)
            }
            changed = true
        }
        for u in [lib.appendingPathComponent("images"), lib, export, models] where list(u).isEmpty { try? fm.removeItem(at: u) }
        if changed { saveIndex() }
    }

    // MARK: export
    func exportGLB(withLODs: Bool) {
        let s = spec
        let q = quality
        busy = true
        message = "書き出し中…"
        save(s)
        let dir = exportDir(for: s.name)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        if fm.fileExists(atPath: thumbURL(s.name).path) {
            try? fm.removeItem(at: dir.appendingPathComponent("\(s.name).png"))
            try? fm.copyItem(at: thumbURL(s.name), to: dir.appendingPathComponent("\(s.name).png"))
        }
        let where_ = dir.deletingLastPathComponent().lastPathComponent + " > " + s.name
        Task.detached(priority: .userInitiated) {
            let m = buildMonster(s, quality: q, lods: withLODs)
            let rig = Rig(m.bones, kind: m.animKind)
            let baked = bake(rig, fps: q.fps)
            let url = dir.appendingPathComponent("\(s.name).glb")
            var msg = ""
            do {
                let info = try writeGLB(url, m, baked: baked)
                for (i, l) in m.lods.enumerated() {
                    try writeGLB(dir.appendingPathComponent("\(s.name)_lod\(i + 1).glb"), m, baked: baked, lod: l)
                }
                msg = "書き出し完了: \(s.name).glb (\((info["bytes"] ?? 0) / 1024)KB) ファイルApp > MonsterForge > \(where_)"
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
    let folder: String  // "" = 未分類
    let hasGLB: Bool
    let thumb: URL?
    var name: String { spec.name }
    var id: String { spec.name }
}

struct LibraryIndex: Codable {
    var folders: [String] = []
    var assign: [String: String] = [:]  // model name -> folder
}

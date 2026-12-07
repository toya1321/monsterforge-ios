import Foundation
import UIKit

/// Scripted smoke test, enabled with the launch argument -autotest (used by CI on the iOS Simulator).
/// Writes Documents/autotest.log; lines "SHOT n" ask the CI script to take a screenshot.
@MainActor
struct Autotest {
    let studio: Studio
    let setTab: (Int) -> Void
    let setOpts: (PreviewOptions) -> Void
    let opts: () -> PreviewOptions

    var logURL: URL { studio.docs.appendingPathComponent("autotest.log") }

    func log(_ s: String) {
        let line = "\(String(format: "%.1f", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 10000))) \(s)\n"
        if let h = try? FileHandle(forWritingTo: logURL) {
            h.seekToEndOfFile()
            h.write(line.data(using: .utf8)!)
            try? h.close()
        } else {
            try? line.data(using: .utf8)!.write(to: logURL)
        }
    }

    func waitIdle(_ label: String, timeout: Double = 120) async -> Bool {
        let t0 = Date()
        try? await Task.sleep(nanoseconds: 300_000_000)
        while studio.busy {
            if Date().timeIntervalSince(t0) > timeout { log("TIMEOUT \(label)"); return false }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        log("DONE \(label) (\(String(format: "%.1f", Date().timeIntervalSince(t0)))s): \(studio.message)")
        return true
    }

    /// Asks CI for a screenshot and waits until CI confirms (Documents/shot_n.done), max 40 s.
    func shot(_ n: Int, _ what: String) async {
        try? await Task.sleep(nanoseconds: 1_500_000_000)  // let the preview settle
        log("SHOT \(n) \(what)")
        let done = studio.docs.appendingPathComponent("shot_\(n).done")
        let t0 = Date()
        while !FileManager.default.fileExists(atPath: done.path) && Date().timeIntervalSince(t0) < 40 {
            try? await Task.sleep(nanoseconds: 250_000_000)
        }
    }

    func run() async {
        try? FileManager.default.removeItem(at: logURL)
        log("START autotest")
        try? await Task.sleep(nanoseconds: 1_500_000_000)
        // 1. template monster
        setTab(0)
        studio.generate()
        _ = await waitIdle("generate dragon")
        studio.clip = "fly"
        log("monster=\(studio.monster?.spec.name ?? "nil") faces=\(studio.monster?.faces.count ?? -1) clips=\(studio.baked.count)")
        await shot(1, "dragon fly")
        var o = opts()
        o.bones = true
        o.wireframe = true
        setOpts(o)
        await shot(2, "wireframe+bones")
        o.bones = false
        o.wireframe = false
        o.view = 2
        o.viewToken += 1
        setOpts(o)
        // 2. image -> 3D with the bundled sample drawings
        setTab(3)
        studio.loadSamples()
        log("samples front=\(studio.imageFront ?? "nil") side=\(studio.imageSide ?? "nil") back=\(studio.imageBack ?? "nil")")
        studio.generateFromImages()
        _ = await waitIdle("generate from images")
        studio.clip = "jump"
        log("monster=\(studio.monster?.spec.name ?? "nil") faces=\(studio.monster?.faces.count ?? -1)")
        await shot(3, "image monster side view")
        o.view = 0
        o.viewToken += 1
        setOpts(o)
        studio.clip = "joy"
        await shot(4, "image monster joy")
        // 3. export
        studio.exportGLB(withLODs: true)
        _ = await waitIdle("export")
        if let u = studio.exportURL {
            let size = (try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? Int) ?? -1
            log("export \(u.lastPathComponent) bytes=\(size)")
        }
        // 4. Vision cutout availability
        if let url = Bundle.main.url(forResource: "mossbun_front", withExtension: "png"),
           let ui = UIImage(contentsOfFile: url.path), let cg = ui.cgImage {
            log("vision cutout: \(visionCutout(cg) != nil ? "ok" : "unavailable")")
        }
        // 5. derive + library
        setTab(1)
        studio.evolveCurrent(stage: 2)
        _ = await waitIdle("evolve")
        await shot(5, "derive tab")
        setTab(2)
        await shot(6, "library")
        log("library count=\(studio.library.count)")
        // 6. folders: create, move, delete a model, delete the folder (models kept)
        let names = studio.items.prefix(2).map(\.name)
        let f = studio.createFolder("テスト/フォルダ") ?? "?"
        studio.move(names, to: f)
        log("folder \(f): \(studio.items.filter { $0.folder == f }.count) models, folders=\(studio.folders)")
        let glbDir = studio.exportDir(for: studio.spec.name)
        let glbFiles = (try? FileManager.default.contentsOfDirectory(atPath: glbDir.path)) ?? []
        log("model dir \(glbDir.lastPathComponent): \(glbFiles.sorted())")
        await shot(7, "library folders")
        if let victim = names.last {
            let before = studio.items.count
            studio.deleteModels([victim])
            log("delete \(victim): \(before) -> \(studio.items.count)")
        }
        if let first = names.first { studio.renameModel(first, to: "テスト名前") }
        log("renamed: \(studio.items.map(\.name))")
        studio.deleteFolder(f, keepModels: true)
        log("after folder delete: folders=\(studio.folders) count=\(studio.items.count)")
        log("END autotest")
    }
}

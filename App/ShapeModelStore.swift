import Foundation
import SwiftUI

/// Downloads TripoSR (MIT licence, about 436 MB) on request and keeps it in Application Support.
/// The app works without it; with it, the back and side of a monster are guessed by the model.
@MainActor
final class ShapeModelStore: NSObject, ObservableObject, URLSessionDownloadDelegate {
    static let shared = ShapeModelStore()
    @Published var installed = false
    @Published var progress: Double? = nil
    @Published var error: String? = nil

    let dir: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("Models/triposr", isDirectory: true)
    }()
    private var queue: [String] = []
    private var session: URLSession?
    private var doneBytes: Int64 = 0
    private let totalBytes: Double = 436_250_000

    override init() {
        super.init()
        refresh()
    }

    func refresh() {
        installed = shapeModelInstalled(dir)
        MFShapeModelDir = installed ? dir : nil
    }

    func download() {
        guard progress == nil else { return }
        error = nil
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var excl = dir
        var rv = URLResourceValues(); rv.isExcludedFromBackup = true
        try? excl.setResourceValues(rv)
        queue = MFShapeModelFiles.filter { !FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) }
        doneBytes = 0
        progress = 0
        session = URLSession(configuration: .default, delegate: self, delegateQueue: .main)
        next()
    }

    func remove() {
        for f in MFShapeModelFiles { try? FileManager.default.removeItem(at: dir.appendingPathComponent(f)) }
        refresh()
    }

    private func next() {
        guard let f = queue.first, let url = URL(string: MFShapeModelBaseURL + f) else {
            progress = nil; session?.finishTasksAndInvalidate(); session = nil; refresh(); return
        }
        session?.downloadTask(with: url).resume()
    }

    nonisolated func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didWriteData _: Int64,
                                totalBytesWritten: Int64, totalBytesExpectedToWrite _: Int64) {
        MainActor.assumeIsolated {
            progress = min(Double(doneBytes + totalBytesWritten) / totalBytes, 0.999)
        }
    }

    nonisolated func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // the temporary file must be moved before this call returns
        let code = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try? FileManager.default.moveItem(at: location, to: tmp)
        MainActor.assumeIsolated {
            guard let f = queue.first else { return }
            if code == 200 {
                let dst = dir.appendingPathComponent(f)
                try? FileManager.default.removeItem(at: dst)
                do { try FileManager.default.moveItem(at: tmp, to: dst) } catch { self.error = "保存に失敗しました" }
                doneBytes += Int64((try? dst.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
                queue.removeFirst()
                next()
            } else {
                self.error = "ダウンロードに失敗しました (HTTP \(code))"
                progress = nil
            }
        }
    }

    nonisolated func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError err: Error?) {
        guard let err else { return }
        MainActor.assumeIsolated {
            self.error = "ダウンロードに失敗しました: \(err.localizedDescription)"
            progress = nil
        }
    }
}

struct ShapeModelRow: View {
    @ObservedObject var store = ShapeModelStore.shared
    @Binding var enabled: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if store.installed {
                Toggle("AIで裏側・横の形を推定(TripoSR)", isOn: $enabled)
                Text("生成に20〜60秒ほど余分にかかります。").font(.caption2).foregroundStyle(.secondary)
                Button("AIモデルを削除(436MB)", role: .destructive) { store.remove() }.font(.caption)
            } else if let p = store.progress {
                ProgressView(value: p) { Text("立体AIをダウンロード中… \(Int(p * 100))%").font(.caption) }
            } else {
                Button("立体AIをダウンロード(約436MB・Wi-Fi推奨)") { store.download() }
                Text("TripoSR(MITライセンス)。入れると絵に描かれていない背中や横の形をAIが推測します。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
            if let e = store.error { Text(e).font(.caption2).foregroundStyle(.red) }
        }
    }
}

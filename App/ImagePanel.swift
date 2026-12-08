import CoreImage
import PhotosUI
import SwiftUI
import Vision

enum ImageSlot: String { case front, side, back }

/// Background removal with Apple's on-device subject lifting (iOS 17+). Returns nil if unavailable.
func visionCutout(_ cg: CGImage) -> CGImage? {
    let req = VNGenerateForegroundInstanceMaskRequest()
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    do {
        try handler.perform([req])
        guard let obs = req.results?.first else { return nil }
        let pb = try obs.generateMaskedImage(ofInstances: obs.allInstances, from: handler, croppedToInstancesExtent: true)
        let ci = CIImage(cvPixelBuffer: pb)
        return CIContext().createCGImage(ci, from: ci.extent)
    } catch {
        return nil
    }
}

/// Redraw with orientation applied and limit the size.
func normalized(_ ui: UIImage, maxSide: CGFloat = 640) -> UIImage {
    let s = min(1, maxSide / max(ui.size.width, ui.size.height))
    let size = CGSize(width: ui.size.width * s, height: ui.size.height * s)
    let fmt = UIGraphicsImageRendererFormat()
    fmt.scale = 1
    fmt.opaque = false
    return UIGraphicsImageRenderer(size: size, format: fmt).image { _ in ui.draw(in: CGRect(origin: .zero, size: size)) }
}

extension Studio {
    /// Stores the picked image (optionally background-removed) in the image folder and returns its file name.
    func storeImage(_ ui: UIImage, slot: ImageSlot) -> String? {
        let img = normalized(ui)
        var out = img
        var note = ""
        if useVision, let cg = img.cgImage {
            if let cut = visionCutout(cg) {
                out = UIImage(cgImage: cut)
                note = "(背景を自動で切り抜きました)"
            } else {
                note = "(自動切り抜き不可。背景色で判定します)"
            }
        }
        guard let data = out.pngData() else { return nil }
        let name = "\(slot.rawValue)_\(Int(Date().timeIntervalSince1970 * 1000)).png"
        do {
            try data.write(to: MFImageDirectory.appendingPathComponent(name))
        } catch {
            message = "画像の保存に失敗: \(error.localizedDescription)"
            return nil
        }
        message = "\(slot == .front ? "正面" : slot == .side ? "側面" : "背面")画像を設定 \(note)"
        return name
    }

    func setImage(_ ui: UIImage, slot: ImageSlot) {
        guard let name = storeImage(ui, slot: slot) else { return }
        let thumb = UIImage(contentsOfFile: MFImageDirectory.appendingPathComponent(name).path)
        switch slot {
        case .front: imageFront = name; thumbFront = thumb; imageMarks = []  // marks belong to the old picture
        case .side: imageSide = name; thumbSide = thumb
        case .back: imageBack = name; thumbBack = thumb
        }
    }

    func loadSamples() {
        for (slot, file) in [(ImageSlot.front, "mossbun_front"), (.side, "mossbun_side"), (.back, "mossbun_back")] {
            if let url = Bundle.main.url(forResource: file, withExtension: "png"), let ui = UIImage(contentsOfFile: url.path) {
                let keep = useVision
                useVision = false  // samples are already on a plain background
                setImage(ui, slot: slot)
                useVision = keep
            }
        }
    }

    func generateFromImages() {
        guard let f = imageFront else {
            message = "正面画像を選んでください"
            return
        }
        // re-generating from the same picture updates that model instead of adding a new one
        let name = (spec.bodyType == .image && spec.imageFront == f) ? spec.name : newImageModelName()
        let note = imageHint
        if note.trimmingCharacters(in: .whitespaces).isEmpty {
            aiHintNote = ""
            generate(imageSpec(name: name, front: f, side: imageSide, back: imageBack, params: imageParams,
                               marks: imageMarks))
            return
        }
        Task { @MainActor in
            // the note is read by the on-device language model when available; its keywords go first,
            // the original text stays (keyword matching still works on it)
            var hint = note
            if !note.trimmingCharacters(in: .whitespaces).isEmpty {
                message = "補足をAIで読み取り中…"
                if let k = await HintAI.interpret(note) {
                    hint = k + " / " + note
                    aiHintNote = "AIの読み取り: " + k
                } else {
                    aiHintNote = HintAI.available ? "AIの読み取り: 該当なし" : ""
                }
            } else {
                aiHintNote = ""
            }
            generate(imageSpec(name: name, front: f, side: imageSide, back: imageBack, params: imageParams, hint: hint,
                               marks: imageMarks))
        }
    }
}

struct ImagePanel: View {
    @EnvironmentObject var studio: Studio
    @State private var front: PhotosPickerItem?
    @State private var side: PhotosPickerItem?
    @State private var back: PhotosPickerItem?
    @State private var showMarks = false

    var body: some View {
        Form {
            Section {
                pickerRow("正面(必須)", item: $front, thumb: studio.thumbFront)
                pickerRow("側面(任意・右向き)", item: $side, thumb: studio.thumbSide)
                pickerRow("背面(任意)", item: $back, thumb: studio.thumbBack)
                Toggle("背景を自動で切り抜く", isOn: $studio.useVision)
                Toggle("絵の陰影・ハイライトを除去", isOn: Binding(get: { (studio.imageParams["delight"] ?? 1) > 0.5 },
                                                     set: { studio.imageParams["delight"] = $0 ? 1 : 0 }))
                Button("サンプル画像で試す") { studio.loadSamples() }
                if studio.imageSide != nil || studio.imageBack != nil {
                    Button("側面・背面を外す", role: .destructive) {
                        studio.imageSide = nil; studio.thumbSide = nil
                        studio.imageBack = nil; studio.thumbBack = nil
                    }
                }
            } header: {
                Text("B. 参考画像から")
            } footer: {
                Text("無地の背景だと切り抜きが安定します。側面は顔が右を向いた絵にしてください。陰影除去をオンにすると、絵に描かれた影やツヤを取り除いた「素の色」だけをモデルに入れます(光はゲーム側で付ける前提)。")
            }
            Section("形") {
                slider("大きさ", "size", 0.5...2)
                slider("厚み", "thickness", 0.3...2)
                slider("丸み", "roundness", 0...1)
                slider("輪郭のなめらかさ", "smooth", 0.3...2)
                Toggle("底を地面に接地(平らな底)", isOn: Binding(get: { (studio.imageParams["ground"] ?? 1) > 0.5 },
                                                    set: { studio.imageParams["ground"] = $0 ? 1 : 0 }))
                Toggle("AIで奥行きを推定(立体感・部位の前後)", isOn: Binding(get: { (studio.imageParams["depthAI"] ?? 1) > 0.5 },
                                                    set: { studio.imageParams["depthAI"] = $0 ? 1 : 0 }))
                ShapeModelRow(enabled: Binding(get: { (studio.imageParams["shapeAI"] ?? 1) > 0.5 },
                                               set: { studio.imageParams["shapeAI"] = $0 ? 1 : 0 }))
                Toggle("元の絵の色をそのまま使う(描き込みの多い絵は自動でオン)", isOn: Binding(get: { (studio.imageParams["raw"] ?? 0) > 0.5 },
                                                    set: { studio.imageParams["raw"] = $0 ? 1 : 0; studio.imageParams["rawAuto"] = $0 ? 1 : 0 }))
                Toggle("手足・触手にボーンを入れる", isOn: Binding(get: { (studio.imageParams["limbs"] ?? 1) > 0.5 },
                                                    set: { studio.imageParams["limbs"] = $0 ? 1 : 0 }))
                Button {
                    showMarks = true
                } label: {
                    HStack {
                        Label("画像に印を付けて説明(翼・尻尾など)", systemImage: "scribble.variable")
                        Spacer()
                        if !studio.imageMarks.isEmpty { Text("\(studio.imageMarks.count)本").foregroundStyle(.secondary) }
                    }
                }
                .disabled(studio.imageFront == nil)
                VStack(alignment: .leading, spacing: 4) {
                    Text("補足(文章で伝える)").font(.subheadline)
                    TextField("例: 翼がある / 4本足 / 触手 / 腕なし / 虫", text: $studio.imageHint, axis: .vertical)
                        .lineLimit(1...3)
                        .textFieldStyle(.roundedBorder)
                    Text(HintAI.available ? "自由な文章で大丈夫です(端末内のAIが読み取ります)。" : "翼・羽、触手、二足・4本足・6本足(虫)、腕なし・脚なし、翼なし が分かります。")
                        .font(.caption2).foregroundStyle(.secondary)
                    if !studio.aiHintNote.isEmpty {
                        Text(studio.aiHintNote).font(.caption2).foregroundStyle(.blue)
                    }
                }
                slider("色数", "colors", 4...16, step: 1)
            }
            Section {
                Button {
                    studio.generateFromImages()
                } label: {
                    Label("画像から生成", systemImage: "photo.badge.checkmark").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(studio.busy || studio.imageFront == nil)
                ExportButtons()
            } footer: {
                Text("手足・翼・触手は絵の形から自動で見つけてボーンを入れます。違うときは補足の文章か、画像に印を付けて教えてください。")
            }
        }
        .sheet(isPresented: $showMarks) {
            if let f = studio.imageFront, let ui = UIImage(contentsOfFile: MFImageDirectory.appendingPathComponent(f).path) {
                MarkEditor(image: ui, marks: $studio.imageMarks)
            }
        }
        .onChange(of: front) { _, it in load(it, .front) }
        .onChange(of: side) { _, it in load(it, .side) }
        .onChange(of: back) { _, it in load(it, .back) }
    }

    private func load(_ item: PhotosPickerItem?, _ slot: ImageSlot) {
        guard let item else { return }
        Task {
            if let data = try? await item.loadTransferable(type: Data.self), let ui = UIImage(data: data) {
                studio.setImage(ui, slot: slot)
            } else {
                studio.message = "画像を読み込めませんでした"
            }
        }
    }

    private func pickerRow(_ title: String, item: Binding<PhotosPickerItem?>, thumb: UIImage?) -> some View {
        HStack {
            PhotosPicker(selection: item, matching: .images) { Text(title) }
            Spacer()
            if let t = thumb {
                Image(uiImage: t).resizable().scaledToFit().frame(width: 44, height: 44)
                    .background(Color(.tertiarySystemBackground))
            }
        }
    }

    private func slider(_ label: String, _ key: String, _ range: ClosedRange<Float>, step: Float = 0.01) -> some View {
        let b = Binding<Float>(get: { studio.imageParams[key] ?? IMAGE_PARAM_DEFAULTS[key] ?? 1 },
                               set: { studio.imageParams[key] = $0 })
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label).font(.caption)
                Spacer()
                Text(step >= 1 ? "\(Int(b.wrappedValue))" : String(format: "%.2f", b.wrappedValue)).font(.caption.monospacedDigit())
            }
            Slider(value: b, in: range, step: step)
        }
    }
}

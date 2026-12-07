import SwiftUI

@main
struct MonsterForgeApp: App {
    @StateObject private var studio = Studio()
    var body: some Scene {
        WindowGroup { ContentView().environmentObject(studio) }
    }
}

struct ContentView: View {
    @EnvironmentObject var studio: Studio
    @State private var opts = PreviewOptions()
    @State private var tab = 0

    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .top) {
                MonsterPreview(studio: studio, options: opts)
                    .frame(maxWidth: .infinity)
                    .frame(height: UIScreen.main.bounds.height * 0.42)
                    .overlay {
                        if studio.monster == nil && !studio.busy {
                            Text("下の「生成」でモンスターを作成").foregroundStyle(.secondary)
                        }
                    }
                previewToolbar
            }
            clipBar
            Picker("", selection: $tab) {
                Text("作成").tag(0)
                Text("画像").tag(3)
                Text("派生").tag(1)
                Text("ライブラリ").tag(2)
            }
            .pickerStyle(.segmented)
            .padding(.horizontal)
            .padding(.vertical, 6)
            Group {
                switch tab {
                case 0: CreatePanel()
                case 1: DerivePanel()
                case 3: ImagePanel()
                default: LibraryPanel()
                }
            }
            .frame(maxHeight: .infinity)
            statusBar
        }
        .ignoresSafeArea(.keyboard)
        .task {
            if ProcessInfo.processInfo.arguments.contains("-autotest") {
                await Autotest(studio: studio, setTab: { tab = $0 }, setOpts: { opts = $0 }, opts: { opts }).run()
            }
        }
    }

    private var previewToolbar: some View {
        VStack(spacing: 6) {
            HStack(spacing: 6) {
                ForEach([(1, "正面"), (2, "側面"), (3, "背面"), (0, "斜め")], id: \.0) { m, label in
                    chip(label, on: false) {
                        opts.view = m
                        opts.viewToken += 1
                    }
                }
                Spacer()
                if let m = studio.monster {
                    Text("\(m.faces.count)△ \(m.bones.count)骨").font(.caption2.monospacedDigit())
                        .padding(4).background(.thinMaterial, in: RoundedRectangle(cornerRadius: 6))
                }
            }
            HStack(spacing: 6) {
                chip("ワイヤー", on: opts.wireframe) { opts.wireframe.toggle() }
                chip("ボーン", on: opts.bones) { opts.bones.toggle() }
                chip("セル", on: opts.cel) { opts.cel.toggle() }
                chip("素の色", on: opts.unlit) { opts.unlit.toggle() }
                chip(opts.playing ? "停止" : "再生", on: !opts.playing) { opts.playing.toggle() }
                Spacer()
                Image(systemName: "sun.max").font(.caption)
                Slider(value: $opts.lightAngle, in: -180...180).frame(minWidth: 50, maxWidth: 80)
            }
        }
        .padding(8)
    }

    private var clipBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(CLIPS, id: \.name) { c in
                    chip(c.label, on: studio.clip == c.name) { studio.clip = c.name }
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
        }
        .background(Color(.secondarySystemBackground))
    }

    private var statusBar: some View {
        HStack {
            if studio.busy { ProgressView().scaleEffect(0.7) }
            Text(studio.message).font(.caption).lineLimit(2)
            Spacer()
        }
        .padding(.horizontal)
        .padding(.vertical, 4)
        .background(Color(.secondarySystemBackground))
    }
}

func chip(_ label: String, on: Bool, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        Text(label).font(.caption).lineLimit(1).fixedSize().padding(.horizontal, 8).padding(.vertical, 5)
            .background(on ? Color.accentColor : Color(.tertiarySystemBackground), in: Capsule())
            .foregroundStyle(on ? Color.white : Color.primary)
    }
    .buttonStyle(.plain)
}

struct CreatePanel: View {
    @EnvironmentObject var studio: Studio

    var body: some View {
        Form {
            Section("A. テキストから") {
                TextField("例: 青い氷のスライム 斑点", text: $studio.prompt)
                Button("テキストから設定") { studio.applyText() }
            }
            Section("C. パラメータ") {
                Picker("体型", selection: Binding(get: { studio.spec.bodyType }, set: { studio.setBodyType($0) })) {
                    ForEach(BodyType.templates, id: \.self) { Text($0.label).tag($0) }
                }
                Picker("質感", selection: $studio.spec.material) {
                    ForEach(MATERIALS, id: \.self) { Text($0).tag($0) }
                }
                Stepper("シード \(studio.spec.seed)", value: $studio.spec.seed, in: 0...999_999)
                HStack {
                    Text("ランダム量")
                    Slider(value: $studio.variation, in: 0...1)
                }
                Button("ランダム化") { studio.randomizeSpec() }
                TextField("名前", text: $studio.spec.name)
                Picker("品質", selection: $studio.quality) {
                    ForEach(Quality.allCases, id: \.self) { Text($0.label).tag($0) }
                }
                .pickerStyle(.segmented)
            }
            ForEach(SCHEMA_GROUPS, id: \.self) { g in
                Section {
                    DisclosureGroup(g) {
                        ForEach(SCHEMA.filter { $0.group == g }, id: \.key) { d in
                            ParamRow(def: d, value: studio.binding(d.key))
                        }
                    }
                }
            }
            Section {
                Button {
                    studio.generate()
                } label: {
                    Label("生成", systemImage: "wand.and.stars").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(studio.busy)
                ExportButtons()
            }
        }
    }
}

struct ParamRow: View {
    let def: ParamDef
    @Binding var value: Float

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(def.label).font(.caption)
                Spacer()
                Text(def.isInt ? "\(Int(value))" : String(format: "%.2f", value)).font(.caption.monospacedDigit())
            }
            Slider(value: $value, in: def.min...def.max, step: def.isInt ? 1 : 0.01)
        }
    }
}

struct ExportButtons: View {
    @EnvironmentObject var studio: Studio

    var body: some View {
        HStack {
            Button("GLB書き出し") { studio.exportGLB(withLODs: false) }
            Spacer()
            Button("+LOD") { studio.exportGLB(withLODs: true) }
            Spacer()
            if let url = studio.exportURL {
                ShareLink(item: url) { Label("共有", systemImage: "square.and.arrow.up") }
            }
        }
        .disabled(studio.busy)
    }
}

struct DerivePanel: View {
    @EnvironmentObject var studio: Studio
    @State private var partner: String = ""

    var body: some View {
        Form {
            Section("現在: \(studio.spec.name)") {
                Button("色違いを3種作る(最後はレア色)") { studio.variants() }
                Button("進化(第2段階)") { studio.evolveCurrent(stage: 2) }
                Button("進化(第3段階)") { studio.evolveCurrent(stage: 3) }
            }
            Section("配合") {
                Picker("相手", selection: $partner) {
                    Text("選択してください").tag("")
                    ForEach(studio.library.filter { $0.name != studio.spec.name }, id: \.name) { Text($0.name).tag($0.name) }
                }
                Button("配合する") {
                    if let p = studio.library.first(where: { $0.name == partner }) { studio.breedWith(p) }
                }
                .disabled(partner.isEmpty)
                Text("骨格は片方の親から受け継ぐため、モーションはそのまま使えます").font(.caption).foregroundStyle(.secondary)
            }
        }
        .disabled(studio.busy)
    }
}

struct LibraryPanel: View {
    @EnvironmentObject var studio: Studio

    private func detail(_ s: Spec) -> String {
        var parts: [String] = [s.bodyType.label, s.material, "seed \(s.seed)"]
        if let p = s.parents { parts.append("親: " + p.joined(separator: "×")) }
        if let e = s.evolvedFrom { parts.append("進化元: " + e) }
        return parts.joined(separator: " / ")
    }

    var body: some View {
        List {
            Section("\(studio.library.count) 体") {
                ForEach(studio.library, id: \.name) { s in
                    Button {
                        studio.generate(s)
                    } label: {
                        VStack(alignment: .leading) {
                            Text(s.name)
                            Text(detail(s)).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete { idx in idx.map { studio.library[$0] }.forEach(studio.delete) }
            }
            Section {
                Text("書き出したGLBは「ファイル」App > このiPhone内 > MonsterForge > export にあります。")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

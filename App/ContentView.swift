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
    @State private var selecting = false
    @State private var selection = Set<String>()
    @State private var askNewFolder = false
    @State private var newFolderName = ""
    @State private var pendingMove: [String] = []      // models to move into the folder being created
    @State private var confirmDelete: [String] = []
    @State private var folderToDelete: String?
    @State private var folderToRename: String?
    @State private var renameText = ""
    @State private var modelToRename: String?
    @State private var modelNameText = ""

    private func detail(_ it: LibraryItem) -> String {
        let s = it.spec
        var parts: [String] = [s.bodyType.label, s.material, "seed \(s.seed)"]
        if let p = s.parents { parts.append("親: " + p.joined(separator: "×")) }
        if let e = s.evolvedFrom { parts.append("進化元: " + e) }
        if it.hasGLB { parts.append("GLBあり") }
        return parts.joined(separator: " / ")
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            List(selection: selecting ? $selection : .constant(Set<String>())) {
                section(folder: "")
                ForEach(studio.folders, id: \.self) { f in section(folder: f) }
                Section {
                    Text("「ファイル」App > このiPhone内 > MonsterForge には、GLB書き出しをしたモデルだけが「フォルダ名(または未分類) > モデル名」で入ります。中身はGLB・LOD・プレビュー画像です。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .environment(\.editMode, .constant(selecting ? .active : .inactive))
            if selecting { selectionBar }
        }
        .alert("新しいフォルダ", isPresented: $askNewFolder) {
            TextField("フォルダ名", text: $newFolderName)
            Button("作成") {
                if let f = studio.createFolder(newFolderName), !pendingMove.isEmpty { studio.move(pendingMove, to: f) }
                pendingMove = []; newFolderName = ""; endSelection()
            }
            Button("キャンセル", role: .cancel) { pendingMove = []; newFolderName = "" }
        }
        .alert("フォルダ名を変更", isPresented: Binding(get: { folderToRename != nil }, set: { if !$0 { folderToRename = nil } })) {
            TextField("フォルダ名", text: $renameText)
            Button("変更") { if let f = folderToRename { studio.renameFolder(f, to: renameText) }; folderToRename = nil }
            Button("キャンセル", role: .cancel) { folderToRename = nil }
        }
        .alert("モデル名を変更", isPresented: Binding(get: { modelToRename != nil }, set: { if !$0 { modelToRename = nil } })) {
            TextField("モデル名", text: $modelNameText)
            Button("変更") { if let m = modelToRename { studio.renameModel(m, to: modelNameText) }; modelToRename = nil }
            Button("キャンセル", role: .cancel) { modelToRename = nil }
        }
        .confirmationDialog("\(confirmDelete.count)体を削除しますか?", isPresented: Binding(get: { !confirmDelete.isEmpty }, set: { if !$0 { confirmDelete = [] } }),
                            titleVisibility: .visible) {
            Button("削除(GLBも消えます)", role: .destructive) { studio.deleteModels(confirmDelete); confirmDelete = []; endSelection() }
            Button("キャンセル", role: .cancel) { confirmDelete = [] }
        }
        .confirmationDialog("フォルダ「\(folderToDelete ?? "")」を削除", isPresented: Binding(get: { folderToDelete != nil }, set: { if !$0 { folderToDelete = nil } }),
                            titleVisibility: .visible) {
            Button("フォルダだけ削除(モデルは未分類へ)") { if let f = folderToDelete { studio.deleteFolder(f, keepModels: true) }; folderToDelete = nil }
            Button("中のモデルごと削除", role: .destructive) { if let f = folderToDelete { studio.deleteFolder(f, keepModels: false) }; folderToDelete = nil }
            Button("キャンセル", role: .cancel) { folderToDelete = nil }
        }
    }

    private var header: some View {
        HStack {
            Text("\(studio.items.count) 体").font(.subheadline).foregroundStyle(.secondary)
            Spacer()
            Button { pendingMove = []; askNewFolder = true } label: { Label("フォルダ", systemImage: "folder.badge.plus") }
            Button(selecting ? "完了" : "選択") { selecting ? endSelection() : (selecting = true) }
                .padding(.leading, 12)
        }
        .padding(.horizontal).padding(.vertical, 4)
    }

    private func endSelection() { selecting = false; selection = [] }

    private var selectionBar: some View {
        HStack {
            moveMenu(for: Array(selection)) { Label("移動", systemImage: "folder") }
                .disabled(selection.isEmpty)
            Spacer()
            Text("\(selection.count)体選択").font(.caption).foregroundStyle(.secondary)
            Spacer()
            Button(role: .destructive) { confirmDelete = Array(selection) } label: { Label("削除", systemImage: "trash") }
                .disabled(selection.isEmpty)
        }
        .padding(.horizontal).padding(.vertical, 8)
        .background(.bar)
    }

    private func moveMenu<L: View>(for names: [String], @ViewBuilder label: () -> L) -> some View {
        Menu {
            Button(Studio.unfiled) { studio.move(names, to: ""); endSelection() }
            ForEach(studio.folders, id: \.self) { f in
                Button(f) { studio.move(names, to: f); endSelection() }
            }
            Button("新しいフォルダ…") { pendingMove = names; askNewFolder = true }
        } label: { label() }
    }

    @ViewBuilder
    private func section(folder: String) -> some View {
        let list = studio.items.filter { $0.folder == folder }
        if !folder.isEmpty || !list.isEmpty {
            Section {
                if list.isEmpty {
                    Text("空のフォルダ").font(.caption).foregroundStyle(.secondary)
                }
                ForEach(list) { it in row(it) }
            } header: {
                HStack {
                    Label(folder.isEmpty ? Studio.unfiled : folder, systemImage: folder.isEmpty ? "tray" : "folder")
                    Text("\(list.count)")
                    Spacer()
                    if !folder.isEmpty {
                        Menu {
                            Button("名前を変更") { renameText = folder; folderToRename = folder }
                            Button("フォルダを削除", role: .destructive) { folderToDelete = folder }
                        } label: { Image(systemName: "ellipsis.circle") }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func thumb(_ it: LibraryItem) -> some View {
        if let u = it.thumb, let img = UIImage(contentsOfFile: u.path) {
            Image(uiImage: img).resizable().scaledToFill().frame(width: 52, height: 52)
                .clipShape(RoundedRectangle(cornerRadius: 8))
        } else {
            RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.15)).frame(width: 52, height: 52)
                .overlay(Image(systemName: "cube").foregroundStyle(.secondary))
        }
    }

    private func row(_ it: LibraryItem) -> some View {
        Button {
            if !selecting { studio.generate(it.spec) }
        } label: {
            HStack(spacing: 12) {
                thumb(it)
                VStack(alignment: .leading) {
                    Text(it.name).foregroundStyle(.primary)
                    Text(detail(it)).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .tag(it.name)
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) { confirmDelete = [it.name] } label: { Label("削除", systemImage: "trash") }
        }
        .contextMenu {
            Button { studio.generate(it.spec) } label: { Label("開く", systemImage: "cube") }
            Button { modelNameText = it.name; modelToRename = it.name } label: { Label("名前を変更", systemImage: "pencil") }
            moveMenu(for: [it.name]) { Label("フォルダへ移動", systemImage: "folder") }
            Button(role: .destructive) { confirmDelete = [it.name] } label: { Label("削除", systemImage: "trash") }
        }
    }
}

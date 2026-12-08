import SwiftUI

/// Draw on the front picture which part is what: one stroke per part, from where it joins the
/// body to its tip. The stroke becomes that part's bone chain.
struct MarkEditor: View {
    let image: UIImage
    @Binding var marks: [ImageMark]
    @Environment(\.dismiss) private var dismiss
    @State private var kind = "wing"
    @State private var current: [CGPoint] = []

    static let kinds: [(id: String, label: String, color: Color)] = [
        ("wing", "翼", .purple), ("tail", "尻尾", .orange), ("arm", "腕", .blue),
        ("leg", "脚", .green), ("tentacle", "触手", .pink), ("top", "耳・角", .teal),
        ("ball", "玉(直径をなぞる)", .cyan),
    ]
    static func color(_ k: String) -> Color { kinds.first { $0.id == k }?.color ?? .gray }
    static func label(_ k: String) -> String { kinds.first { $0.id == k }?.label ?? k }

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                kindPicker
                Text("付け根から先端へ、なぞるように1本線を引いてください。線がそのままボーンになります。")
                    .font(.caption).foregroundStyle(.secondary)
                drawingArea
                if !marks.isEmpty { markList }
            }
            .padding()
            .navigationTitle("印を付けて説明")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
        }
    }

    private var kindPicker: some View {
        Picker("部位", selection: $kind) {
            ForEach(Self.kinds, id: \.id) { k in Text(k.label).tag(k.id) }
        }
        .pickerStyle(.segmented)
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button("全部消す", role: .destructive) { marks = [] }.disabled(marks.isEmpty)
        }
        ToolbarItem(placement: .topBarTrailing) { Button("完了") { dismiss() } }
    }

    private var drawingArea: some View {
        GeometryReader { geo in
            canvas(fitRect(image.size, in: geo.size))
        }
        .background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func canvas(_ rect: CGRect) -> some View {
        ZStack(alignment: .topLeading) {
            Image(uiImage: image).resizable().scaledToFit()
                .frame(width: rect.width, height: rect.height)
                .offset(x: rect.minX, y: rect.minY)
            Canvas { ctx, _ in
                for m in marks {
                    let pts: [CGPoint] = m.points.map { toView($0, rect) }
                    draw(&ctx, pts, Self.color(m.kind))
                }
                draw(&ctx, current, Self.color(kind))
            }
        }
        .contentShape(Rectangle())
        .gesture(stroke(rect))
    }

    private func stroke(_ rect: CGRect) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { g in
                let p = g.location
                if let last = current.last {
                    let d: CGFloat = hypot(p.x - last.x, p.y - last.y)
                    if d > 3 { current.append(p) }
                } else {
                    current.append(p)
                }
            }
            .onEnded { _ in
                let pts: [[Float]] = current.map { toImage($0, rect) }.filter { q in
                    q[0] >= -0.05 && q[0] <= 1.05 && q[1] >= -0.05 && q[1] <= 1.05
                }
                if pts.count >= 2 { marks.append(ImageMark(kind: kind, points: pts)) }
                current = []
            }
    }

    private var markList: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack {
                ForEach(Array(marks.enumerated()), id: \.offset) { i, m in chip(i, m) }
            }
        }
    }

    private func chip(_ i: Int, _ m: ImageMark) -> some View {
        HStack(spacing: 4) {
            Circle().fill(Self.color(m.kind)).frame(width: 10, height: 10)
            Text(Self.label(m.kind)).font(.caption)
            Button { marks.remove(at: i) } label: { Image(systemName: "xmark.circle.fill") }
                .buttonStyle(.plain).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 8).padding(.vertical, 4)
        .background(Capsule().fill(Color(.tertiarySystemBackground)))
    }

    private func fitRect(_ img: CGSize, in box: CGSize) -> CGRect {
        let s = min(box.width / max(img.width, 1), box.height / max(img.height, 1))
        let w = img.width * s, h = img.height * s
        return CGRect(x: (box.width - w) / 2, y: (box.height - h) / 2, width: w, height: h)
    }
    private func toImage(_ p: CGPoint, _ r: CGRect) -> [Float] {
        [Float((p.x - r.minX) / r.width), Float((p.y - r.minY) / r.height)]
    }
    private func toView(_ q: [Float], _ r: CGRect) -> CGPoint {
        CGPoint(x: r.minX + CGFloat(q[0]) * r.width, y: r.minY + CGFloat(q[1]) * r.height)
    }
    private func draw(_ ctx: inout GraphicsContext, _ pts: [CGPoint], _ c: Color) {
        guard pts.count >= 2 else { return }
        var path = Path()
        path.addLines(pts)
        ctx.stroke(path, with: .color(c.opacity(0.85)), style: StrokeStyle(lineWidth: 6, lineCap: .round, lineJoin: .round))
        if let tip = pts.last {  // arrow head dot at the tip
            ctx.fill(Path(ellipseIn: CGRect(x: tip.x - 6, y: tip.y - 6, width: 12, height: 12)), with: .color(c))
        }
    }
}

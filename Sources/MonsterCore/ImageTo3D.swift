import CoreGraphics
import Foundation
import ImageIO
import simd

/// Folder where the images referenced by Spec.imageFront/Side/Back are stored.
var MFImageDirectory = URL(fileURLWithPath: NSTemporaryDirectory())

// MARK: - image utilities -----------------------------------------------------------------
struct RGBAImage {
    let w: Int
    let h: Int
    var px: [UInt8]

    @inline(__always) func rgb(_ x: Int, _ y: Int) -> V3 {
        let o = (y * w + x) * 4
        return V3(Float(px[o]), Float(px[o + 1]), Float(px[o + 2])) / 255
    }

    @inline(__always) func alpha(_ x: Int, _ y: Int) -> UInt8 { px[(y * w + x) * 4 + 3] }
}

func rgbaImage(from cg: CGImage, maxSide: Int) -> RGBAImage {
    let sc = min(1.0, Double(maxSide) / Double(max(cg.width, cg.height)))
    return rgbaImage(from: cg, width: max(1, Int(Double(cg.width) * sc)), height: max(1, Int(Double(cg.height) * sc)))
}

func rgbaImage(from cg: CGImage, width w: Int, height h: Int) -> RGBAImage {
    var px = [UInt8](repeating: 0, count: w * h * 4)
    px.withUnsafeMutableBytes { buf in
        if let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                               space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
            ctx.interpolationQuality = .high
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
    }
    // un-premultiply so semi-transparent edge colours are not darkened
    for i in 0..<(w * h) {
        let a = Int(px[i * 4 + 3])
        if a > 0 && a < 255 {
            for c in 0..<3 { px[i * 4 + c] = UInt8(min(255, Int(px[i * 4 + c]) * 255 / a)) }
        }
    }
    return RGBAImage(w: w, h: h, px: px)
}

/// Image prepared for modelling: scaled so its longer side is `side` (small pictures are scaled
/// up, so line widths and clean-up filters behave the same for a 120 px sticker and a 1000 px
/// drawing), with a margin all round. A cut-out touching its own frame would otherwise lose its
/// outline/rim handling at that edge. `map` takes normalised coordinates of the original file
/// (0...1) to pixels of the prepared image (used for marks drawn on the picture).
struct ModelImage {
    let img: RGBAImage
    let map: (SIMD2<Float>) -> SIMD2<Float>
}

func loadModelImage(_ url: URL, side: Int = 300) -> ModelImage? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let pad = side / 14
    let inner = side - 2 * pad
    let sc = Double(inner) / Double(max(cg.width, cg.height))
    let w = max(1, Int(Double(cg.width) * sc)), h = max(1, Int(Double(cg.height) * sc))
    let base = rgbaImage(from: cg, width: w, height: h)
    var transparent = false
    for i in 0..<(w * h) where base.px[i * 4 + 3] < 245 { transparent = true; break }
    let W = w + 2 * pad, H = h + 2 * pad
    var px = [UInt8](repeating: 0, count: W * H * 4)
    for y in 0..<H {
        for x in 0..<W {
            let sx = min(max(x - pad, 0), w - 1), sy = min(max(y - pad, 0), h - 1)
            let inside = x >= pad && x < pad + w && y >= pad && y < pad + h
            let o = (y * W + x) * 4, so = (sy * w + sx) * 4
            if inside || !transparent {  // opaque pictures: repeat the border (keeps the background key)
                for c in 0..<4 { px[o + c] = base.px[so + c] }
            }
        }
    }
    let fw = Float(w), fh = Float(h), fp = Float(pad)
    return ModelImage(img: RGBAImage(w: W, h: H, px: px), map: { p in SIMD2(fp + p.x * fw, fp + p.y * fh) })
}

func loadRGBA(_ url: URL, maxSide: Int = 256) -> RGBAImage? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    return rgbaImage(from: cg, maxSide: maxSide)
}

struct Mask {
    let w: Int
    let h: Int
    var m: [Bool]
    var bbox: (x0: Int, y0: Int, x1: Int, y1: Int) {
        var x0 = w, y0 = h, x1 = -1, y1 = -1
        for y in 0..<h { for x in 0..<w where m[y * w + x] {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        } }
        return (x0, y0, x1, y1)
    }
    var count: Int { m.reduce(0) { $0 + ($1 ? 1 : 0) } }
}

/// Subject mask: alpha if the image has transparency, otherwise a background colour key
/// estimated from the border. Keeps the largest blob and fills holes.
func subjectMask(_ img: RGBAImage) -> Mask {
    let w = img.w, h = img.h, n = w * h
    var m = [Bool](repeating: false, count: n)
    var hasAlpha = false
    for i in 0..<n where img.px[i * 4 + 3] < 245 { hasAlpha = true; break }
    if hasAlpha {
        for i in 0..<n { m[i] = img.px[i * 4 + 3] >= 128 }
    } else {
        var border: [V3] = []
        for x in 0..<w { border.append(img.rgb(x, 0)); border.append(img.rgb(x, h - 1)) }
        for y in 0..<h { border.append(img.rgb(0, y)); border.append(img.rgb(w - 1, y)) }
        func median(_ a: [Float]) -> Float { a.sorted()[a.count / 2] }
        let bg = V3(median(border.map { $0.x }), median(border.map { $0.y }), median(border.map { $0.z }))
        let dev = border.map { simd_distance($0, bg) }.sorted()[border.count * 3 / 4]
        let thr = max(0.12, dev * 3)
        for y in 0..<h { for x in 0..<w { m[y * w + x] = simd_distance(img.rgb(x, y), bg) > thr } }
    }
    // largest 4-connected component
    var label = [Int32](repeating: -1, count: n)
    var best = -1, bestSize = 0, cur: Int32 = 0
    var queue = [Int]()
    for s in 0..<n where m[s] && label[s] < 0 {
        queue.removeAll(keepingCapacity: true)
        queue.append(s)
        label[s] = cur
        var head = 0
        while head < queue.count {
            let p = queue[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let q = ny * w + nx
                if m[q] && label[q] < 0 { label[q] = cur; queue.append(q) }
            }
        }
        if queue.count > bestSize { bestSize = queue.count; best = Int(cur) }
        cur += 1
    }
    for i in 0..<n { m[i] = best >= 0 && label[i] == Int32(best) }
    // fill holes: background not reachable from the border becomes foreground
    var reach = [Bool](repeating: false, count: n)
    queue.removeAll()
    for x in 0..<w { for y in [0, h - 1] where !m[y * w + x] { reach[y * w + x] = true; queue.append(y * w + x) } }
    for y in 0..<h { for x in [0, w - 1] where !m[y * w + x] && !reach[y * w + x] { reach[y * w + x] = true; queue.append(y * w + x) } }
    var head = 0
    while head < queue.count {
        let p = queue[head]; head += 1
        let x = p % w, y = p / w
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx, ny = y + dy
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
            let q = ny * w + nx
            if !m[q] && !reach[q] { reach[q] = true; queue.append(q) }
        }
    }
    for i in 0..<n where !reach[i] { m[i] = true }
    return Mask(w: w, h: h, m: m)
}

/// Chamfer (1, √2) distance from each `true` pixel to the nearest `false` pixel.
func chamfer(_ inside: [Bool], _ w: Int, _ h: Int) -> [Float] {
    var d = inside.map { $0 ? Float(1e9) : 0 }
    let r2: Float = 1.41421
    for y in 0..<h {
        for x in 0..<w where d[y * w + x] > 0 {
            var v = d[y * w + x]
            if x > 0 { v = min(v, d[y * w + x - 1] + 1) } else { v = min(v, 1) }
            if y > 0 {
                v = min(v, d[(y - 1) * w + x] + 1)
                if x > 0 { v = min(v, d[(y - 1) * w + x - 1] + r2) }
                if x < w - 1 { v = min(v, d[(y - 1) * w + x + 1] + r2) }
            } else { v = min(v, 1) }
            d[y * w + x] = v
        }
    }
    for y in stride(from: h - 1, through: 0, by: -1) {
        for x in stride(from: w - 1, through: 0, by: -1) where d[y * w + x] > 0 {
            var v = d[y * w + x]
            if x < w - 1 { v = min(v, d[y * w + x + 1] + 1) } else { v = min(v, 1) }
            if y < h - 1 {
                v = min(v, d[(y + 1) * w + x] + 1)
                if x < w - 1 { v = min(v, d[(y + 1) * w + x + 1] + r2) }
                if x > 0 { v = min(v, d[(y + 1) * w + x - 1] + r2) }
            } else { v = min(v, 1) }
            d[y * w + x] = v
        }
    }
    return d
}

/// Exact Euclidean distance transform (Felzenszwalb & Huttenlocher): distance from each `true`
/// pixel to the nearest `false` pixel (0 for false pixels).
func edt(_ inside: [Bool], _ w: Int, _ h: Int) -> [Float] {
    let INF = 1e20
    var f = inside.map { $0 ? INF : 0.0 }
    func dt1(_ g: [Double]) -> [Double] {
        let n = g.count
        var d = [Double](repeating: 0, count: n), v = [Int](repeating: 0, count: n)
        var z = [Double](repeating: 0, count: n + 1)
        var k = 0
        z[0] = -INF; z[1] = INF
        if n > 1 {
            for q in 1..<n {
                var sq = 0.0
                while true {
                    let p = v[k]
                    sq = ((g[q] + Double(q * q)) - (g[p] + Double(p * p))) / Double(2 * q - 2 * p)
                    if sq <= z[k] && k > 0 { k -= 1 } else { break }
                }
                if sq <= z[k] { v[k] = q; z[k] = -INF; z[k + 1] = INF; continue }
                k += 1
                v[k] = q; z[k] = sq; z[k + 1] = INF
            }
        }
        k = 0
        for q in 0..<n {
            while z[k + 1] < Double(q) { k += 1 }
            let p = v[k]
            d[q] = Double((q - p) * (q - p)) + g[p]
        }
        return d
    }
    for x in 0..<w {
        let col = dt1((0..<h).map { f[$0 * w + x] })
        for y in 0..<h { f[y * w + x] = col[y] }
    }
    for y in 0..<h {
        let row = dt1(Array(f[(y * w)..<(y * w + w)]))
        for x in 0..<w { f[y * w + x] = row[x] }
    }
    return f.map { Float(sqrt(min($0, 1e12))) }
}

/// separable box blur (approximates a Gaussian after 2-3 passes)
func boxBlur(_ a: [Float], _ w: Int, _ h: Int, radius r: Int) -> [Float] {
    if r <= 0 { return a }
    var tmp = a, out = a
    let norm = 1 / Float(2 * r + 1)
    for y in 0..<h {
        var acc: Float = 0
        for x in -r...r { acc += a[y * w + min(max(x, 0), w - 1)] }
        for x in 0..<w {
            tmp[y * w + x] = acc * norm
            acc += a[y * w + min(x + r + 1, w - 1)] - a[y * w + max(x - r, 0)]
        }
    }
    for x in 0..<w {
        var acc: Float = 0
        for y in -r...r { acc += tmp[min(max(y, 0), h - 1) * w + x] }
        for y in 0..<h {
            out[y * w + x] = acc * norm
            acc += tmp[min(y + r + 1, h - 1) * w + x] - tmp[max(y - r, 0) * w + x]
        }
    }
    return out
}

/// Smooth the silhouette (removes pixel stair-steps and pixel-art jaggies).
/// Largest 4-connected blob of a mask, holes filled.
func largestBlob(_ m: Mask) -> Mask {
    let w = m.w, h = m.h
    var lab = [Int32](repeating: -1, count: w * h)
    var best: Int32 = -1, bestN = 0, cur: Int32 = 0
    var q = [Int]()
    for s0 in 0..<(w * h) where m.m[s0] && lab[s0] < 0 {
        q.removeAll(keepingCapacity: true); q.append(s0); lab[s0] = cur
        var head = 0
        while head < q.count {
            let p = q[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n = ny * w + nx
                if m.m[n] && lab[n] < 0 { lab[n] = cur; q.append(n) }
            }
        }
        if q.count > bestN { bestN = q.count; best = cur }
        cur += 1
    }
    var out = Mask(w: w, h: h, m: lab.map { $0 == best })
    // fill holes: background not reachable from the border
    var outside = [Bool](repeating: false, count: w * h)
    q.removeAll()
    for x in 0..<w { for y in [0, h - 1] where !out.m[y * w + x] { outside[y * w + x] = true; q.append(y * w + x) } }
    for y in 0..<h { for x in [0, w - 1] where !out.m[y * w + x] && !outside[y * w + x] { outside[y * w + x] = true; q.append(y * w + x) } }
    var head = 0
    while head < q.count {
        let p = q[head]; head += 1
        let x = p % w, y = p / w
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx, ny = y + dy
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
            let n = ny * w + nx
            if !out.m[n] && !outside[n] { outside[n] = true; q.append(n) }
        }
    }
    for i in 0..<(w * h) where !outside[i] { out.m[i] = true }
    return out
}

/// A marked limb modelled as a round tube along the stroke (instead of inflating its silhouette,
/// which fuses overlapping tentacles into one flat mass).
struct Tube {
    var pts: [V3]
    var r: [Float]
    var lo: V3, hi: V3
    init(pts: [V3], r: [Float]) {
        self.pts = pts; self.r = r
        let m = r.max() ?? 0
        lo = pts.reduce(V3(repeating: .infinity)) { simd_min($0, $1) } - V3(repeating: m)
        hi = pts.reduce(V3(repeating: -.infinity)) { simd_max($0, $1) } + V3(repeating: m)
    }
    func dist(_ p: V3) -> Float {
        let o = simd_max(simd_max(lo - p, p - hi), V3(repeating: 0))
        let box = simd_length(o)
        if box > 0 { return box }
        var best = Float.infinity
        for i in 0..<(pts.count - 1) {
            let a = pts[i], b = pts[i + 1], ab = b - a
            let t = min(max(simd_dot(p - a, ab) / max(simd_dot(ab, ab), 1e-12), 0), 1)
            let d = simd_length(p - (a + ab * t)) - (r[i] + (r[i + 1] - r[i]) * t)
            best = min(best, d)
        }
        return best
    }
}

func smoothMask(_ m: Mask, radius r: Int) -> Mask {
    var a = m.m.map { $0 ? Float(1) : 0 }
    for _ in 0..<2 { a = boxBlur(a, m.w, m.h, radius: r) }
    return Mask(w: m.w, h: m.h, m: a.map { $0 >= 0.5 })
}

/// Edge-aware colour smoothing: averages non-dark pixels only, so dithered / textured paint
/// becomes flat while line art stays crisp.
func smoothPaint(_ img: RGBAImage, _ mask: Mask, iterations: Int = 2) -> RGBAImage {
    var out = img
    let w = img.w, h = img.h
    for _ in 0..<iterations {
        let src = out
        for y in 0..<h {
            for x in 0..<w where mask.m[y * w + x] {
                let c = src.rgb(x, y)
                if 0.3 * c.x + 0.59 * c.y + 0.11 * c.z < 0.3 { continue }
                var acc = V3(0, 0, 0), n: Float = 0
                for dy in -1...1 { for dx in -1...1 {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h || !mask.m[ny * w + nx] { continue }
                    let q = src.rgb(nx, ny)
                    if 0.3 * q.x + 0.59 * q.y + 0.11 * q.z < 0.3 { continue }
                    acc += q; n += 1
                } }
                let a = acc / max(n, 1)
                let o = (y * w + x) * 4
                out.px[o] = UInt8(clamp01(a.x) * 255); out.px[o + 1] = UInt8(clamp01(a.y) * 255)
                out.px[o + 2] = UInt8(clamp01(a.z) * 255)
            }
        }
    }
    return out
}

/// Spread subject colours outward into the background so rim vertices sample real colours.
func bleedColors(_ img: RGBAImage, _ mask: Mask, iterations: Int = 8) -> RGBAImage {
    var out = img
    var known = mask.m
    let w = img.w, h = img.h
    for _ in 0..<iterations {
        var next = known
        for y in 0..<h {
            for x in 0..<w where !known[y * w + x] {
                var acc = SIMD3<Int>(0, 0, 0), c = 0
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h || !known[ny * w + nx] { continue }
                    let o = (ny * w + nx) * 4
                    acc &+= SIMD3(Int(out.px[o]), Int(out.px[o + 1]), Int(out.px[o + 2]))
                    c += 1
                }
                if c > 0 {
                    let o = (y * w + x) * 4
                    out.px[o] = UInt8(acc.x / c); out.px[o + 1] = UInt8(acc.y / c); out.px[o + 2] = UInt8(acc.z / c)
                    next[y * w + x] = true
                }
            }
        }
        known = next
    }
    return out
}

/// k-means colour quantisation (deterministic farthest-point initialisation).
func quantize(_ samples: [V3], k: Int, iterations: Int = 10) -> [V3] {
    guard !samples.isEmpty else { return [V3(0.8, 0.8, 0.8)] }
    let step = max(1, samples.count / 6000)
    let pts = stride(from: 0, to: samples.count, by: step).map { samples[$0] }
    var centers = [pts[pts.count / 2]]
    var dmin = pts.map { simd_distance_squared($0, centers[0]) }
    while centers.count < k {
        guard let i = dmin.indices.max(by: { dmin[$0] < dmin[$1] }), dmin[i] > 1e-4 else { break }
        centers.append(pts[i])
        for j in pts.indices { dmin[j] = min(dmin[j], simd_distance_squared(pts[j], pts[i])) }
    }
    for _ in 0..<iterations {
        var sum = [V3](repeating: .zero, count: centers.count)
        var cnt = [Float](repeating: 0, count: centers.count)
        for p in pts {
            let c = nearestIndex(p, centers)
            sum[c] += p
            cnt[c] += 1
        }
        for c in centers.indices where cnt[c] > 0 { centers[c] = sum[c] / cnt[c] }
    }
    return centers
}

@inline(__always) func nearestIndex(_ p: V3, _ cs: [V3]) -> Int {
    var best = 0
    var bd = Float.infinity
    for (i, c) in cs.enumerated() {
        let d = simd_distance_squared(p, c)
        if d < bd { bd = d; best = i }
    }
    return best
}

// MARK: - colour label maps (flat toon regions, line-art removal) -----------------------------
/// nearest-palette label for every pixel of the (colour-bled) image
func labelMap(_ img: RGBAImage, _ pal: [V3]) -> [Int] {
    (0..<(img.w * img.h)).map { nearestIndex(img.rgb($0 % img.w, $0 / img.w), pal) }
}

/// majority filter
func modeFilter(_ lab: [Int], _ w: Int, _ h: Int, radius r: Int, iterations: Int, k: Int,
                keep: [Bool]? = nil) -> [Int] {
    var cur = lab
    var counts = [Int](repeating: 0, count: k)
    for _ in 0..<iterations {
        var out = cur
        for y in 0..<h {
            for x in 0..<w {
                if let kp = keep, kp[y * w + x] { continue }
                for i in 0..<k { counts[i] = 0 }
                for yy in max(0, y - r)...min(h - 1, y + r) {
                    for xx in max(0, x - r)...min(w - 1, x + r) {
                        let l = cur[yy * w + xx]
                        if l >= 0 { counts[l] += 1 }
                    }
                }
                var best = cur[y * w + x], bc = -1
                for i in 0..<k where counts[i] > bc { bc = counts[i]; best = i }
                out[y * w + x] = best
            }
        }
        cur = out
    }
    return cur
}

/// Removes thin dark strokes (line art) while keeping dark blobs such as pupils:
/// morphological opening of the dark-label mask, then refill from neighbouring colours.
func removeLineArt(_ lab: [Int], _ w: Int, _ h: Int, _ pal: [V3], width r: Int, insideDist: [Float]? = nil) -> [Int] {
    let lum = pal.map { 0.3 * $0.x + 0.59 * $0.y + 0.11 * $0.z }
    let dark = lab.map { lum[$0] < 0.28 }
    func morph(_ m: [Bool], erode: Bool) -> [Bool] {
        var o = m
        for y in 0..<h {
            for x in 0..<w {
                var v = erode
                outer: for yy in max(0, y - r)...min(h - 1, y + r) {
                    for xx in max(0, x - r)...min(w - 1, x + r) where m[yy * w + xx] != erode {
                        v = !erode
                        break outer
                    }
                }
                o[y * w + x] = v
            }
        }
        return o
    }
    let opened = morph(morph(dark, erode: true), erode: false)
    var out = lab
    var unknown = 0
    var thin = (0..<(w * h)).map { dark[$0] && !opened[$0] }
    if let dist = insideDist {
        // keep interior strokes (mouth, eyebrows): only strokes connected to the outline band are removed
        var keep = [Bool](repeating: false, count: w * h)
        var seen = [Bool](repeating: false, count: w * h)
        var q = [Int]()
        for s0 in 0..<(w * h) where thin[s0] && !seen[s0] {
            q.removeAll(keepingCapacity: true)
            q.append(s0); seen[s0] = true
            var touches = false, head = 0
            while head < q.count {
                let p = q[head]; head += 1
                if dist[p] < Float(2 * r + 2) { touches = true }
                let x = p % w, y = p / w
                for dy in -1...1 { for dx in -1...1 {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                    let n2 = ny * w + nx
                    if thin[n2] && !seen[n2] { seen[n2] = true; q.append(n2) }
                } }
            }
            if !touches { for p in q { keep[p] = true } }
        }
        for i in 0..<(w * h) where keep[i] { thin[i] = false }
    }
    for i in 0..<(w * h) where thin[i] { out[i] = -1; unknown += 1 }
    var guardIter = 0
    while unknown > 0 && guardIter < 2 * r + 12 {
        guardIter += 1
        var next = out
        for y in 0..<h {
            for x in 0..<w where out[y * w + x] < 0 {
                var counts = [Int: Int]()
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)] {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                    let l = out[ny * w + nx]
                    if l >= 0 { counts[l, default: 0] += 1 }
                }
                if let best = counts.max(by: { $0.value < $1.value }) {
                    next[y * w + x] = best.key
                    unknown -= 1
                }
            }
        }
        out = next
    }
    return out.map { max($0, 0) }
}

// MARK: - de-lighting: remove painted shading & highlights (lighting is done by the game) ----
func hsvOf(_ c: V3) -> (h: Float, s: Float, v: Float) {
    let mx = max(c.x, max(c.y, c.z)), mn = min(c.x, min(c.y, c.z))
    let d = mx - mn
    var h: Float = 0
    if d > 1e-5 {
        if mx == c.x { h = ((c.y - c.z) / d).truncatingRemainder(dividingBy: 6) }
        else if mx == c.y { h = (c.z - c.x) / d + 2 }
        else { h = (c.x - c.y) / d + 4 }
        h /= 6
        if h < 0 { h += 1 }
    }
    return (h, mx > 0 ? d / mx : 0, mx)
}

/// Palette remap merging shading variants of one material: same hue, different brightness,
/// touching each other directly (no line between them). Parts separated by line art stay apart.
func shadingRemap(_ views: [PreparedView], _ pal: [V3]) -> [Int] {
    let k = pal.count
    var adj = [[Int]](repeating: [Int](repeating: 0, count: k), count: k)
    var border = [Int](repeating: 0, count: k)
    var count = [Int](repeating: 0, count: k)
    for v in views {
        let w = v.mask.w, h = v.mask.h
        let lab = modeFilter(labelMap(v.img, pal), w, h, radius: 1, iterations: 1, k: k)
        for y in 0..<h {
            for x in 0..<w where v.mask.m[y * w + x] {
                let l = lab[y * w + x]
                count[l] += 1
                for (nx, ny) in [(x + 1, y), (x, y + 1)] where nx < w && ny < h && v.mask.m[ny * w + nx] {
                    let l2 = lab[ny * w + nx]
                    if l2 != l { adj[l][l2] += 1; adj[l2][l] += 1; border[l] += 1; border[l2] += 1 }
                }
            }
        }
    }
    var parent = Array(0..<k)
    func find(_ x: Int) -> Int { var x = x; while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
    let hsv = pal.map { hsvOf($0) }
    for i in 0..<k {
        for j in (i + 1)..<k {
            let a = hsv[i], b = hsv[j]
            guard a.s >= 0.15, b.s >= 0.15 else { continue }
            let dh = min(abs(a.h - b.h), 1 - abs(a.h - b.h))
            let touch = adj[i][j]
            if dh < 0.06 && touch >= 8 && Float(touch) >= 0.2 * Float(max(1, min(border[i], border[j]))) {
                parent[find(i)] = find(j)
            }
        }
    }
    // representative = middle-brightness member: the "lit-neutral" albedo
    var remap = Array(0..<k)
    var groups = [Int: [Int]]()
    for i in 0..<k { groups[find(i), default: []].append(i) }
    for (_, members) in groups where members.count > 1 {
        // middle tone by brightness rank (shadow < base < light), ignoring tiny anti-aliasing members,
        // so a large shadow area does not become the body colour
        let total = members.reduce(0) { $0 + count[$1] }
        var main = members.filter { count[$0] * 50 >= total }
        if main.isEmpty { main = members }
        // median by painted area, not by number of palette entries: a glossy picture splits its
        // light tones into many entries, which must not pull the body colour towards the highlight
        let sorted = main.sorted { hsv[$0].v < hsv[$1].v }
        let mainTotal = sorted.reduce(0) { $0 + count[$1] }
        var acc = 0, rep = sorted[sorted.count / 2]
        for m in sorted { acc += count[m]; if acc * 2 >= mainTotal { rep = m; break } }
        for m in members { remap[m] = rep }
    }
    return remap
}

/// Region-level de-lighting. Regions of the same hue that touch each other directly (no line
/// between them) are one material painted with lighting (shadow / base / light). Each such group
/// is repainted with its middle-brightness tone. Darker blobs enclosed away from the outline are
/// kept as pattern (spots); regions of a different hue (belly patch etc.) are untouched.
func mergeShading(_ lab: [Int], _ mask: Mask, _ pal: [V3], insideDist: [Float], band: Float) -> [Int] {
    let w = mask.w, h = mask.h
    let hsv = pal.map { hsvOf($0) }
    var comp = [Int32](repeating: -1, count: w * h)
    var labelOf: [Int] = [], pixels: [[Int]] = [], nearEdge: [Bool] = []
    var q = [Int]()
    for s0 in 0..<(w * h) where mask.m[s0] && comp[s0] < 0 {
        let L = lab[s0], id = Int32(labelOf.count)
        q.removeAll(keepingCapacity: true)
        q.append(s0); comp[s0] = id
        var edge = false, head = 0
        while head < q.count {
            let p = q[head]; head += 1
            if insideDist[p] < band { edge = true }
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { edge = true; continue }
                let n2 = ny * w + nx
                if !mask.m[n2] { edge = true; continue }
                if lab[n2] == L && comp[n2] < 0 { comp[n2] = id; q.append(n2) }
            }
        }
        labelOf.append(L); pixels.append(q); nearEdge.append(edge)
    }
    let n = labelOf.count
    var contact = [[Int: Int]](repeating: [:], count: n)
    var border = [Int](repeating: 0, count: n)
    for y in 0..<h {
        for x in 0..<w where mask.m[y * w + x] {
            let a = Int(comp[y * w + x])
            for (nx, ny) in [(x + 1, y), (x, y + 1)] where nx < w && ny < h && mask.m[ny * w + nx] {
                let b = Int(comp[ny * w + nx])
                if a != b {
                    contact[a][b, default: 0] += 1; contact[b][a, default: 0] += 1
                    border[a] += 1; border[b] += 1
                }
            }
        }
    }
    func sameMaterial(_ a: Int, _ b: Int) -> Bool {
        let A = hsv[labelOf[a]], B = hsv[labelOf[b]]
        guard A.s >= 0.15, B.s >= 0.15 else { return false }
        let dh = min(abs(A.h - B.h), 1 - abs(A.h - B.h))
        let c = contact[a][b] ?? 0
        return dh < 0.035 && c >= 6 && Float(c) >= 0.15 * Float(max(1, min(border[a], border[b])))
    }
    // thin regions are anti-aliasing rings along line art: never use them to connect materials
    let thin = (0..<n).map { Float(pixels[$0].count) < 1.2 * Float(max(border[$0], 1)) }
    // pattern spots: darker than every same-material neighbour and enclosed
    var spot = [Bool](repeating: false, count: n)
    for a in 0..<n where !nearEdge[a] && Float(pixels[a].count) >= 2 * Float(max(border[a], 1)) {  // blob-like only
        let nbs = contact[a].keys.filter { sameMaterial(a, $0) }
        if !nbs.isEmpty && nbs.allSatisfy({ hsv[labelOf[a]].v < hsv[labelOf[$0]].v - 0.04 }) { spot[a] = true }
    }
    var parent = Array(0..<n)
    func find(_ x: Int) -> Int { var x = x; while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
    for a in 0..<n where !spot[a] && !thin[a] {
        for b in contact[a].keys where !spot[b] && !thin[b] && sameMaterial(a, b) { parent[find(a)] = find(b) }
    }
    // thin strokes (anti-aliasing, painted shadow lines) of the same hue as a neighbouring region
    // belong to that material: attach them to the neighbour with the largest contact
    for a in 0..<n where thin[a] && hsv[labelOf[a]].s >= 0.15 {
        var best = -1, bestC = 0
        for (b, c) in contact[a] where !thin[b] && !spot[b] && c > bestC {
            let A = hsv[labelOf[a]], B = hsv[labelOf[b]]
            let dh = min(abs(A.h - B.h), 1 - abs(A.h - B.h))
            if B.s >= 0.15 && dh < 0.05 { best = b; bestC = c }
        }
        if best >= 0 { parent[find(a)] = find(best) }
    }
    var groups = [Int: [Int]]()
    for a in 0..<n { groups[find(a), default: []].append(a) }
    var out = lab
    for (_, members) in groups where members.count > 1 {
        // area per label inside the group; median brightness among the significant labels
        var area = [Int: Int]()
        for m in members where !thin[m] { area[labelOf[m], default: 0] += pixels[m].count }  // strokes don't vote
        if area.isEmpty { for m in members { area[labelOf[m], default: 0] += pixels[m].count } }
        let total = area.values.reduce(0, +)
        var main = area.keys.filter { area[$0]! * 50 >= total }
        if main.isEmpty { main = Array(area.keys) }
        let sorted = main.sorted { hsv[$0].v < hsv[$1].v }
        let mainTotal = sorted.reduce(0) { $0 + area[$1]! }
        var acc = 0, rep = sorted[sorted.count / 2]
        for l in sorted { acc += area[l]!; if acc * 2 >= mainTotal { rep = l; break } }
        for m in members { for p in pixels[m] { out[p] = rep } }
    }
    return out
}

/// White/pale spots inside a colour region that touch no dark pixels (pupil, line art)
/// are painted highlights: replace them with the surrounding colour. Eyes are kept because
/// they border a pupil or an outline.
func removeHighlights(_ lab: [Int], _ mask: Mask, _ pal: [V3]) -> [Int] {
    let w = mask.w, h = mask.h
    let hsv = pal.map { hsvOf($0) }
    let lum = pal.map { 0.3 * $0.x + 0.59 * $0.y + 0.11 * $0.z }
    var out = lab
    var seen = [Bool](repeating: false, count: w * h)
    var q = [Int]()
    for s0 in 0..<(w * h) where mask.m[s0] && !seen[s0] {
        let L = lab[s0]
        q.removeAll(keepingCapacity: true)
        q.append(s0); seen[s0] = true
        var nb = [Int: Int]()
        var touchesOutside = false
        var head = 0
        while head < q.count {
            let p = q[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { touchesOutside = true; continue }
                let n2 = ny * w + nx
                if !mask.m[n2] { touchesOutside = true; continue }
                if lab[n2] == L { if !seen[n2] { seen[n2] = true; q.append(n2) } } else { nb[lab[n2], default: 0] += 1 }
            }
        }
        let pale = hsv[L].v > 0.8 && hsv[L].s < 0.25
        // gloss may touch the outline (rim light / reflections) when it is small
        let small = q.count < mask.count / 12
        guard pale, !touchesOutside || small, q.count < mask.count / 8 else { continue }
        // anti-aliased pale fringes are not real neighbours: judge by the coloured / dark ones
        let solid = nb.filter { !(hsv[$0.key].v > 0.7 && hsv[$0.key].s < 0.15) }
        let total = solid.values.reduce(0, +)
        let dark = solid.filter { lum[$0.key] < 0.3 }.values.reduce(0, +)
        guard total > 0, let dom = solid.filter({ hsv[$0.key].s >= 0.15 }).max(by: { $0.value < $1.value }) else { continue }
        // eyes / teeth are ringed by outline or pupil; gloss sits on the body colour
        if Float(dark) < 0.2 * Float(total) {
            for p in q { out[p] = dom.key }
        }
    }
    return out
}

/// Merge tiny colour islands (anti-aliasing leftovers) into their dominant neighbour.
func absorbSpecks(_ lab: [Int], _ mask: Mask, minSize: Int) -> [Int] {
    let w = mask.w, h = mask.h
    var out = lab
    var seen = [Bool](repeating: false, count: w * h)
    var q = [Int]()
    for s0 in 0..<(w * h) where mask.m[s0] && !seen[s0] {
        let L = lab[s0]
        q.removeAll(keepingCapacity: true)
        q.append(s0); seen[s0] = true
        var nb = [Int: Int]()
        var head = 0
        while head < q.count {
            let p = q[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if !mask.m[n2] { continue }
                if lab[n2] == L { if !seen[n2] { seen[n2] = true; q.append(n2) } } else { nb[lab[n2], default: 0] += 1 }
            }
        }
        if q.count < minSize, let dom = nb.max(by: { $0.value < $1.value }) { for p in q { out[p] = dom.key } }
    }
    return out
}

/// clean flat-colour label map for one view
/// Near-black strokes inside the body that do not touch the silhouette outline
/// (mouths, brows, closed eyes). Filters that clean shading would erase 1-2 px lines,
/// so they are recorded from the raw image and restored afterwards.
func interiorStrokes(_ v: PreparedView, _ pal: [V3], remap: [Int]?, lineW: Int) -> [(Int, Int)] {
    let w = v.mask.w, h = v.mask.h
    var raw = labelMap(v.img, pal)
    if let r = remap { raw = raw.map { r[$0] } }
    let lumP = pal.map { 0.3 * $0.x + 0.59 * $0.y + 0.11 * $0.z }
    func lumAt(_ p: Int) -> Float {
        let c = v.img.rgb(p % w, p / w)
        return 0.3 * c.x + 0.59 * c.y + 0.11 * c.z
    }
    let band = Float(2 * lineW + 2)
    // ink only: near-black or dull dark colours; saturated dark body tones are shading, not lines
    func ink(_ p: Int) -> Bool {
        let c = v.img.rgb(p % w, p / w)
        let mx = max(c.x, c.y, c.z), mn = min(c.x, c.y, c.z)
        let sat = mx > 0 ? (mx - mn) / mx : 0
        return lumAt(p) < 0.25 && (mx < 0.35 || sat < 0.35)
    }
    let dark = (0..<(w * h)).map { v.mask.m[$0] && ink($0) && lumP[raw[$0]] < 0.3 }
    var seen = [Bool](repeating: false, count: w * h)
    var out = [(Int, Int)]()
    var q = [Int]()
    for s0 in 0..<(w * h) where dark[s0] && !seen[s0] {
        q.removeAll(keepingCapacity: true)
        q.append(s0); seen[s0] = true
        var touches = false, head = 0
        while head < q.count {
            let p = q[head]; head += 1
            if v.sdist[p] < band { touches = true }
            let x = p % w, y = p / w
            for dy in -1...1 { for dx in -1...1 {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if dark[n2] && !seen[n2] { seen[n2] = true; q.append(n2) }
            } }
        }
        guard !touches, q.count >= 3, q.count < v.mask.count / 30 else { continue }
        // a drawn line is darker than what lies on both of its sides; the dark edge of a smooth
        // shadow is darker than one side only
        var inMean: Float = 0
        for p in q { inMean += lumAt(p) }
        inMean /= Float(q.count)
        var ringN = 0, brighter = 0
        for p in q {
            let x = p % w, y = p / w
            for (dx, dy) in [(2, 0), (-2, 0), (0, 2), (0, -2)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
                let n2 = ny * w + nx
                guard v.mask.m[n2], !dark[n2] else { continue }
                ringN += 1
                if lumAt(n2) > inMean + 0.1 { brighter += 1 }
            }
        }
        guard ringN == 0 || Float(brighter) >= 0.8 * Float(ringN) else { continue }
        for p in q { out.append((p, raw[p])) }
    }
    return out
}

/// Anti-aliasing colours (grey ring inside an eye white, brown/dark-blue fringe around an
/// outline) sit between two neighbouring colours. Give each such pixel to the nearer of the two.
func deAlias(_ lab: [Int], _ w: Int, _ h: Int, _ pal: [V3], iterations: Int = 3) -> [Int] {
    var cur = lab
    for _ in 0..<iterations {
        var next = cur
        var changed = false
        for y in 0..<h {
            for x in 0..<w {
                let L = cur[y * w + x]
                var nbs = [Int]()
                for dy in -1...1 { for dx in -1...1 {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                    let l = cur[ny * w + nx]
                    if l != L && !nbs.contains(l) { nbs.append(l) }
                } }
                guard nbs.count >= 2 else { continue }
                let c = pal[L]
                var bestD: Float = 0.15, pick = -1
                for i in 0..<nbs.count { for j in (i + 1)..<nbs.count {
                    let a = pal[nbs[i]], b = pal[nbs[j]], ab = b - a
                    let len2 = simd_dot(ab, ab)
                    if len2 < 0.04 { continue }
                    let t = simd_dot(c - a, ab) / len2
                    if t < 0.08 || t > 0.92 { continue }
                    let d = simd_length(c - (a + ab * t))
                    if d < bestD { bestD = d; pick = t < 0.5 ? nbs[i] : nbs[j] }
                } }
                if pick >= 0 { next[y * w + x] = pick; changed = true }
            }
        }
        cur = next
        if !changed { break }
    }
    // whole small regions of an in-between colour (grey patches inside an eye white, between the
    // white and the black ring) go to the nearer of their two neighbours as well
    var comp = [Int](repeating: -1, count: w * h)
    var q = [Int]()
    for s0 in 0..<(w * h) where comp[s0] < 0 {
        let L = cur[s0]
        q.removeAll(keepingCapacity: true); q.append(s0); comp[s0] = s0
        var nb = [Int: Int](), head = 0
        while head < q.count {
            let p = q[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if cur[n2] == L { if comp[n2] < 0 { comp[n2] = s0; q.append(n2) } } else { nb[cur[n2], default: 0] += 1 }
            }
        }
        guard q.count <= max(40, w * h / 400), nb.count >= 2 else { continue }
        let top = nb.sorted { $0.value > $1.value }.prefix(4).map(\.key)
        let c = pal[L]
        var bestD: Float = 0.15, pick = -1
        for i in 0..<top.count { for j in (i + 1)..<top.count {
            let a = pal[top[i]], b = pal[top[j]], ab = b - a
            let len2 = simd_dot(ab, ab)
            if len2 < 0.04 { continue }
            let t = simd_dot(c - a, ab) / len2
            if t < 0.05 || t > 0.95 { continue }
            let d = simd_length(c - (a + ab * t))
            if d < bestD { bestD = d; pick = t < 0.5 ? top[i] : top[j] }
        } }
        if pick >= 0 { for p in q { cur[p] = pick } }
    }
    return cur
}

/// Painted light/shadow leaves several tones of one material (light, mid, dark blue). Tones whose
/// hue and saturation match and that differ only in brightness become one colour - the tone with
/// the largest area - unless a region of that tone is clearly a drawn pattern:
///  - drawn with ink (mostly bordered by dark line art), or
///  - a crisp edge (a step in the slightly blurred picture, unlike a soft gradient or dither) and
///    not a shadow hugging the silhouette (shadows run along the outline, patterns do not).
func unifyMaterials(_ lab: [Int], _ v: PreparedView, _ pal: [V3], band: Float) -> [Int] {
    let mask = v.mask, w = mask.w, h = mask.h
    var area = [Int](repeating: 0, count: pal.count)
    for i in 0..<lab.count where mask.m[i] && lab[i] >= 0 && lab[i] < pal.count { area[lab[i]] += 1 }
    let hsv = pal.map(hsvOf)
    func same(_ a: Int, _ b: Int) -> Bool {
        let A = hsv[a], B = hsv[b]
        guard A.s > 0.25, B.s > 0.25, A.v > 0.2, B.v > 0.2 else { return false }
        let dh = min(abs(A.h - B.h), 1 - abs(A.h - B.h))
        return dh < 0.04 && abs(A.s - B.s) < 0.2
    }
    var map = Array(0..<pal.count)
    let order = (0..<pal.count).sorted { area[$0] > area[$1] }
    var done = [Bool](repeating: false, count: pal.count)
    for a in order where !done[a] && area[a] > 0 {
        done[a] = true
        for b in order where !done[b] && same(a, b) { map[b] = a; done[b] = true }
    }
    if map.enumerated().allSatisfy({ $0.offset == $0.element }) { return lab }
    // blurred picture (radius 1, twice): dither disappears, crisp edges stay steep
    var ch: [[Float]] = [[], [], []]
    for c in 0..<3 {
        var a = [Float](repeating: 0, count: w * h)
        for i in 0..<(w * h) { let p = v.img.rgb(i % w, i / w); a[i] = c == 0 ? p.x : c == 1 ? p.y : p.z }
        ch[c] = boxBlur(boxBlur(a, w, h, radius: 1), w, h, radius: 1)
    }
    func blurred(_ i: Int) -> V3 { V3(ch[0][i], ch[1][i], ch[2][i]) }
    func lum(_ c: V3) -> Float { 0.3 * c.x + 0.59 * c.y + 0.11 * c.z }
    var out = lab
    var seen = [Bool](repeating: false, count: w * h)
    var q = [Int]()
    for s0 in 0..<(w * h) where mask.m[s0] && !seen[s0] {
        let L = lab[s0]
        q.removeAll(keepingCapacity: true); q.append(s0); seen[s0] = true
        var head = 0
        var border = 0, ink = 0, rim = 0, toBase = 0
        var step: Float = 0
        let base = (L >= 0 && L < pal.count) ? map[L] : L
        while head < q.count {
            let p = q[head]; head += 1
            if v.sdist[p] < band { rim += 1 }
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if lab[n2] == L {
                    if !seen[n2] && mask.m[n2] { seen[n2] = true; q.append(n2) }
                    continue
                }
                border += 1
                if !mask.m[n2] { continue }
                let nl = lab[n2]
                if nl >= 0 && nl < pal.count && lum(pal[nl]) < 0.25 && hsv[nl].s < 0.5 { ink += 1 }
                if nl >= 0 && nl < pal.count && map[nl] == base && nl != L {
                    toBase += 1
                    // brightness step across the edge, 2 px either side, relative to the tone gap
                    let gap = abs(lum(pal[L]) - lum(pal[nl]))
                    let xa = min(max(x - 2 * dx, 0), w - 1), ya = min(max(y - 2 * dy, 0), h - 1)
                    let xb = min(max(nx + 2 * dx, 0), w - 1), yb = min(max(ny + 2 * dy, 0), h - 1)
                    let d = abs(lum(blurred(ya * w + xa)) - lum(blurred(yb * w + xb)))
                    step += gap > 0.02 ? min(d / gap, 1.5) : 0
                }
            }
        }
        guard L >= 0, L < pal.count, base != L else { continue }
        let n = q.count
        let inked = border > 0 && Float(ink) / Float(border) > 0.4
        let crisp = toBase > 0 && step / Float(toBase) > 0.6
        let hugsOutline = Float(rim) / Float(max(n, 1)) > 0.25 && n > mask.count / 60
        // a marking has body (at least ~4 px wide); thin same-hue strokes are shading lines
        let thick = n >= 2 * max(border, 1)
        let pattern = n >= 6 && (inked || (crisp && thick && !hugsOutline))
        if !pattern { for p in q { out[p] = base } }
    }
    // A pattern whose tone is close to a shadow tone shares its colour cluster, so the test above
    // sees one big shadow region. Look again with finer clusters: a darker, crisp-edged blob of the
    // same material that does not hug the outline is a marking and comes back.
    let paint = smoothPaint(v.img, mask)
    var samples = [V3]()
    for i in 0..<(w * h) where mask.m[i] { samples.append(paint.rgb(i % w, i / w)) }
    let fine = quantize(samples, k: min(pal.count + 8, 24))
    let flab = labelMap(paint, fine)
    let fhsv = fine.map(hsvOf)
    var fseen = [Bool](repeating: false, count: w * h)
    for s0 in 0..<(w * h) where mask.m[s0] && !fseen[s0] {
        let F = flab[s0]
        q.removeAll(keepingCapacity: true); q.append(s0); fseen[s0] = true
        var head = 0, rim = 0, border = 0, edges = 0
        var step: Float = 0
        var coarse = [Int: Int]()
        while head < q.count {
            let p = q[head]; head += 1
            if v.sdist[p] < band { rim += 1 }
            coarse[out[p], default: 0] += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if flab[n2] == F { if !fseen[n2] && mask.m[n2] { fseen[n2] = true; q.append(n2) }; continue }
                border += 1
                guard mask.m[n2] else { continue }
                let gap = abs(lum(fine[F]) - lum(fine[flab[n2]]))
                guard gap > 0.03 else { continue }
                edges += 1
                let xa = min(max(x - 2 * dx, 0), w - 1), ya = min(max(y - 2 * dy, 0), h - 1)
                let xb = min(max(nx + 2 * dx, 0), w - 1), yb = min(max(ny + 2 * dy, 0), h - 1)
                step += min(abs(lum(blurred(ya * w + xa)) - lum(blurred(yb * w + xb))) / gap, 1.5)
            }
        }
        let n = q.count
        guard n >= 6, n >= 2 * max(border, 1), n < mask.count / 10, Float(rim) / Float(n) < 0.15,
              let cur = coarse.max(by: { $0.value < $1.value })?.key, cur >= 0, cur < pal.count else { continue }
        // only blobs that were flattened into a body colour, darker than it, same hue
        let B = hsv[cur], T = fhsv[F]
        let dh = min(abs(B.h - T.h), 1 - abs(B.h - T.h))
        guard B.s > 0.25, T.s > 0.25, dh < 0.05, T.v < B.v - 0.06,
              edges > 0, step / Float(edges) > 0.6, Float(edges) > 0.6 * Float(border) else { continue }
        // closest existing tone that is not the body colour itself
        var best = -1, bd = Float.infinity
        for (i, c) in pal.enumerated() where i != cur {
            let d = simd_length(c - fine[F])
            if d < bd { bd = d; best = i }
        }
        if best >= 0 && bd < 0.2 { for p in q { out[p] = best } }
    }
    return out
}

/// A thin band of a darker tone of the same colour left between merged shading regions (the edge
/// of a smooth shadow on glossy art) is not a drawn line: it goes to the colour around it.
/// Real line art (near-black or greyish) and lines of another hue are kept.
func dropShadowSlivers(_ lab: [Int], _ mask: Mask, _ pal: [V3]) -> [Int] {
    let w = mask.w, h = mask.h
    let hsv = pal.map(hsvOf)
    func lum(_ c: V3) -> Float { 0.3 * c.x + 0.59 * c.y + 0.11 * c.z }
    var out = lab
    var seen = [Bool](repeating: false, count: w * h)
    var q: [Int] = []
    for s0 in 0..<(w * h) where mask.m[s0] && !seen[s0] {
        let L = lab[s0]
        q.removeAll(keepingCapacity: true); q.append(s0); seen[s0] = true
        var head = 0, border = 0
        var nb = [Int: Int]()
        while head < q.count {
            let p = q[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
                let n2 = ny * w + nx
                if lab[n2] == L { if mask.m[n2] && !seen[n2] { seen[n2] = true; q.append(n2) }; continue }
                border += 1
                if mask.m[n2] { nb[lab[n2], default: 0] += 1 }
            }
        }
        let len = Float(max(border, 2)) / 2, thick = Float(q.count) / len
        guard L >= 0, L < pal.count, thick <= 6, len >= 5 * thick,   // long and thin, not a spot
              let (M, c) = nb.max(by: { $0.value < $1.value }), M >= 0, M < pal.count,
              Float(c) > 0.5 * Float(border) else { continue }
        let A = hsv[L], B = hsv[M]
        let ink = lum(pal[L]) < 0.12 || A.s < 0.35
        let dh = min(abs(A.h - B.h), 1 - abs(A.h - B.h))
        guard !ink, A.s >= 0.25, B.s >= 0.25, dh < 0.05, A.v < B.v else { continue }
        for p in q { out[p] = M }
    }
    return out
}

func cleanLabels(_ v: PreparedView, _ pal: [V3], remap: [Int]? = nil, delight: Bool = false) -> [Int] {
    let w = v.mask.w, h = v.mask.h
    let lineW = max(1, Int((v.heightPx / 90).rounded()))
    var lab = labelMap(delight ? smoothPaint(v.img, v.mask) : v.img, pal)
    if let r = remap { lab = lab.map { r[$0] } }
    let strokes = interiorStrokes(v, pal, remap: remap, lineW: lineW)
    if delight {  // while line art still separates the parts
        lab = modeFilter(lab, w, h, radius: 1, iterations: 2, k: pal.count)
        lab = absorbSpecks(lab, v.mask, minSize: max(8, v.mask.count / 1500))
        lab = mergeShading(lab, v.mask, pal, insideDist: v.sdist, band: Float(2 * lineW + 2))
    }
    lab = removeLineArt(lab, w, h, pal, width: lineW, insideDist: v.sdist)
    lab = modeFilter(lab, w, h, radius: 1, iterations: 2, k: pal.count)
    if delight { lab = removeHighlights(lab, v.mask, pal) }
    lab = absorbSpecks(lab, v.mask, minSize: max(6, 4 * lineW * lineW))
    // thin face lines (mouth, brows, closed eyes) are drawn features, not shading: put them back
    for (p, l) in strokes { lab[p] = l }
    lab = deAlias(lab, w, h, pal)
    if delight {
        lab = unifyMaterials(lab, v, pal, band: Float(2 * lineW + 2))
        lab = dropShadowSlivers(lab, v.mask, pal)
    }
    // outside the silhouette: nearest inside label (BFS), so rim texels never show background
    // the silhouette rim band still carries anti-aliased outline colours: refill it from inside too
    let band = Float(2 * lineW + 1)
    var out = (0..<(w * h)).map { v.mask.m[$0] && v.sdist[$0] >= band ? lab[$0] : -1 }
    if !out.contains(where: { $0 >= 0 }) { out = (0..<(w * h)).map { v.mask.m[$0] ? lab[$0] : -1 } }
    var q = (0..<(w * h)).filter { out[$0] >= 0 }
    var head = 0
    while head < q.count {
        let p = q[head]; head += 1
        let x = p % w, y = p / w
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx, ny = y + dy
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
            let n2 = ny * w + nx
            if out[n2] < 0 { out[n2] = out[p]; q.append(n2) }
        }
    }
    // the flat underside samples the lowest rows of the view: keep them plain body colour,
    // otherwise any mark there is stretched across the whole bottom
    var lowest = [Int](repeating: -1, count: w)
    var topRow = h
    for y in 0..<h { for x in 0..<w where v.mask.m[y * w + x] { lowest[x] = y; topRow = min(topRow, y) } }
    let maskH = (lowest.max() ?? 0) - topRow + 1
    let zone = max(4, Int(Float(maskH) * 0.04))
    // per column, continue the largest region found just above the zone (the body or a foot),
    // never a small spot that happens to sit there
    var comp = [Int](repeating: -1, count: w * h)
    var compArea = [Int]()
    var cq = [Int]()
    for s0 in 0..<(w * h) where comp[s0] < 0 {
        let id = compArea.count
        cq.removeAll(keepingCapacity: true); cq.append(s0); comp[s0] = id
        var head = 0
        while head < cq.count {
            let p = cq[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                let n2 = ny * w + nx
                if comp[n2] < 0 && out[n2] == out[p] { comp[n2] = id; cq.append(n2) }
            }
        }
        compArea.append(cq.count)
    }
    let snapshot = out
    for x in 0..<w where lowest[x] >= 0 {
        var best = -1, bestArea = -1
        for y in max(0, lowest[x] - 3 * zone)..<max(0, lowest[x] - zone) {
            let p = y * w + x
            if compArea[comp[p]] > bestArea { bestArea = compArea[comp[p]]; best = snapshot[p] }
        }
        guard best >= 0 else { continue }
        for y in max(0, lowest[x] - zone)..<h { out[y * w + x] = best }
    }
    return out.map { max($0, 0) }
}

/// Back of a monster drawn only from the front: keep colour regions that reach the outline
/// (body, ears, feet...) and paint over interior-only details (eyes, mouth, belly).
func backFallback(_ lab: [Int], _ mask: Mask) -> [Int] {
    let w = mask.w, h = mask.h
    var comp = [Int32](repeating: -1, count: w * h)
    var out = lab
    var queue = [Int]()
    var cid: Int32 = 0
    for s0 in 0..<(w * h) where mask.m[s0] && comp[s0] < 0 {
        queue.removeAll(keepingCapacity: true)
        queue.append(s0)
        comp[s0] = cid
        var touches = false
        var head = 0
        while head < queue.count {
            let p = queue[head]; head += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                if nx < 0 || ny < 0 || nx >= w || ny >= h { touches = true; continue }
                let q = ny * w + nx
                if !mask.m[q] { touches = true; continue }
                if comp[q] < 0 && lab[q] == lab[s0] { comp[q] = cid; queue.append(q) }
            }
        }
        if !touches { for p in queue { out[p] = -1 } }
        cid += 1
    }
    var pending = out.filter { $0 < 0 }.count
    var iter = 0
    while pending > 0 && iter < max(w, h) {
        iter += 1
        var next = out
        for y in 0..<h {
            for x in 0..<w where out[y * w + x] < 0 {
                var counts = [Int: Int]()
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                    let l = out[ny * w + nx]
                    if l >= 0 { counts[l, default: 0] += 1 }
                }
                if let b = counts.max(by: { $0.value < $1.value }) { next[y * w + x] = b.key; pending -= 1 }
            }
        }
        out = next
    }
    return out.map { max($0, 0) }
}

/// Back of a monster drawn only from the front, in the picture's own colours: the front-only
/// details (eyes, mouth, belly marks — the regions `backFallback` paints over) are filled from
/// the colours around them, and the fine texture (scales, cracks, brush work) is continued into
/// the hole by mirroring it across the hole's edge. The back is a touch darker, like most animals.
func synthBackColours(_ img: RGBAImage, _ mask: Mask, sdist: [Float], front lab: [Int], back blab: [Int]) -> [V3] {
    let w = mask.w, h = mask.h, n = w * h
    let col = (0..<n).map { img.rgb($0 % w, $0 / w) }
    func morph(_ a: [Bool], _ r: Int, grow: Bool) -> [Bool] {
        let f = boxBlur(a.map { $0 ? 1 : 0 }, w, h, radius: r)
        return f.map { grow ? $0 > 0.01 : $0 > 0.99 }
    }
    // local thickness: max of the distance field nearby
    let R = max(4, min(w, h) / 20)
    var lm = sdist
    for pass in 0..<2 {
        var o = lm
        for y in 0..<h {
            for x in 0..<w {
                var m: Float = -1e9
                for d in -R...R {
                    let xx = pass == 0 ? min(max(x + d, 0), w - 1) : x, yy = pass == 1 ? min(max(y + d, 0), h - 1) : y
                    m = max(m, lm[yy * w + xx])
                }
                o[y * w + x] = m
            }
        }
        lm = o
    }
    let maxLm = (0..<n).filter { mask.m[$0] }.map { lm[$0] }.max() ?? 1
    // 1. drawn details (eyes, mouth, gems…): colours that cover little of the picture, on the
    //    thick parts (thin horns and claws keep theirs); whatever they enclose goes too (pupils)
    let sel = (0..<n).map { mask.m[$0] && sdist[$0] >= 1.5 }
    var samples: [V3] = []
    let step = max(1, sel.filter { $0 }.count / 6000)
    var c0 = 0
    for i in 0..<n where sel[i] { if c0 % step == 0 { samples.append(col[i]) }; c0 += 1 }
    var detail = [Bool](repeating: false, count: n)
    if samples.count > 50 {
        let pal = quantize(samples, k: 8)
        func near(_ c: V3) -> Int {
            var b = 0, bd = Float.infinity
            for (j, p) in pal.enumerated() { let d = simd_length_squared(c - p); if d < bd { bd = d; b = j } }
            return b
        }
        var labI = [Int](repeating: -1, count: n), cnt = [Int](repeating: 0, count: pal.count)
        for i in 0..<n where sel[i] { labI[i] = near(col[i]); cnt[labI[i]] += 1 }
        let total = max(cnt.reduce(0, +), 1)
        var body = Set<Int>(), acc = 0
        for j in pal.indices.sorted(by: { cnt[$0] > cnt[$1] }) {
            if Float(acc) / Float(total) >= 0.8 { break }
            body.insert(j); acc += cnt[j]
        }
        for i in 0..<n where sel[i] && !body.contains(labI[i]) && lm[i] > 0.4 * maxLm { detail[i] = true }
        detail = morph(morph(detail, 1, grow: false), 3, grow: true)
        // fill enclosed holes: non-detail not reachable from the border through non-detail
        var reach = [Bool](repeating: false, count: n), q: [Int] = []
        for x in 0..<w { for y in [0, h - 1] where !detail[y * w + x] && !reach[y * w + x] { reach[y * w + x] = true; q.append(y * w + x) } }
        for y in 0..<h { for x in [0, w - 1] where !detail[y * w + x] && !reach[y * w + x] { reach[y * w + x] = true; q.append(y * w + x) } }
        var hd = 0
        while hd < q.count {
            let p = q[hd]; hd += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
                let j = ny * w + nx
                if !detail[j] && !reach[j] { reach[j] = true; q.append(j) }
            }
        }
        for i in 0..<n { detail[i] = (detail[i] || !reach[i]) && mask.m[i] }
    }
    // 2. the middle of every part faces the viewer in the picture (face, belly); only the band
    //    along the outline describes how the part looks from behind
    var feat = [Bool](repeating: false, count: n)
    for i in 0..<n where mask.m[i] && (detail[i] || sdist[i] < 1.5 || sdist[i] > 0.4 * lm[i]) { feat[i] = true }
    guard feat.contains(true) else { return col.map { $0 * 0.93 } }
    // 3. low frequencies: the part's own colour with the details removed, heavily blurred
    let k2: [Float] = (0..<n).map { mask.m[$0] && !detail[$0] && sdist[$0] >= 2 ? 1 : 0 }
    var lf = col, done = feat.map { !$0 }
    for r in [max(6, R / 2), 12, 24, 48] {
        let wb = boxBlur(k2, w, h, radius: r)
        let cb = (0..<3).map { c in boxBlur((0..<n).map { k2[$0] * col[$0][c] }, w, h, radius: r) }
        for i in 0..<n where !done[i] && wb[i] > 0.15 { lf[i] = V3(cb[0][i], cb[1][i], cb[2][i]) / wb[i]; done[i] = true }
        if !done.contains(false) { break }
    }
    do {
        var m = V3.zero, c: Float = 0
        for i in 0..<n where k2[i] > 0 { m += col[i]; c += 1 }
        if c > 0 { for i in 0..<n where !done[i] { lf[i] = m / c } }
    }
    // 4. fine texture of the outline band, mirrored across the nearest band pixel
    let known: [Float] = (0..<n).map { mask.m[$0] && !feat[$0] ? 1 : 0 }
    let k3 = boxBlur(known, w, h, radius: 3)
    let c3 = (0..<3).map { c in boxBlur((0..<n).map { known[$0] * col[$0][c] }, w, h, radius: 3) }
    var hf = [V3](repeating: .zero, count: n)
    for i in 0..<n where known[i] > 0 && k3[i] > 0.05 { hf[i] = col[i] - V3(c3[0][i], c3[1][i], c3[2][i]) / k3[i] }
    var src = [Int](repeating: -1, count: n), queue: [Int] = []
    for i in 0..<n where known[i] > 0 { src[i] = i; queue.append(i) }
    var head = 0
    while head < queue.count {
        let p = queue[head]; head += 1
        let x = p % w, y = p / w
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx, ny = y + dy
            guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
            let q = ny * w + nx
            if src[q] < 0 { src[q] = src[p]; queue.append(q) }
        }
    }
    // 5. the picture's own fine texture (scales, cracks, brush work) copied in whole patches: each
    //    filled region takes it from one offset where the body has plain texture, so it stays
    //    coherent instead of smeared; falls back to the mirrored outline texture
    // never from around the drawn details: a face is more than its eyes (brows, teeth, wrinkles)
    let nearDetail = morph(detail, max(3, R * 3 / 2), grow: true)
    let tsrc: [Float] = (0..<n).map { mask.m[$0] && !nearDetail[$0] && sdist[$0] >= 2 ? 1 : 0 }
    let t2 = boxBlur(tsrc, w, h, radius: 2)
    let tc2 = (0..<3).map { c in boxBlur((0..<n).map { tsrc[$0] * col[$0][c] }, w, h, radius: 2) }
    var fine = [V3](repeating: .zero, count: n)
    for i in 0..<n where tsrc[i] > 0 && t2[i] > 0.05 { fine[i] = col[i] - V3(tc2[0][i], tc2[1][i], tc2[2][i]) / t2[i] }
    var comp = [Int](repeating: -1, count: n)
    var comps: [[Int]] = []
    for i in 0..<n where feat[i] && comp[i] < 0 {
        var q = [i]; comp[i] = comps.count; var hd = 0
        while hd < q.count {
            let p = q[hd]; hd += 1
            let x = p % w, y = p / w
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
                let j = ny * w + nx
                if feat[j] && comp[j] < 0 { comp[j] = comps.count; q.append(j) }
            }
        }
        comps.append(q)
    }
    var offs: [(Int, Int)] = []
    for k in 1...5 { for a in 0..<8 {
        let ang = Float(a) * .pi / 4 + Float(k) * 0.37
        offs.append((Int((cosf(ang) * Float(k * R)).rounded()), Int((sinf(ang) * Float(k * R)).rounded())))
    } }
    var fineSrc = [Int](repeating: -1, count: n)
    for c in comps where c.count >= 4 {
        let sample = stride(from: 0, to: c.count, by: max(1, c.count / 400)).map { c[$0] }
        let ranked = offs.map { o -> (Int, (Int, Int)) in
            var hit = 0
            for i in sample {
                let x = i % w + o.0, y = i / w + o.1
                if x >= 0, y >= 0, x < w, y < h, tsrc[y * w + x] > 0 { hit += 1 }
            }
            return (hit, o)
        }.sorted { $0.0 > $1.0 }.prefix(4).map { $0.1 }
        for i in c {
            for o in ranked {
                let x = i % w + o.0, y = i / w + o.1
                if x >= 0, y >= 0, x < w, y < h, tsrc[y * w + x] > 0 { fineSrc[i] = y * w + x; break }
            }
        }
    }
    var out = col
    for i in 0..<n where feat[i] {
        var d = V3.zero
        if fineSrc[i] >= 0 {
            d = fine[fineSrc[i]] * 0.9
        } else if src[i] >= 0 {
            d = hf[src[i]]
            let bx = src[i] % w, by = src[i] / w
            let rx = 2 * bx - i % w, ry = 2 * by - i / w
            if rx >= 0, ry >= 0, rx < w, ry < h, known[ry * w + rx] > 0 { d = hf[ry * w + rx] }
            d *= 0.8
        }
        out[i] = lf[i] + d
    }
    // soften the filled area's edges
    let fm: [Float] = feat.map { $0 ? 1 : 0 }
    let sm = (0..<3).map { c in boxBlur((0..<n).map { out[$0][c] }, w, h, radius: 2) }
    let fb = boxBlur(fm, w, h, radius: 2)
    for i in 0..<n where fb[i] > 0 && fb[i] < 1 {   // only across the region's edge, not inside it
        let a = min(fb[i] * (1 - fb[i]) * 4, 1)
        out[i] = out[i] * (1 - a) + V3(sm[0][i], sm[1][i], sm[2][i]) * a
    }
    return out.map { simd_clamp($0 * 0.93, V3(repeating: 0), V3(repeating: 1)) }
}

/// Debug picture (8-bit greyscale PGM) into MF_DEBUG_DIR.
func debugPGM(_ name: String, _ v: [Float], _ w: Int, _ h: Int) {
    guard let dir = ProcessInfo.processInfo.environment["MF_DEBUG_DIR"] else { return }
    var d = Data("P5\n\(w) \(h)\n255\n".utf8)
    d.append(contentsOf: v.map { UInt8(min(max($0, 0), 1) * 255) })
    try? d.write(to: URL(fileURLWithPath: dir).appendingPathComponent(name + ".pgm"))
}

/// Max of `a` over a (2R+1)² square (separable).
func localMax(_ a: [Float], _ w: Int, _ h: Int, _ R: Int) -> [Float] {
    var cur = a
    for pass in 0..<2 {
        var o = cur
        for y in 0..<h {
            for x in 0..<w {
                var m: Float = -1e9
                for d in -R...R {
                    let xx = pass == 0 ? min(max(x + d, 0), w - 1) : x, yy = pass == 1 ? min(max(y + d, 0), h - 1) : y
                    m = max(m, cur[yy * w + xx])
                }
                o[y * w + x] = m
            }
        }
        cur = o
    }
    return cur
}

/// The rim of every part is where the side of the model takes its colour from: a few pixels of
/// the picture get stretched around the whole side. The drawn outline and anti-aliasing there
/// turn into streaks, so the rim band takes the colour just inside it instead (constant across
/// the band, so nothing stretches), softened along the outline.
struct RimFill {
    let order: [Int]          // band pixels, innermost first
    let w: Int, h: Int
    let sdist: [Float]
    let inBand: [Bool]
    let lm: [Float]
    init(mask: Mask, sdist: [Float]) {
        w = mask.w; h = mask.h; self.sdist = sdist
        let R = max(4, min(w, h) / 20)
        let lm = localMax(sdist, w, h, R)
        self.lm = lm
        var band = [Bool](repeating: false, count: w * h)
        for i in 0..<(w * h) {
            if mask.m[i] {
                let b = min(max(2, 0.18 * lm[i]), 0.5 * lm[i])
                band[i] = sdist[i] < b
            } else {
                band[i] = sdist[i] > -3
            }
        }
        inBand = band
        order = (0..<(w * h)).filter { band[$0] }.sorted { sdist[$0] > sdist[$1] }
    }
    private func sources(_ i: Int) -> [Int] {
        let x = i % w, y = i / w
        var r: [Int] = []
        for dy in -1...1 { for dx in -1...1 where dx != 0 || dy != 0 {
            let nx = x + dx, ny = y + dy
            guard nx >= 0, ny >= 0, nx < w, ny < h else { continue }
            let j = ny * w + nx
            if sdist[j] > sdist[i] + 0.01 { r.append(j) }
        } }
        return r
    }
    func fill(_ c: [V3]) -> [V3] {
        var out = c
        for i in order {
            let src = sources(i)
            guard !src.isEmpty else { continue }
            var a = V3.zero
            for j in src { a += out[j] }
            out[i] = a / Float(src.count)
        }
        for _ in 0..<2 {  // along the outline
            var o2 = out
            for i in order {
                let x = i % w, y = i / w
                var a = out[i], n: Float = 1
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x + dx, ny = y + dy
                    guard nx >= 0, ny >= 0, nx < w, ny < h, inBand[ny * w + nx] else { continue }
                    a += out[ny * w + nx]; n += 1
                }
                o2[i] = a / n
            }
            out = o2
        }
        return out
    }
    func fill(_ lab: [Int], k: Int) -> [Int] {
        var out = lab
        var votes = [Int](repeating: 0, count: k)
        for i in order {
            let src = sources(i)
            guard !src.isEmpty else { continue }
            for j in 0..<k { votes[j] = 0 }
            for j in src { votes[out[j]] += 1 }
            var best = out[src[0]]
            for j in 0..<k where votes[j] > votes[best] { best = j }
            out[i] = best
        }
        return out
    }
}

/// Front/back projected texture: left half = front view, right half = back (in front-view pixel space).
struct TextureAtlas {
    let w: Int
    let h: Int
    let rgba: [UInt8]
    let uvOf: (V3, Bool) -> SIMD2<Float>
    let behind: (V3) -> Bool

    func sample(_ uv: SIMD2<Float>) -> V3 {
        let x = min(max(Int(uv.x * Float(w)), 0), w - 1), y = min(max(Int(uv.y * Float(h)), 0), h - 1)
        let o = (y * w + x) * 4
        return V3(Float(rgba[o]), Float(rgba[o + 1]), Float(rgba[o + 2])) / 255
    }
}

// MARK: - one view (front / side / back) prepared for modelling ------------------------------
struct PreparedView {
    let img: RGBAImage      // colour-bled image
    let mask: Mask
    let sdist: [Float]      // signed distance in pixels (+ inside)
    let groundDist: [Float] // inside distance ignoring the bottom edge (ground contact)
    let x0: Int, x1: Int, y0: Int, y1: Int
    var heightPx: Float { Float(y1 - y0 + 1) }
    var centerX: Float { Float(x0 + x1) / 2 }

    init?(_ raw: RGBAImage, mirror: Bool = false, smoothing: Float = 1) {
        var im = raw
        if mirror {
            var px = im.px
            for y in 0..<im.h { for x in 0..<im.w { for c in 0..<4 { px[(y * im.w + x) * 4 + c] = im.px[(y * im.w + (im.w - 1 - x)) * 4 + c] } } }
            im.px = px
        }
        let raw = subjectMask(im)
        guard raw.count > 30 else { return nil }
        let rb = raw.bbox
        // wide enough to melt pixel-art stair steps, narrow enough to keep horns/ears
        let mk = smoothMask(raw, radius: max(1, Int((Float(rb.y1 - rb.y0) / 45 * smoothing).rounded())))
        guard mk.count > 30 else { return nil }
        self.init(img: bleedColors(im, mk), mask: mk)
    }

    /// A view with a given silhouette (e.g. the body with marked limbs taken out).
    init(img: RGBAImage, mask mk: Mask) {
        let bb = mk.bbox
        mask = mk
        self.img = img
        let din = edt(mk.m, mk.w, mk.h)
        let dout = edt(mk.m.map { !$0 }, mk.w, mk.h)
        sdist = (0..<(mk.w * mk.h)).map { mk.m[$0] ? din[$0] - 0.5 : -(dout[$0] - 0.5) }
        x0 = bb.x0; x1 = bb.x1; y0 = bb.y0; y1 = bb.y1
        // ground contact: extend the silhouette below its lowest rows so the bottom edge is not
        // treated as an outline (the body keeps its thickness down to the floor)
        let ext = max(8, (bb.y1 - bb.y0) / 2)
        let H2 = mk.h + ext
        var em = [Bool](repeating: false, count: mk.w * H2)
        for y in 0..<mk.h { for x in 0..<mk.w { em[y * mk.w + x] = mk.m[y * mk.w + x] } }
        let contactRows = max(1, (bb.y1 - bb.y0) / 40)
        for x in 0..<mk.w {
            var touches = false
            for y in max(0, bb.y1 - contactRows)...bb.y1 where mk.m[y * mk.w + x] { touches = true; break }
            if touches { for y in (bb.y1 + 1)..<H2 { em[y * mk.w + x] = true } }
        }
        let gd = edt(em, mk.w, H2)
        groundDist = (0..<(mk.w * mk.h)).map { mk.m[$0] ? gd[$0] - 0.5 : 0 }
    }

    @inline(__always) func bilinear(_ a: [Float], _ x: Float, _ y: Float, outside: Float) -> Float {
        if x < 0 || y < 0 || x > Float(mask.w - 1) || y > Float(mask.h - 1) { return outside }
        let ix = min(Int(x), mask.w - 2), iy = min(Int(y), mask.h - 2)
        let fx = x - Float(ix), fy = y - Float(iy)
        let a00 = a[iy * mask.w + ix], a10 = a[iy * mask.w + ix + 1]
        let a01 = a[(iy + 1) * mask.w + ix], a11 = a[(iy + 1) * mask.w + ix + 1]
        return (a00 * (1 - fx) + a10 * fx) * (1 - fy) + (a01 * (1 - fx) + a11 * fx) * fy
    }

    /// Cubic B-spline sample (C2-smooth): bilinear is only C0, and its kinks at every pixel
    /// show up as a grainy, faceted surface under toon shading.
    func bspline(_ a: [Float], _ x: Float, _ y: Float, outside: Float) -> Float {
        if x < -1 || y < -1 || x > Float(mask.w) || y > Float(mask.h) { return outside }
        let ix = Int(x.rounded(.down)), iy = Int(y.rounded(.down))
        let fx = x - Float(ix), fy = y - Float(iy)
        @inline(__always) func wts(_ t: Float) -> (Float, Float, Float, Float) {
            let t2 = t * t, t3 = t2 * t
            return ((1 - t) * (1 - t) * (1 - t) / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6)
        }
        let wx = wts(fx), wy = wts(fy)
        let wxa = [wx.0, wx.1, wx.2, wx.3], wya = [wy.0, wy.1, wy.2, wy.3]
        var sum: Float = 0
        for j in 0..<4 {
            let yy = min(max(iy - 1 + j, 0), mask.h - 1)
            var row: Float = 0
            for i in 0..<4 {
                let xx = min(max(ix - 1 + i, 0), mask.w - 1)
                row += wxa[i] * a[yy * mask.w + xx]
            }
            sum += wya[j] * row
        }
        return sum
    }

    func color(_ x: Float, _ y: Float) -> V3 {
        let ix = min(max(Int(x.rounded()), 0), img.w - 1), iy = min(max(Int(y.rounded()), 0), img.h - 1)
        return img.rgb(ix, iy)
    }
}

/// Solves  ∇²u = -1  inside the region, u = 0 outside (coarse-to-fine SOR).
/// sqrt(4u) of a disc is exactly a hemisphere; thin parts become round tubes; no ridges.
func poissonInflate(_ inside: [Bool], _ w: Int, _ h: Int) -> [Float] {
    var u = [Float](repeating: 0, count: w * h)
    var iters = 40
    if w * h > 3000 && w > 8 && h > 8 {
        let cw = (w + 1) / 2, ch = (h + 1) / 2
        var cin = [Bool](repeating: false, count: cw * ch)
        for y in 0..<ch {
            for x in 0..<cw {
                var c = 0
                for dy in 0...1 { for dx in 0...1 {
                    let xx = 2 * x + dx, yy = 2 * y + dy
                    if xx < w && yy < h && inside[yy * w + xx] { c += 1 }
                } }
                cin[y * cw + x] = c >= 2
            }
        }
        let uc = poissonInflate(cin, cw, ch)
        for y in 0..<h { for x in 0..<w where inside[y * w + x] { u[y * w + x] = 4 * uc[(y / 2) * cw + x / 2] } }
    } else {
        iters = 600
    }
    let omega: Float = 1.85
    for _ in 0..<iters {
        for y in 0..<h {
            for x in 0..<w where inside[y * w + x] {
                let l = x > 0 ? u[y * w + x - 1] : 0, r = x < w - 1 ? u[y * w + x + 1] : 0
                let t = y > 0 ? u[(y - 1) * w + x] : 0, b = y < h - 1 ? u[(y + 1) * w + x] : 0
                let i = y * w + x
                u[i] += omega * ((l + r + t + b + 1) / 4 - u[i])
            }
        }
    }
    return u
}

/// Height map (pixels) of the inflated surface. Inside: sqrt(c·u) with c from `roundness`
/// (c = 4: spheres for round blobs). Outside: the negative distance, so the field's sign is right.
/// With `ground`, the region is extended below the bottom edge: the floor contact is not an
/// outline, so the body keeps its full depth down to a flat base.
func inflationMap(_ v: PreparedView, roundness: Float, ground: Bool) -> [Float] {
    let w = v.mask.w, h = v.mask.h
    var region = v.mask.m
    var H2 = h
    if ground {
        // short virtual continuation below the floor: enough for a flat, stable base, short enough
        // that a round body still narrows towards the floor (no barrel-shaped lower half)
        let ext = max(6, Int(v.heightPx * 0.2))
        H2 = h + ext
        region = [Bool](repeating: false, count: w * H2)
        for i in 0..<(w * h) { region[i] = v.mask.m[i] }
        // contact band: the lowest ~12% of the figure. A rounded bottom only touches the floor at
        // one point; using a band keeps the whole lower body evenly deep (no bulge under the face).
        let band = max(2, Int(v.heightPx * 0.12))
        // the continuation length tapers smoothly with how close each column reaches the floor,
        // so there is no step in thickness at the edge of the contact band
        for x in 0..<w {
            var lowest = -1
            for y in stride(from: v.y1, through: max(0, v.y1 - band), by: -1) where v.mask.m[y * w + x] { lowest = y; break }
            if lowest < 0 { continue }
            let closeness = smooth01(1 - Float(v.y1 - lowest) / Float(band))
            let len = Int((Float(v.y1 - lowest) + Float(ext) * closeness).rounded())
            if len <= 0 { continue }
            for y in (lowest + 1)...min(H2 - 1, lowest + len) { region[y * w + x] = true }
        }
    }
    var u = poissonInflate(region, w, H2)
    // smooth u inside the region only (u = 0 outside is the boundary condition), then take the
    // square root: this keeps the round, vertical-tangent profile at the outline (no crease)
    let r = max(1, Int(v.heightPx / 70))
    for _ in 0..<2 {
        u = boxBlur(u, w, H2, radius: r)
        for i in 0..<(w * H2) where !region[i] { u[i] = 0 }
    }
    let c = 2 + 2 * clamp01(roundness)
    // The pixel mask's outline is a staircase; using it directly gives a ridge on the surface at
    // every pixel row (grainy, stripy toon shading on the sides). Continue u outside the mask as a
    // signed ramp, blur slightly, and let the zero crossing - the silhouette - become a smooth curve.
    var ub: Float = 0, nb = 0
    for y in 1..<(h - 1) { for x in 1..<(w - 1) where v.mask.m[y * w + x] {
        let i = y * w + x
        if !v.mask.m[i - 1] || !v.mask.m[i + 1] || !v.mask.m[i - w] || !v.mask.m[i + w] { ub += u[i]; nb += 1 }
    } }
    ub = max(nb > 0 ? ub / Float(nb) : 1, 1e-3)
    var us = [Float](repeating: 0, count: w * h)
    for i in 0..<(w * h) { us[i] = v.mask.m[i] ? u[i] : v.sdist[i] * ub }
    for _ in 0..<2 { us = boxBlur(us, w, h, radius: 1) }
    var t = [Float](repeating: 0, count: w * h)
    for i in 0..<(w * h) { t[i] = us[i] > 0 ? sqrt(c * us[i]) : us[i] / ub }
    return t
}

/// Loose crumbs (a stray pixel of a claw, a speck of the ground shadow) become tiny separate
/// pieces of mesh: every connected piece below `minFrac` of all triangles is dropped.
func dropCrumbs(_ nv: Int, _ fs: [Tri], minFrac: Float) -> [Tri] {
    var par = Array(0..<nv)
    func find(_ x: Int) -> Int { var x = x; while par[x] != x { par[x] = par[par[x]]; x = par[x] }; return x }
    for t in fs {
        let a = find(Int(t.x)), b = find(Int(t.y)), c = find(Int(t.z))
        par[b] = a; par[find(c)] = a
    }
    var cnt = [Int: Int]()
    for t in fs { cnt[find(Int(t.x)), default: 0] += 1 }
    let minN = Int(Float(fs.count) * minFrac)
    guard cnt.count > 1 else { return fs }
    return fs.filter { cnt[find(Int($0.x))]! >= minN }
}

// MARK: - generic implicit-surface mesher ----------------------------------------------------
func meshImplicit(_ f: (V3) -> Float, lo: V3, hi: V3, h: Float, smoothIters: Int = 4) -> Mesh {
    let n = (Int(ceil((hi.x - lo.x) / h)) + 1, Int(ceil((hi.y - lo.y) / h)) + 1, Int(ceil((hi.z - lo.z) / h)) + 1)
    var F = [Float](repeating: 1, count: n.0 * n.1 * n.2)
    for i in 0..<n.0 { for j in 0..<n.1 { for k in 0..<n.2 {
        F[(i * n.1 + j) * n.2 + k] = f(lo + V3(Float(i), Float(j), Float(k)) * h)
    } } }
    var (v, faces) = surfaceNets(F, n: n, lo: lo, h: h)
    (v, faces) = compact(v, faces)
    faces = dropCrumbs(v.count, faces, minFrac: 0.004)
    (v, faces) = compact(v, faces)
    let nb = neighbors(v.count, faces)
    func grad(_ p: V3) -> V3 {
        let e = h * 0.5
        return V3(f(p + V3(e, 0, 0)) - f(p - V3(e, 0, 0)), f(p + V3(0, e, 0)) - f(p - V3(0, e, 0)),
                  f(p + V3(0, 0, e)) - f(p - V3(0, 0, e))) / (2 * e)
    }
    func project(_ v: inout [V3]) {
        for i in v.indices {
            let s = v[i]
            var p = s
            for _ in 0..<2 {
                let g = grad(p)
                p -= (f(p) / max(simd_dot(g, g), 1e-6)) * g
            }
            let d = p - s, l = simd_length(d)
            v[i] = l > h * 0.7 ? s + d * (h * 0.7 / l) : p
        }
    }
    project(&v)
    taubin(&v, nb, iters: smoothIters)
    project(&v)
    let nrm = v.map { unit(grad($0)) }
    fixOrientation(v, &faces, nrm)
    return Mesh(verts: v, faces: faces, normals: nrm, cell: h)
}

// MARK: - image -> monster --------------------------------------------------------------------
enum ImageModelError: Error { case noFrontImage, noSubject }

let IMAGE_PARAM_DEFAULTS: [String: Float] = ["size": 1, "thickness": 1, "roundness": 0.9, "colors": 12, "delight": 1,
                                              "ground": 1, "smooth": 1, "limbs": 1, "raw": 0, "rawAuto": 1, "depthAI": 1, "shapeAI": 1]

func imageSpec(name: String, front: String, side: String? = nil, back: String? = nil,
               params: [String: Float] = [:], hint: String? = nil, marks: [ImageMark] = []) -> Spec {
    var p = IMAGE_PARAM_DEFAULTS
    for (k, v) in params { p[k] = v }
    var s = Spec(name: name, bodyType: .image, seed: 0, params: p, material: "skin")
    s.imageFront = front
    s.imageSide = side
    s.imageBack = back
    s.imageHint = (hint?.isEmpty ?? true) ? nil : hint
    s.imageMarks = marks.isEmpty ? nil : marks
    return s
}

func buildImageMonster(_ spec: Spec, quality: Quality, lods: Bool) -> Monster {
    let t0 = Date()
    let P = spec.params
    let size = P["size"] ?? 1, thick = P["thickness"] ?? 1, round = P["roundness"] ?? 0.85
    let ncol = Int((P["colors"] ?? 12).rounded())
    let loadM: (String?) -> ModelImage? = { n in n.flatMap { loadModelImage(MFImageDirectory.appendingPathComponent($0)) } }
    let load: (String?) -> RGBAImage? = { loadM($0)?.img }
    let smoothing = P["smooth"] ?? 1
    let frontM = loadM(spec.imageFront)
    guard let fr = frontM?.img, let front = PreparedView(fr, smoothing: smoothing) else {
        return fallbackMonster(spec, quality: quality, t0: t0)
    }
    let side = load(spec.imageSide).flatMap { PreparedView($0, smoothing: smoothing) }
    let back = load(spec.imageBack).flatMap { PreparedView($0, mirror: true, smoothing: smoothing) }

    let H = size                          // world height
    let s = H / front.heightPx            // world units per front pixel
    // AI depth (Depth Anything V2 on the Neural Engine): relative, larger = nearer, normalised to
    // 0...1 over the silhouette. Used for surface relief and for how far in front of or behind the
    // body each drawn part sits. Without the model everything works as before.
    let depthN: [Float]? = {
        guard (P["depthAI"] ?? 1) > 0.5, let raw = estimateDepth(fr) else { return nil }
        let inside = (0..<raw.count).filter { front.mask.m[$0] }.map { raw[$0] }.sorted()
        guard inside.count > 50 else { return nil }
        let lo = inside[inside.count / 50], hi = inside[inside.count * 49 / 50]
        guard hi - lo > 1e-6 else { return nil }
        return raw.map { min(max(($0 - lo) / (hi - lo), 0), 1) }
    }()
    let ground = (P["ground"] ?? 1) > 0.5
    // Parts drawn on the picture. Limbs (arm, leg, tail, tentacle, horn/ear) are modelled as round
    // tubes along their strokes; wings as thin plates over the region of the picture closest to the
    // wing stroke. Their pixels are taken out of the silhouette that gets inflated as the body.
    // Overlapping tubes go on different depth layers so crossing limbs stay separate.
    var markPx: [(kind: String, pts: [SIMD2<Float>])] = (spec.imageMarks ?? []).compactMap { mk in
        guard let fm = frontM, mk.points.count >= 2 else { return nil }
        return (mk.kind, mk.points.map { fm.map(SIMD2(min(max($0[0], 0), 1), min(max($0[1], 0), 1))) })
    }
    // nothing drawn: tentacles found in the silhouette are treated like drawn ones (round,
    // separate tubes instead of one inflated mass)
    let autoMarks = markPx.isEmpty
    let dbgOn0 = ProcessInfo.processInfo.environment["MF_DEBUG"] != nil
    if ProcessInfo.processInfo.environment["MF_DEBUG"] != nil {   // probe: does Vision see a person / a face?
        if let pose = detectHumanPose(front.img) {
            print("  pose: " + pose.sorted { $0.key < $1.key }.map { "\($0.key)=(\(Int($0.value.p.x)),\(Int($0.value.p.y)) \(String(format: "%.2f", $0.value.c)))" }.joined(separator: " "))
        } else { print("  pose: none") }
        if let face = detectFaceLandmarks(front.img) {
            print("  face: box \(face["box"] ?? []) eyes \(face["leftEye"]?.count ?? 0)/\(face["rightEye"]?.count ?? 0) nose \(face["nose"]?.count ?? 0)")
        } else { print("  face: none") }
    }
    if markPx.isEmpty && (P["limbs"] ?? 1) > 0.5 {
        let hints = RigHints(spec.imageHint ?? "")
        let found = detectLimbs(front, hints: hints).limbs
        for l in found where l.kind == .tentacle { markPx.append(("tentacle", l.path)) }
        // the note says it has wings: the longest wing found on each side becomes a thin plate
        // (a wing inflated like the body becomes a huge lump)
        if hints.wings {
            let midX = front.centerX
            for leftSide in [true, false] {
                let cand = found.filter { $0.kind == .wing && (($0.path.last!.x < midX) == leftSide) }
                if let best = cand.max(by: { $0.path.count < $1.path.count }) { markPx.append(("wing", best.path)) }
            }
        }
    }
    let tubeKinds: Set<String> = ["tentacle", "tail", "arm", "leg", "top"]
    var strokes: [(kind: String, pts: [SIMD2<Float>], r: [Float], layer: Int, plate: Bool)] = []
    var inflV = front
    var groundBody = ground
    let mw = front.mask.w, mhh = front.mask.h
    func sdAt(_ p: SIMD2<Float>) -> Float {
        front.sdist[min(max(Int(p.y.rounded()), 0), mhh - 1) * mw + min(max(Int(p.x.rounded()), 0), mw - 1)]
    }
    for (k, raw) in markPx where tubeKinds.contains(k) || k == "wing" {
        var pts: [SIMD2<Float>] = [raw[0]]
        for p in raw.dropFirst() {
            let a = pts.last!, n = max(Int(simd_distance(a, p) / 1.5), 1)
            for i in 1...n { pts.append(a + (p - a) * (Float(i) / Float(n))) }
        }
        guard pts.count >= 4 else { continue }
        if k != "wing" && k != "top" {   // horns/ears are short and sit on the head: not snapped
            // a hand-drawn line is rarely on the middle of the limb: pull each point to the
            // thickest spot nearby (the limb's centre line), then smooth out the wobble
            let rs = 5
            let keep = pts.count / 4   // the root part stays where it was drawn (inside the body)
            pts = pts.enumerated().map { i, p in
                if i < keep { return p }
                var best = p, bd = sdAt(p)
                for dy in -rs...rs { for dx in -rs...rs where dx * dx + dy * dy <= rs * rs {
                    let q = p + SIMD2(Float(dx), Float(dy))
                    let d = sdAt(q) - 0.25 * Float(dx * dx + dy * dy).squareRoot()  // prefer staying close
                    if d > bd { bd = d; best = q }
                } }
                return best
            }
            for _ in 0..<3 {
                var sm = pts
                for i in max(1, keep)..<max(pts.count - 1, max(1, keep)) { sm[i] = (pts[max(i - 2, 0)] + pts[i - 1] + pts[i] + pts[i + 1] + pts[min(i + 2, pts.count - 1)]) / 5 }
                pts = sm
            }
        }
        let sd = pts.map { max(sdAt($0), 1.5) }
        let tail = sd[(sd.count / 4)...].sorted()
        let cap = tail[tail.count / 2] * 1.6   // where strokes cross a clump the distance is too big
        var r = sd.map { min($0, cap) }
        if k != "wing" {
            // a limb drawn across a big merged silhouette (an arm in front of a wing) sees a huge
            // distance to the outline: no limb is thicker than ~15% of its length
            var len: Float = 0
            for i in 1..<pts.count { len += simd_distance(pts[i], pts[i - 1]) }
            // only when the distance is clearly not the limb's own (more than a quarter of its length)
            let med = r.sorted()[r.count / 2]
            if med > 0.25 * len {
                let lim = max(2.5, 0.15 * len)
                r = r.map { min($0, lim) }
            }
        }
        if k == "top" {  // a horn tapers to its tip and never gets thicker than its base
            let base = min(r[r.count / 4], cap)
            r = r.indices.map { i in min(r[i], base * (1 - 0.7 * Float(i) / Float(r.count - 1))) }
        }
        for i in r.indices.reversed() where i > r.count * 3 / 4 { r[i] = min(r[i], r[r.count * 3 / 4]) }
        strokes.append((k, pts, r, 0, k == "wing"))
    }
    // ---- person: Apple's body pose finds shoulders, elbows, hands, head and eyes even on many
    // drawings. Arms become limbs along shoulder -> elbow -> hand (drawn arms win), the head gets
    // a real head shape with a nose, and the rig a human skeleton.
    var personArms = 0
    var personArmFracs: [Int: (Float, Float)] = [:]   // stroke -> (elbow, wrist) fraction along it
    let pose: [String: (p: SIMD2<Float>, c: Float)] = (P["humanoid"] ?? 1) > 0.5 ? (detectHumanPose(front.img) ?? [:]) : [:]
    func pj(_ n: String, _ minC: Float = 0.25) -> SIMD2<Float>? { pose[n].flatMap { $0.c >= minC ? $0.p : nil } }
    let shoulderL = pj("left_shoulder_1_joint"), shoulderR = pj("right_shoulder_1_joint")
    let isPerson = pj("head_joint", 0.4) != nil && shoulderL != nil && shoulderR != nil
    let shoulderW: Float = (shoulderL != nil && shoulderR != nil) ? simd_distance(shoulderL!, shoulderR!) : 0
    if isPerson && !markPx.contains(where: { $0.kind == "arm" }) && (P["limbs"] ?? 1) > 0.5 {
        for side in ["left", "right"] {
            guard let sh = pj("\(side)_shoulder_1_joint"), let el = pj("\(side)_forearm_joint", 0.2),
                  let wr = pj("\(side)_hand_joint", 0.15) else { continue }
            // the hand goes on past the wrist (about a third of the forearm)
            let tip = wr + (wr - el) * 0.35
            // start a little inside the shoulder so the arm grows out of the body
            let root = sh + (sh - el) * 0.15
            var pts: [SIMD2<Float>] = []
            for (a, b) in [(root, el), (el, wr), (wr, tip)] {
                let n = max(Int(simd_distance(a, b) / 1.5), 1)
                for i in 0..<n { pts.append(a + (b - a) * (Float(i) / Float(n))) }
            }
            pts.append(tip)
            let rU = max(1.8, 0.17 * shoulderW), rF = max(1.5, 0.13 * shoulderW)
            let nU = max(Int(simd_distance(root, el) / 1.5), 1)
            let r: [Float] = pts.indices.map { i in i < nU ? rU - (rU - rF) * Float(i) / Float(nU) : rF }
            strokes.append(("arm", pts, r, 0, false))
            personArms += 1
            let l1 = simd_distance(root, el), l2 = simd_distance(el, wr), l3 = simd_distance(wr, tip)
            personArmFracs[strokes.count - 1] = (l1 / (l1 + l2 + l3), (l1 + l2) / (l1 + l2 + l3))
        }
    }
    let person: PersonModel? = (isPerson && (P["person"] ?? 1) > 0.5) ? PersonModel(pose: pose, img: front.img, mask: front.mask) : nil
    if dbgOn0 { print("  person: \(isPerson) model \(person != nil) arms \(personArms) shoulderW \(Int(shoulderW))") }
    var plateRegions: [Int: [Float]] = [:]   // stroke index -> signed distance map of its wing region
    var islandOwner = [Int](repeating: -1, count: front.mask.w * front.mask.h)  // pixel -> drawn part
    var bridges: [(si: Int, k: Int, p: SIMD2<Float>, r: Float)] = []   // island -> stroke point
    if !strokes.isEmpty {
        // depth layers: 0, +1, -1, +2, ... chosen so tubes that come close never share one
        let order = strokes.indices.filter { !strokes[$0].plate }.sorted { strokes[$0].pts[0].x < strokes[$1].pts[0].x }
        func conflict(_ i: Int, _ j: Int) -> Bool {
            let a = strokes[i], b = strokes[j]
            for (pi, p) in a.pts.enumerated() where pi > a.pts.count / 5 {
                for (qi, q) in b.pts.enumerated() where qi > b.pts.count / 5 {
                    if simd_distance(p, q) < (a.r[pi] + b.r[qi]) * 0.95 { return true }
                }
            }
            return false
        }
        var done: [Int] = []
        for i in order {
            let used = Set(done.filter { conflict(i, $0) }.map { strokes[$0].layer })
            strokes[i].layer = [0, 1, -1, 2, -2, 3, -3, 4, -4].first { !used.contains($0) } ?? 0
            done.append(i)
        }
        let core = front.sdist.max() ?? 1
        var m2 = front.mask
        // tubes: take their pixels out of the body silhouette
        for (sti, st) in strokes.enumerated() where !st.plate {
            let fromPose = sti >= strokes.count - personArms   // pose arms sit inside a merged outline
            for (i, p) in st.pts.enumerated() {
                // a wide band along the limb (no flaps of silhouette left beside the tube), but
                // tight at the tip so claws/toes beyond it stay attached to the tube's end
                let tipZone = i > st.pts.count * 3 / 4
                let rr = st.r[i] * (tipZone ? 1.02 : 1.5) + (tipZone ? 0.5 : 1)
                let ya = max(0, Int(p.y - rr)), yb = min(mhh - 1, Int(p.y + rr))
                let xa = max(0, Int(p.x - rr)), xb = min(mw - 1, Int(p.x + rr))
                guard ya <= yb, xa <= xb else { continue }  // stroke point outside the picture
                for y in ya...yb {
                    for x in xa...xb {
                        let d = simd_distance(SIMD2(Float(x), Float(y)), p)
                        // only pixels of something about as thick as this limb: the body next to
                        // the limb's root is thicker and stays
                        if d <= rr && (fromPose ? d <= st.r[i] * 1.3 + 1 : front.sdist[y * mw + x] <= st.r[i] * 1.25 + 1) { m2.m[y * mw + x] = false }
                    }
                }
            }
        }
        // wings: the membrane is whatever part of the picture is reached from the wing stroke
        // before it is reached from the body (geodesic, inside the silhouette). The body seed is
        // the area between where the drawn parts attach (convex hull of their roots) plus the
        // thickest point; a plain "thick = body" test fails because a membrane is thick too.
        let wingIdx = strokes.indices.filter { strokes[$0].plate }
        if !wingIdx.isEmpty {
            var owner = [Int](repeating: -2, count: mw * mhh)   // -2 unvisited, -1 body, else stroke
            var q = [Int]()
            func seed(_ i: Int, _ who: Int) {
                guard i >= 0, i < mw * mhh, m2.m[i], owner[i] == -2 else { return }
                owner[i] = who; q.append(i)
            }
            // body seed: hull of the stroke roots, segments between them, and the thickest point
            var roots = strokes.map { $0.pts[0] }
            if let mx = front.sdist.indices.max(by: { front.sdist[$0] < front.sdist[$1] }) {
                roots.append(SIMD2(Float(mx % mw), Float(mx / mw)))
            }
            let hull: [SIMD2<Float>] = {
                let ps = roots.sorted { $0.x == $1.x ? $0.y < $1.y : $0.x < $1.x }
                func cross(_ o: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
                    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
                }
                var lower: [SIMD2<Float>] = [], upper: [SIMD2<Float>] = []
                for p in ps { while lower.count >= 2 && cross(lower[lower.count - 2], lower[lower.count - 1], p) <= 0 { lower.removeLast() }; lower.append(p) }
                for p in ps.reversed() { while upper.count >= 2 && cross(upper[upper.count - 2], upper[upper.count - 1], p) <= 0 { upper.removeLast() }; upper.append(p) }
                return Array(lower.dropLast()) + Array(upper.dropLast())
            }()
            func inHull(_ p: SIMD2<Float>) -> Bool {
                guard hull.count >= 3 else { return false }
                for i in 0..<hull.count {
                    let a = hull[i], b = hull[(i + 1) % hull.count]
                    if (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) < 0 { return false }
                }
                return true
            }
            for y in 0..<mhh { for x in 0..<mw where inHull(SIMD2(Float(x), Float(y))) { seed(y * mw + x, -1) } }
            for i in 0..<roots.count {
                for j in (i + 1)..<roots.count {
                    let a = roots[i], b = roots[j], n = Int(simd_distance(a, b)) + 1
                    for k in 0...n {
                        let p = a + (b - a) * (Float(k) / Float(n))
                        seed(Int(p.y.rounded()) * mw + Int(p.x.rounded()), -1)
                    }
                }
            }
            // wing seeds: the stroke beyond its root part
            for wi in wingIdx {
                let pts = strokes[wi].pts
                for p in pts[(pts.count / 6)...] {
                    let x = Int(p.x.rounded()), y = Int(p.y.rounded())
                    if x >= 0, y >= 0, x < mw, y < mhh { owner[y * mw + x] = -2; seed(y * mw + x, wi) }
                }
            }
            // Competing growth (Dijkstra) from the body and the wing seeds. With the depth model a
            // step in depth is expensive to cross: the body does not spill down onto a wing lying
            // behind it, and a wing does not climb up onto the torso, arms or hair in front of it.
            // Wings also hang at most a little below their root.
            var wingMaxY = [Int: Float]()
            for wi in wingIdx {
                let pts = strokes[wi].pts
                let rootY = pts[0].y, topY = pts.map { $0.y }.min() ?? rootY
                wingMaxY[wi] = rootY + 0.8 * max(rootY - topY, 0.15 * front.heightPx)
            }
            let K: Float = (depthN != nil && (P["wingDepth"] ?? 1) > 0.5) ? 1.2 * front.heightPx : 0
            var cost = [Float](repeating: .infinity, count: mw * mhh)
            for i in q { cost[i] = 0 }
            var final = [Bool](repeating: false, count: mw * mhh)
            // binary heap of (cost, pixel)
            var heap: [(Float, Int)] = q.map { (0, $0) }
            func push(_ e: (Float, Int)) {
                heap.append(e); var i = heap.count - 1
                while i > 0 { let p = (i - 1) / 2; if heap[p].0 <= heap[i].0 { break }; heap.swapAt(p, i); i = p }
            }
            func pop() -> (Float, Int) {
                let top = heap[0]; let last = heap.removeLast()
                if !heap.isEmpty {
                    heap[0] = last; var i = 0
                    while true {
                        let l = 2 * i + 1, r = l + 1; var m = i
                        if l < heap.count && heap[l].0 < heap[m].0 { m = l }
                        if r < heap.count && heap[r].0 < heap[m].0 { m = r }
                        if m == i { break }; heap.swapAt(m, i); i = m
                    }
                }
                return top
            }
            while !heap.isEmpty {
                let (c, p) = pop()
                if final[p] || c > cost[p] { continue }
                final[p] = true
                let who = owner[p], x = p % mw, y = p / mw
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= mw || ny >= mhh { continue }
                    let j = ny * mw + nx
                    guard m2.m[j], !final[j] else { continue }
                    if who >= 0, let my = wingMaxY[who], Float(ny) > my { continue }
                    var step: Float = 1
                    if K > 0, let D = depthN {
                        let dd = D[j] - D[p]
                        step += who >= 0 ? K * max(dd, 0) : K * max(-dd, 0)
                    }
                    if c + step < cost[j] { cost[j] = c + step; owner[j] = who; push((c + step, j)) }
                }
            }
            // pieces cut off from every seed (a drawn arm across the wing splits it) go to the
            // nearest owner, straight-line, crossing the cut; below a wing's reach they are body
            do {
                var near = owner.map { $0 == -2 ? Int.min : $0 }
                var qn: [Int] = (0..<(mw * mhh)).filter { m2.m[$0] && owner[$0] != -2 }
                for i in 0..<(mw * mhh) where !m2.m[i] { near[i] = Int.min }
                var hd = 0, seen = [Bool](repeating: false, count: mw * mhh)
                for i in qn { seen[i] = true }
                while hd < qn.count {
                    let p = qn[hd]; hd += 1
                    let x = p % mw, y = p / mw
                    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let nx = x + dx, ny = y + dy
                        if nx < 0 || ny < 0 || nx >= mw || ny >= mhh { continue }
                        let j = ny * mw + nx
                        if seen[j] { continue }
                        seen[j] = true; near[j] = near[p]; qn.append(j)
                    }
                }
                for i in 0..<(mw * mhh) where m2.m[i] && owner[i] == -2 {
                    var o = near[i] == Int.min ? -1 : near[i]
                    if o >= 0, let my = wingMaxY[o], Float(i / mw) > my { o = -1 }
                    owner[i] = o
                }
            }
            if let D = depthN { debugPGM("depth_\(spec.name)", D, mw, mhh) }
            debugPGM("owner_\(spec.name)", owner.map { $0 == -1 ? 1 : $0 >= 0 ? 0.5 : 0 }, mw, mhh)
            for wi in wingIdx {
                var reg = Mask(w: mw, h: mhh, m: owner.map { $0 == wi })
                guard reg.count > 20 else { continue }
                reg = largestBlob(reg)
                for i in 0..<(mw * mhh) where reg.m[i] { m2.m[i] = false }
                let din = edt(reg.m, mw, mhh), dout = edt(reg.m.map { !$0 }, mw, mhh)
                plateRegions[wi] = (0..<(mw * mhh)).map { reg.m[$0] ? din[$0] - 0.5 : -(dout[$0] - 0.5) }
            }
            // nothing drawn: arms in front of the wings were hidden in the big silhouette. With the
            // wings taken out they stick out of the body: find them there and make them limbs
            if autoMarks && personArms == 0 && (P["limbs"] ?? 1) > 0.5 {
                let bodyView = PreparedView(img: front.img, mask: largestBlob(m2))
                let found = detectLimbs(bodyView, hints: RigHints(spec.imageHint ?? "")).limbs
                for l in found where l.kind == .arm && l.path.count >= 6 {
                    let pts = l.path
                    var len: Float = 0
                    for i in 1..<pts.count { len += simd_distance(pts[i], pts[i - 1]) }
                    let r: [Float] = pts.map { p in
                        let i = min(max(Int(p.y.rounded()), 0), mhh - 1) * mw + min(max(Int(p.x.rounded()), 0), mw - 1)
                        return min(max(bodyView.sdist[i], 1.5), max(2.5, 0.15 * len))
                    }
                    strokes.append(("arm", pts, r, 0, false))
                    for (i, p) in pts.enumerated() {
                        let rr = r[i] * 1.5 + 1
                        let ya = max(0, Int(p.y - rr)), yb = min(mhh - 1, Int(p.y + rr))
                        let xa = max(0, Int(p.x - rr)), xb = min(mw - 1, Int(p.x + rr))
                        guard ya <= yb, xa <= xb, i > pts.count / 5 else { continue }
                        for y in ya...yb { for x in xa...xb where simd_distance(SIMD2(Float(x), Float(y)), p) <= rr
                            && bodyView.sdist[y * mw + x] <= r[i] * 1.25 + 1 { m2.m[y * mw + x] = false } }
                    }
                }
                if ProcessInfo.processInfo.environment["MF_DEBUG"] != nil { print("  arms found after wings: \(found.filter { $0.kind == .arm }.count)") }
            }
        }
        // person: above the waist the body is built from parts; only the lower body stays outline
        if let pm = person {
            let cut = Int((pm.waistY - 0.05 * pm.shoulderW).rounded())
            for y in 0..<min(max(cut, 0), mhh) { for x in 0..<mw { m2.m[y * mw + x] = false } }
        }
        // what is left: the main body plus islands cut off by the tubes (claws, toes, fingers wider
        // than the tube). Islands stay in the model and move with the nearest drawn part.
        var comp = [Int32](repeating: -1, count: mw * mhh)
        var sizes: [Int] = []
        var cq = [Int]()
        for s0 in 0..<(mw * mhh) where m2.m[s0] && comp[s0] < 0 {
            let id = Int32(sizes.count)
            cq.removeAll(keepingCapacity: true); cq.append(s0); comp[s0] = id
            var head = 0
            while head < cq.count {
                let p = cq[head]; head += 1
                let x = p % mw, y = p / mw
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = x + dx, ny = y + dy
                    if nx < 0 || ny < 0 || nx >= mw || ny >= mhh { continue }
                    let n = ny * mw + nx
                    if m2.m[n] && comp[n] < 0 { comp[n] = id; cq.append(n) }
                }
            }
            sizes.append(cq.count)
        }
        let mainId = sizes.indices.max { sizes[$0] < sizes[$1] } ?? 0
        var islandOf = [Int: Int]()   // component -> stroke it belongs to
        var compPx = [Int: [Int]]()
        for i in 0..<(mw * mhh) where comp[i] >= 0 && Int(comp[i]) != mainId { compPx[Int(comp[i]), default: []].append(i) }
        for (ci, px) in compPx where px.count >= 25 {
            // nearest pixel/stroke point pair: the island is bridged to its part there
            var best = Float.infinity, who = -1, bi = 0, bp = 0
            for i in stride(from: 0, to: px.count, by: 2) {
                let q0 = SIMD2(Float(px[i] % mw), Float(px[i] / mw))
                for (si, st) in strokes.enumerated() {
                    for (k, p) in st.pts.enumerated() where k % 2 == 0 {
                        let d = simd_distance(p, q0)
                        if d < best { best = d; who = si; bi = k; bp = px[i] }
                    }
                }
            }
            if who >= 0 {
                islandOf[ci] = who
                bridges.append((who, bi, SIMD2(Float(bp % mw), Float(bp / mw)), max(front.sdist[bp], 1.5)))
            }
        }
        for i in 0..<(mw * mhh) where m2.m[i] {
            let c = Int(comp[i])
            if c != mainId && islandOf[c] == nil { m2.m[i] = false }   // specks
            if c != mainId, let si = islandOf[c] { islandOwner[i] = si }
        }
        // the body: open it (erode, then grow back) so slivers left beside the cut-out limbs do not
        // become fins
        do {
            let isMain = (0..<(mw * mhh)).map { m2.m[$0] && Int(comp[$0]) == mainId }
            let din = edt(isMain, mw, mhh)
            let kept = (0..<(mw * mhh)).map { din[$0] > 3 }
            let dk = edt(kept.map { !$0 }, mw, mhh)
            for i in 0..<(mw * mhh) where isMain[i] && dk[i] > 3.5 { m2.m[i] = false }
        }
        if m2.count > front.mask.count / 25 {  // the body can be small next to big wings and limbs
            inflV = PreparedView(img: front.img, mask: m2)
            groundBody = ground && Float(inflV.y1) >= Float(front.y1) - 0.04 * front.heightPx
        }
    }
    let dbgOn = ProcessInfo.processInfo.environment["MF_DEBUG"] != nil
    if dbgOn { print("  strokes \(strokes.count) layers \(strokes.map(\.layer)) body \(inflV.mask.count)/\(front.mask.count) groundBody \(groundBody)") }
    let tMap = inflationMap(inflV, roundness: round, ground: groundBody)
    if dbgOn { print("  tmap ok") }
    if let dir = ProcessInfo.processInfo.environment["MF_DEBUG_DIR"] {
        let d = tMap.withUnsafeBufferPointer { Data(buffer: $0) }
        try? d.write(to: URL(fileURLWithPath: dir).appendingPathComponent("tmap_\(spec.name)_\(front.mask.w)x\(front.mask.h).f32"))
    }
    let w = front.mask.w
    // per-row depth from the side view (scale + centre), else plain inflation
    var rowK = [Float](repeating: thick, count: front.mask.h)
    var rowZ = [Float](repeating: 0, count: front.mask.h)
    // side picture rows matched to front rows, the body's run in each side row (wings, a held
    // ball or an outstretched hand also show in the side view: they are not the body's depth),
    // and the furthest-back point of the row (wings sweep back there)
    var sideRow: (Int) -> Int = { _ in -1 }
    var sideBody: [(l: Int, r: Int)?] = []
    var sideBack: [Int] = []
    var sideScale: Float = 1, sideCX: Float = 0
    if let sv = side {
        let ss = H / sv.heightPx
        sideScale = ss
        let sw = sv.mask.w, sh = sv.mask.h
        sideRow = { y in
            let wy = Float(front.y1 - y) * s
            let sy = Int((Float(sv.y1) - wy / ss).rounded())
            return sy >= 0 && sy < sh ? sy : -1
        }
        func runs(_ sy: Int) -> [(Int, Int)] {
            var out: [(Int, Int)] = [], st = -1
            for x in 0...sw {
                let on = x < sw && sv.mask.m[sy * sw + x]
                if on && st < 0 { st = x } else if !on && st >= 0 { if x - st >= 2 { out.append((st, x - 1)) }; st = -1 }
            }
            return out
        }
        sideBody = [(l: Int, r: Int)?](repeating: nil, count: sh)
        sideBack = [Int](repeating: -1, count: sh)
        // from the bottom (body only, usually) upwards: keep the run that overlaps the one below
        var prev: (Int, Int)? = nil
        for sy in stride(from: sh - 1, through: 0, by: -1) {
            let rs = runs(sy)
            guard !rs.isEmpty else { continue }
            sideBack[sy] = rs.map { $0.0 }.min()!
            var pick = rs.max { ($0.1 - $0.0) < ($1.1 - $1.0) }!
            if let p = prev {
                var bestO = -1
                for r in rs {
                    let o = min(r.1, p.1) - max(r.0, p.0)
                    if o > bestO { bestO = o; pick = r }
                }
                if bestO < 0 {
                    let pc = (p.0 + p.1) / 2
                    pick = rs.min { abs(($0.0 + $0.1) / 2 - pc) < abs(($1.0 + $1.1) / 2 - pc) }!
                }
            }
            sideBody[sy] = (pick.0, pick.1); prev = pick
        }
        // depth reference: the body's middle (median over the rows), not the whole picture's
        let cs = sideBody.compactMap { $0 }.map { Float($0.l + $0.r) / 2 }.sorted()
        sideCX = cs.isEmpty ? sv.centerX : cs[cs.count / 2]
        for y in 0..<front.mask.h {
            var tmax: Float = 0, l = w, r = -1
            for x in 0..<w where tMap[y * w + x] > 0 { tmax = max(tmax, tMap[y * w + x]); l = min(l, x); r = max(r, x) }
            let sy = sideRow(y)
            guard tmax > 0, sy >= 0, let run = sideBody[sy] else { continue }
            // the front edge is the body's front; the body is never much deeper than it is wide
            // (an arm or wing merged into the run behind it is cut off)
            let halfW = Float(r - l + 1) / 2 * s
            let zmax = (Float(run.r) + 0.5 - sideCX) * ss
            var zmin = (Float(run.l) - 0.5 - sideCX) * ss
            zmin = max(zmin, zmax - 2 * 1.3 * halfW)
            if zmax > zmin {
                rowK[y] = min(max((zmax - zmin) / 2 / (tmax * s), 0.15), 6) * thick
                rowZ[y] = (zmax + zmin) / 2
            }
        }
        // smooth along height
        for _ in 0..<3 {
            var k2 = rowK, z2 = rowZ
            for y in 1..<(rowK.count - 1) {
                k2[y] = (rowK[y - 1] + 2 * rowK[y] + rowK[y + 1]) / 4
                z2[y] = (rowZ[y - 1] + 2 * rowZ[y] + rowZ[y + 1]) / 4
            }
            rowK = k2; rowZ = z2
        }
    }
    // ---- shape of the unseen side (no side/back picture) ----
    // posture: rows the depth model sees nearer than the rest (a head pushed forward, a hunched
    // back) move the whole cross-section forward, so the profile bends like the creature
    // rows without body (only legs, tail…) take the nearest body row's shift, so limbs that
    // leave the body do not kink where the body ends
    func extendRows(_ a: inout [Float], _ valid: [Bool]) {
        guard let first = valid.firstIndex(of: true), let last = valid.lastIndex(of: true) else { a = a.map { _ in 0 }; return }
        var lastV = a[first]
        for y in 0..<a.count {
            if y < first { a[y] = a[first] } else if y > last { a[y] = a[last] }
            else if valid[y] { lastV = a[y] } else { a[y] = lastV }
        }
        let r = max(2, a.count / 40)
        for _ in 0..<2 {
            var b = a
            for y in 0..<a.count {
                var sum: Float = 0, c: Float = 0
                for yy in max(0, y - r)...min(a.count - 1, y + r) { sum += a[yy]; c += 1 }
                b[y] = sum / c
            }
            a = b
        }
    }
    var postureNote = ""
    // TripoSR (when installed): a learned guess of the whole 3D shape. Only its thickness behind each
    // pixel and the lean of each row are used; the outline, colours and rig stay ours.
    var prior: ShapePrior? = nil
    var priorWeight: Float = 0
    if side == nil && back == nil && (P["shapeAI"] ?? 1) > 0.5, let sp = estimateShape(front.img, mask: front.mask) {
        // a flat card (TripoSR sometimes gives up on flat cartoon pictures) is no use
        var ratios: [Float] = []
        for y in 0..<front.mask.h { for x in 0..<w {
            let i = y * w + x, t = tMap[i]
            guard t > 0, !sp.front[i].isNaN else { continue }
            ratios.append((sp.front[i] - sp.back[i]) / max(2 * t * rowK[y], 1e-3))
        } }
        ratios.sort()
        let med = ratios.isEmpty ? 0 : ratios[ratios.count / 2]
        priorWeight = min(max((med - 0.45) / 0.25, 0), 1)
        if priorWeight > 0 { prior = sp }
        postureNote = String(format: "shapeAI %.1fs thick-ratio %.2f weight %.2f ", sp.seconds, med, priorWeight)
    }
    if side == nil, let sp = prior {
        // lean from TripoSR: rows whose front surface comes forward
        let hh = front.mask.h
        var off = [Float](repeating: 0, count: hh), wsum = [Float](repeating: 0, count: hh)
        var gD: Float = 0, gW: Float = 0
        for y in 0..<hh {
            var tmax: Float = 0
            for x in 0..<w { tmax = max(tmax, tMap[y * w + x]) }
            guard tmax > 0 else { continue }
            for x in 0..<w where tMap[y * w + x] > 0.5 * tmax && !sp.front[y * w + x].isNaN {
                let c = (sp.front[y * w + x] + sp.back[y * w + x]) / 2
                off[y] += c; wsum[y] += 1
            }
            gD += off[y]; gW += wsum[y]
        }
        if gW > 0 {
            let gm = gD / gW
            var o = (0..<hh).map { wsum[$0] > 0 ? off[$0] / wsum[$0] - gm : 0 }
            // TripoSR's camera looks slightly down, so every shape comes out tilted top-forward:
            // the straight-line trend over the height is removed, only the bends are kept
            do {
                var sw: Float = 0, sy: Float = 0, so: Float = 0, syy: Float = 0, syo: Float = 0
                for y in 0..<hh where wsum[y] > 0 {
                    let fy = Float(y); sw += 1; sy += fy; so += o[y]; syy += fy * fy; syo += fy * o[y]
                }
                let den = sw * syy - sy * sy
                if sw > 2, abs(den) > 1e-6 {
                    let b = (sw * syo - sy * so) / den, a = (so - b * sy) / sw
                    for y in 0..<hh where wsum[y] > 0 { o[y] -= a + b * Float(y) }
                }
            }
            let rad = max(2, hh / 25)
            for _ in 0..<2 {
                var o2 = o
                for y in 0..<hh where wsum[y] > 0 {
                    var a: Float = 0, c: Float = 0
                    for yy in max(0, y - rad)...min(hh - 1, y + rad) where wsum[yy] > 0 { a += o[yy]; c += 1 }
                    o2[y] = a / max(c, 1)
                }
                o = o2
            }
            var dzs = (0..<hh).map { min(max(0.7 * o[$0] * s * priorWeight, -0.06 * H), 0.06 * H) }
            extendRows(&dzs, (0..<hh).map { wsum[$0] > 0 })
            var mx: Float = 0
            for y in 0..<hh { rowZ[y] += dzs[y]; mx = max(mx, abs(dzs[y])) }
            postureNote += String(format: "lean ±%.3fH", mx / H)
        }
    } else if side == nil, let D = depthN {
        let hh = front.mask.h
        var rowD = [Float](repeating: 0, count: hh), rowW = [Float](repeating: 0, count: hh)
        var gD: Float = 0, gW: Float = 0
        for y in 0..<hh {
            var tmax: Float = 0
            for x in 0..<w { tmax = max(tmax, tMap[y * w + x]) }
            guard tmax > 0 else { continue }
            for x in 0..<w where tMap[y * w + x] > 0.5 * tmax {
                let wt = tMap[y * w + x]
                rowD[y] += D[y * w + x] * wt; rowW[y] += wt
            }
            gD += rowD[y]; gW += rowW[y]
        }
        if gW > 0 {
            let g = gD / gW
            var off = (0..<hh).map { rowW[$0] > 0 ? rowD[$0] / rowW[$0] - g : 0 }
            let rad = max(2, hh / 25)
            for _ in 0..<2 {  // smooth along height (only over rows that have a body)
                var o2 = off
                for y in 0..<hh where rowW[y] > 0 {
                    var a: Float = 0, c: Float = 0
                    for yy in max(0, y - rad)...min(hh - 1, y + rad) where rowW[yy] > 0 { a += off[yy]; c += 1 }
                    o2[y] = a / max(c, 1)
                }
                off = o2
            }
            do {  // a straight top-to-bottom gradient is the depth model's habit, not a pose
                var sw: Float = 0, sy: Float = 0, so: Float = 0, syy: Float = 0, syo: Float = 0
                for y in 0..<hh where rowW[y] > 0 {
                    let fy = Float(y); sw += 1; sy += fy; so += off[y]; syy += fy * fy; syo += fy * off[y]
                }
                let den = sw * syy - sy * sy
                if sw > 2, abs(den) > 1e-6 {
                    let b = (sw * syo - sy * so) / den, a = (so - b * sy) / sw
                    for y in 0..<hh where rowW[y] > 0 { off[y] -= a + b * Float(y) }
                }
            }
            var dzs = (0..<hh).map { min(max(0.35 * H * off[$0], -0.06 * H), 0.06 * H) }
            extendRows(&dzs, (0..<hh).map { rowW[$0] > 0 })
            var mx: Float = 0
            for y in 0..<hh { rowZ[y] += dzs[y]; mx = max(mx, abs(dzs[y])) }
            postureNote = String(format: "posture ±%.3fH", mx / H)
        }
    }
    // the back is rounder and fuller than the inflated front (a dome, not a lens), and creatures
    // with limbs get a low ridge along the spine
    var backT: [Float]? = nil
    var spine: [Float]? = nil
    if back == nil && side == nil {
        let hh = front.mask.h
        var lmT = tMap
        let rr = max(3, hh / 30)
        for pass in 0..<2 {
            var o = lmT
            for y in 0..<hh {
                for x in 0..<w where tMap[y * w + x] > 0 {
                    var m: Float = 0
                    for d in -rr...rr {
                        let xx = pass == 0 ? min(max(x + d, 0), w - 1) : x, yy = pass == 1 ? min(max(y + d, 0), hh - 1) : y
                        m = max(m, lmT[yy * w + xx])
                    }
                    o[y * w + x] = m
                }
            }
            lmT = o
        }
        var bt: [Float] = (0..<tMap.count).map { i in
            let t = tMap[i]
            guard t > 0, lmT[i] > 0 else { return t }
            return min(lmT[i] * powf(t / lmT[i], 0.75), lmT[i])
        }
        if let sp = prior {
            // TripoSR's thickness behind the pixel minus our front half = how far the back goes
            // only on the thick parts: TripoSR's 64³ grid cannot resolve thin legs and tails
            let tg = tMap.max() ?? 1
            for y in 0..<hh { for x in 0..<w {
                let i = y * w + x, t = tMap[i]
                guard t > 0, !sp.front[i].isNaN else { continue }
                let tb = min(max((sp.front[i] - sp.back[i]) / max(rowK[y], 1e-3) - t, 0.5 * t), 1.6 * t)
                let a = min(max((t / tg - 0.25) / 0.25, 0), 1)
                let wgt = 0.75 * priorWeight * a * a * (3 - 2 * a)
                bt[i] = bt[i] * (1 - wgt) + tb * wgt
            } }
            // TripoSR is coarse (64³ triplanes): smooth inside the body only
            let m: [Float] = tMap.map { $0 > 0 ? 1 : 0 }
            let wb = boxBlur(m, w, hh, radius: 3)
            let vb = boxBlur((0..<bt.count).map { m[$0] * bt[$0] }, w, hh, radius: 3)
            for i in 0..<bt.count where tMap[i] > 0 && wb[i] > 0 { bt[i] = vb[i] / wb[i] }
        }
        backT = bt
        let creature = strokes.contains { ["leg", "arm", "wing", "tail"].contains($0.kind) }
        if creature {
            let tg = tMap.max() ?? 0
            var sp = [Float](repeating: 0, count: tMap.count)
            for y in 0..<hh {
                var a: Float = 0, c: Float = 0, l = w, r = 0
                for x in 0..<w where tMap[y * w + x] > 0.55 * tg {
                    let wt = tMap[y * w + x] * tMap[y * w + x]
                    a += Float(x) * wt; c += wt; l = min(l, x); r = max(r, x)
                }
                guard c > 0, r > l else { continue }
                let mid = a / c, sig = max(2, 0.12 * Float(r - l))
                for x in l...r {
                    let t = tMap[y * w + x]
                    guard t > 0.4 * tg else { continue }
                    let d = (Float(x) - mid) / sig
                    sp[y * w + x] = 0.022 * H * expf(-d * d) * min(1, (t - 0.4 * tg) / (0.3 * tg))
                }
            }
            spine = boxBlur(sp, w, hh, radius: 2)
        }
    }
    let cx = front.centerX, by1 = Float(front.y1)
    func toPix(_ p: V3) -> (Float, Float) { (p.x / s + cx, by1 - p.y / s) }
    // with ground contact everything below baseH is an extrusion of the cross-section at baseH:
    // the lowest image rows (ragged cut-out edge, contact shadow) never make the base bumpy
    let baseH = groundBody ? 0.05 * H : -Float.greatestFiniteMagnitude
    // per-row silhouette extents (smoothed), used to keep the extruded base inside the real outline
    let mh = front.mask.h
    var rowL = [Float](repeating: .nan, count: mh), rowR = [Float](repeating: .nan, count: mh)
    for y in 0..<mh {
        var l = -1, r = -1
        for x in 0..<w where inflV.mask.m[y * w + x] { if l < 0 { l = x }; r = x }
        if l >= 0 { rowL[y] = Float(l); rowR[y] = Float(r) }
    }
    let rowsWith = (0..<mh).filter { !rowL[$0].isNaN }
    let firstRow = rowsWith.first ?? 0, lastRow = rowsWith.last ?? (mh - 1)
    for y in 0..<mh where rowL[y].isNaN {  // gaps (should not happen after hole fill): nearest row
        let n = y < firstRow ? firstRow : lastRow
        rowL[y] = rowL[n]; rowR[y] = rowR[n]
    }
    for _ in 0..<3 {  // smooth the per-row extents: pixel steps would make ridges on the base
        var l2 = rowL, r2 = rowR
        for y in (firstRow + 1)..<max(firstRow + 1, lastRow) {
            l2[y] = (rowL[y - 1] + 2 * rowL[y] + rowL[y + 1]) / 4
            r2[y] = (rowR[y - 1] + 2 * rowR[y] + rowR[y + 1]) / 4
        }
        rowL = l2; rowR = r2
    }
    func extent(_ py: Float) -> (Float, Float) {
        let yc = min(max(py, Float(firstRow)), Float(lastRow))
        let i = min(Int(yc), lastRow), j = min(i + 1, lastRow), f = yc - Float(i)
        return (rowL[i] * (1 - f) + rowL[j] * f, rowR[i] * (1 - f) + rowR[j] * f)
    }
    // tubes in world space (depth layer -> z offset)
    let allR = strokes.flatMap { $0.r }.sorted()
    let medR = allR.isEmpty ? 1 : allR[allR.count / 2]
    let zStep = medR * 2.2 * s
    func zRowAt(_ py: Float) -> Float { rowZ[min(max(Int(py.rounded()), 0), rowZ.count - 1)] }
    // tentacles hang around the body, not in one plane: alternately in front of and behind the
    // middle, further out the nearer they start to the centre line
    var ringZ = [Float](repeating: 0, count: strokes.count)
    var bodyD: Float = 0.5
    if let D = depthN {
        var acc: Float = 0, n: Float = 0
        for i in 0..<D.count where inflV.mask.m[i] { acc += D[i]; n += 1 }
        bodyD = n > 0 ? acc / n : 0.5
        func meanD(_ pts: ArraySlice<SIMD2<Float>>) -> Float {
            var a: Float = 0
            for p in pts { a += D[min(max(Int(p.y.rounded()), 0), front.mask.h - 1) * w + min(max(Int(p.x.rounded()), 0), w - 1)] }
            return pts.isEmpty ? bodyD : a / Float(pts.count)
        }
        // thin parts always read a little "farther" than the bulging torso, so each part is measured
        // against the depth where it joins the body, and tentacles against each other
        var rel = [Float](repeating: 0, count: strokes.count)
        for (si, st) in strokes.enumerated() {
            let c = st.pts.count
            let outer = meanD(st.pts[(c / 5)...])
            let root = meanD(st.pts[0..<max(1, c / 8)])
            rel[si] = st.kind == "wing" ? outer - bodyD : outer - root
        }
        let tIdx = strokes.indices.filter { strokes[$0].kind == "tentacle" }
        let tMean = tIdx.isEmpty ? 0 : tIdx.map { rel[$0] }.reduce(0, +) / Float(tIdx.count)
        for (si, st) in strokes.enumerated() {
            let v = 0.6 * H * rel[si]
            switch st.kind {
            case "tentacle": ringZ[si] = min(max(0.6 * H * (rel[si] - tMean) * 1.5, -0.3 * H), 0.3 * H)
            case "wing": ringZ[si] = min(max(v, -0.35 * H), 0.35 * H)
            case "tail": ringZ[si] = min(max(v, -0.3 * H), 0)
            case "top": ringZ[si] = 0
            default:
                // legs/arms: only the difference between the left and right one (which is in front)
                let same = strokes.indices.filter { strokes[$0].kind == st.kind }
                let m = same.map { rel[$0] }.reduce(0, +) / Float(max(same.count, 1))
                ringZ[si] = min(max(0.6 * H * (rel[si] - m), -0.06 * H), 0.06 * H)
            }
        }
        if ProcessInfo.processInfo.environment["MF_DEBUG"] != nil {
            print("  depth body \(bodyD) parts \(strokes.indices.map { "\(strokes[$0].kind):\(ringZ[$0] / H)" })")
        }
    } else {
        let tent = strokes.indices.filter { strokes[$0].kind == "tentacle" }.sorted { strokes[$0].pts[0].x < strokes[$1].pts[0].x }
        if tent.count >= 3 {
            for (n, si) in tent.enumerated() {
                let root = strokes[si].pts[0]
                let ry = min(max(Int(root.y.rounded()), 0), front.mask.h - 1)
                var l = -1, r = -1
                for x in 0..<w where inflV.mask.m[ry * w + x] { if l < 0 { l = x }; r = x }
                let half = l >= 0 ? max(Float(r - l) / 2, 1) : 1
                let mid = l >= 0 ? Float(l + r) / 2 : cx
                let u = min(abs(root.x - mid) / half, 1)
                var depth: Float = 0   // the body's greatest depth: tentacles spread around all of it
                for y in 0..<front.mask.h { for x in 0..<w { depth = max(depth, tMap[y * w + x] * rowK[y] * s) } }
                ringZ[si] = (n % 2 == 0 ? 1 : -1) * 0.6 * depth * (1 - u * u).squareRoot()
            }
        }
    }
    // relief from the depth map: fine detail (snout, brow, eye sockets) on the front surface
    let relief: [Float]? = depthN.map { D in
        let r1 = boxBlur(D, w, front.mask.h, radius: 1)
        let big = max(3, Int(inflV.heightPx / 12))
        let r2 = boxBlur(boxBlur(D, w, front.mask.h, radius: big), w, front.mask.h, radius: big)
        return (0..<D.count).map { i in
            guard inflV.mask.m[i] else { return 0 }
            let fade = min(1, max(inflV.sdist[i], 0) / 5)
            return min(max((r1[i] - r2[i]) * 0.5 * H, -0.06 * H), 0.06 * H) * fade
        }
    }
    // a part's front/back offset grows from its joint outwards, so the root stays in the body
    func ramp(_ u: Float) -> Float { let x = min(max(u / 0.45, 0), 1); return x * x * (3 - 2 * x) }
    // cut-off islands (claws, tail tips) move with the part they belong to
    var islandShift: [Float]? = nil
    if false, ringZ.contains(where: { $0 != 0 }) {  // a z jump at island edges split the surface; bridges join instead
        var sh = [Float](repeating: 0, count: islandOwner.count)
        for i in 0..<sh.count where islandOwner[i] >= 0 && !strokes[islandOwner[i]].plate { sh[i] = ringZ[islandOwner[i]] }
        islandShift = sh
    }
    let tubeIdx0 = strokes.indices.filter { !strokes[$0].plate }
    var tubes: [Tube] = tubeIdx0.map { si in
        let st = strokes[si], zr = ringZ[si], nP = Float(max(st.pts.count - 1, 1))
        return Tube(pts: st.pts.enumerated().filter { $0.offset % 2 == 0 || $0.offset == st.pts.count - 1 }.map { k, p in
                 V3((p.x - cx) * s, (by1 - p.y) * s, zRowAt(p.y) + Float(st.layer) * zStep + zr * ramp(Float(k) / nP)) },
             r: st.r.enumerated().filter { $0.offset % 2 == 0 || $0.offset == st.r.count - 1 }.map { $0.element * s })
    }
    var tubeIdx = tubeIdx0
    var bridgeU: [Float] = []
    // short bridges from each cut-off island (claw, toe) to the part it belongs to
    for b in bridges where !strokes[b.si].plate {
        let st = strokes[b.si], a = st.pts[b.k]
        let za = zRowAt(a.y) + Float(st.layer) * zStep + ringZ[b.si] * ramp(Float(b.k) / Float(max(st.pts.count - 1, 1)))
        let pa = V3((a.x - cx) * s, (by1 - a.y) * s, za)
        let pb = V3((b.p.x - cx) * s, (by1 - b.p.y) * s, zRowAt(b.p.y))
        let ra = min(st.r[b.k], b.r) * s
        tubes.append(Tube(pts: [pa, pb], r: [ra, b.r * s]))
        tubeIdx.append(b.si)
        bridgeU.append(Float(b.k) / Float(max(st.pts.count - 1, 1)))
    }
    let tubeBlend = medR * 0.8 * s
    // wings: thin plates over their regions, set back behind the body where they attach
    struct Plate { let si: Int; let sd: [Float]; let z: Float; let th: Float; let lo: SIMD2<Float>; let hi: SIMD2<Float>
                   let zmap: [Float] }
    let cellEst = max(H / Float(quality.res + 40), s * 0.6)
    let plateTh = max(0.016 * H, 1.3 * cellEst)
    let plates: [Plate] = strokes.indices.compactMap { si in
        guard let sd = plateRegions[si] else { return nil }
        let root = strokes[si].pts[0]
        let rx = min(max(Int(root.x.rounded()), 0), w - 1), ry = min(max(Int(root.y.rounded()), 0), front.mask.h - 1)
        let bodyHalf = max(tMap[ry * w + rx], 0) * rowK[ry] * s
        var lo = SIMD2<Float>(.infinity, .infinity), hi = SIMD2<Float>(-.infinity, -.infinity)
        for i in 0..<sd.count where sd[i] > 0 {
            let q = SIMD2(Float(i % w), Float(i / w)); lo = simd_min(lo, q); hi = simd_max(hi, q)
        }
        // with AI depth: where the picture puts the wing (never in front of the body's middle)
        let z = depthN != nil ? rowZ[ry] + min(max(ringZ[si], -1.2 * bodyHalf), -0.15 * bodyHalf) : rowZ[ry] - 0.45 * bodyHalf
        // wings sweep back as they spread out: from the side picture (how far behind the body
        // the side view reaches at that height), else a gentle ~22° sweep
        var maxLat: Float = 1
        for i in 0..<sd.count where sd[i] > -3 { maxLat = max(maxLat, abs(Float(i % w) - root.x)) }
        var zm = [Float](repeating: z, count: sd.count)
        for i in 0..<sd.count where sd[i] > -3 {
            let px = Float(i % w), py = i / w
            let u = min(abs(px - root.x) / maxLat, 1)
            var tipZ = z - 0.15 * maxLat * s
            let sy = sideRow(py)
            if sy >= 0, sideBack[sy] >= 0, let run = sideBody[sy] {
                let back = (Float(sideBack[sy]) - sideCX) * sideScale
                let bodyBack = (Float(run.l) - sideCX) * sideScale
                if back < bodyBack - 2 * s { tipZ = min(back + plateTh, z) }
            }
            zm[i] = z + (tipZ - z) * u
        }
        let zs = boxBlur(zm, w, front.mask.h, radius: 3)
        return Plate(si: si, sd: sd, z: z, th: plateTh, lo: lo, hi: hi, zmap: zs)
    }
    // balls (an orb held in a hand, a gem): spheres across the drawn diameter, in front of the body
    let balls: [(c: V3, r: Float)] = markPx.filter { $0.kind == "ball" && $0.pts.count >= 2 }.map { mk in
        let a = mk.pts.first!, b = mk.pts.last!
        let m = (a + b) / 2, rp = max(simd_distance(a, b) / 2, 2)
        let ry = min(max(Int(m.y.rounded()), 0), front.mask.h - 1)
        var half: Float = 0
        for x in 0..<w { half = max(half, tMap[ry * w + x] * rowK[ry] * s) }
        var zc = rowZ[ry] + 0.7 * half + 0.3 * rp * s
        let sy = sideRow(ry)
        if sy >= 0, let run = sideBody[sy], let sv = side {
            // the side picture shows it: the run in front of the body at that height
            var x = sv.mask.w - 1
            while x > run.r && !sv.mask.m[sy * sv.mask.w + x] { x -= 1 }
            if x > run.r + 2 { zc = (Float(x) + 0.5 - sideCX) * sideScale - rp * s }
            else { zc = (Float(run.r) - sideCX) * sideScale + 0.3 * rp * s }
        }
        return (V3((m.x - cx) * s, (by1 - m.y) * s, zc), rp * s)
    }
    // person: a head shape (the inflated outline of hair and face is flat from the side) and a nose
    var headE: (c: V3, r: V3)? = nil
    var noseE: (c: V3, r: V3)? = nil
    if isPerson, person == nil, let hj = pj("head_joint", 0.4) {
        let eL = pj("left_eye_joint", 0.3), eR = pj("right_eye_joint", 0.3)
        let earL = pj("left_ear_joint", 0.2), earR = pj("right_ear_joint", 0.2)
        let eyeMid = (eL != nil && eR != nil) ? (eL! + eR!) / 2 : hj
        let eyeD = (eL != nil && eR != nil) ? simd_distance(eL!, eR!) : 0.35 * shoulderW
        let headW = (earL != nil && earR != nil) ? max(simd_distance(earL!, earR!) * 1.15, 2.6 * eyeD) : 3.2 * eyeD
        let rx = headW / 2, ry = rx * 1.12, rz = rx * 1.05
        let c2 = SIMD2(eyeMid.x, eyeMid.y - 0.15 * ry)
        let ry0 = min(max(Int(c2.y.rounded()), 0), front.mask.h - 1), cx0 = min(max(Int(c2.x.rounded()), 0), w - 1)
        let frontZ = rowZ[ry0] + max(tMap[ry0 * w + cx0], 0) * rowK[ry0] * s
        let cz = max(frontZ - rz * s, rowZ[ry0] - 0.3 * rz * s)
        headE = (V3((c2.x - cx) * s, (by1 - c2.y) * s, cz), V3(rx, ry, rz) * s)
        // nose: just below the eyes, on the front of the head
        let np = SIMD2(eyeMid.x, eyeMid.y + 0.55 * eyeD)
        let nr = 0.16 * eyeD * s
        let headFrontZ = cz + rz * s * sqrt(max(0, 1 - pow((np.y - c2.y) / ry, 2)))
        noseE = (V3((np.x - cx) * s, (by1 - np.y) * s, headFrontZ - 0.2 * nr), V3(nr, 1.6 * nr, 1.3 * nr))
    }
    func ellipsoid(_ p: V3, _ c: V3, _ r: V3) -> Float {
        let q = (p - c) / r
        return (simd_length(q) - 1) * min(r.x, min(r.y, r.z))
    }
    func plateDist(_ pl: Plate, _ p: V3) -> Float {
        let (px, py) = toPix(p)
        let o = simd_max(simd_max(pl.lo - SIMD2(px, py), SIMD2(px, py) - pl.hi), SIMD2(0, 0))
        if simd_length(o) > 4 { return simd_length(o) * s }
        let sdv = front.bspline(pl.sd, px, py, outside: -1e3)
        let zc = front.bspline(pl.zmap, px, py, outside: pl.z)
        return smax(abs(p.z - zc) - pl.th, -sdv * s, pl.th * 0.8)
    }
    func bodyField(_ p: V3) -> Float {
        let dy = p.y - baseH, kk = 0.05 * H  // smooth clamp: no crease where the extrusion meets the body
        let yS = groundBody ? baseH + 0.5 * (dy + (dy * dy + kk * kk).squareRoot()) : p.y
        var (px, py) = toPix(V3(p.x, yS, p.z))
        if groundBody && yS != p.y {
            // below baseH the cross-section shape comes from baseH (flat, clean base) but its width
            // follows the real outline at this height, so the base never flares out past the drawing
            let (_, pyReal) = toPix(p)
            let (l0, r0) = extent(pyReal), (l1, r1) = extent(py)
            let u = (px - l0) / max(r0 - l0, 1)
            px = l1 + u * (r1 - l1)
        }
        let t = front.bspline(tMap, px, py, outside: -1e3)
        // per-row depth scale/centre, interpolated between rows (nearest-row lookup made ridges)
        let yc = min(max(py, 0), Float(front.mask.h - 1))
        let r0 = min(Int(yc), front.mask.h - 1), r1 = min(r0 + 1, front.mask.h - 1), fr = yc - Float(r0)
        var zRow = rowZ[r0] * (1 - fr) + rowZ[r1] * fr
        let kRow = rowK[r0] * (1 - fr) + rowK[r1] * fr
        if let sh = islandShift {
            zRow += sh[min(max(Int(py.rounded()), 0), front.mask.h - 1) * w + min(max(Int(px.rounded()), 0), w - 1)]
        }
        let k = t > 0 ? kRow : 1
        if p.z > zRow {
            if let rl = relief, t > 0 {
                // relief never more than a fraction of the local thickness: a thin tip or horn
                // must not grow a front bulge as big as itself (and with a side picture the
                // profile is known, so the relief only adds surface detail)
                let half = t * k * s
                let lim = (side != nil ? 0.12 : 0.25) * half
                let bump = min(max(front.bspline(rl, px, py, outside: 0), -lim), lim)
                return (p.z - zRow - (t * k * s + bump)) / max(k, 1)
            }
            return (p.z - zRow - t * k * s) / max(k, 1)
        }
        if let bt = backT, t > 0 {
            var tb = front.bspline(bt, px, py, outside: -1e3)
            if let sp = spine { tb += front.bspline(sp, px, py, outside: 0) / max(k * s, 1e-6) }
            return (zRow - p.z - tb * k * s) / max(k, 1)
        }
        return (zRow - p.z - t * k * s) / max(k, 1)
    }
    if let pm = person {
        if let bv = back {   // the back picture's colours in front-picture pixels (for the long hair)
            let bs = H / bv.heightPx
            var c = [V3](repeating: .zero, count: w * front.mask.h)
            for y in 0..<front.mask.h { for x in 0..<w {
                let X = (Float(x) - cx) * s, Y = (by1 - Float(y)) * s
                let bx = min(max(Int((X / bs + bv.centerX).rounded()), 0), bv.mask.w - 1)
                let byy = min(max(Int((Float(bv.y1) - Y / bs).rounded()), 0), bv.mask.h - 1)
                c[y * w + x] = bv.mask.m[byy * bv.mask.w + bx] ? bv.img.rgb(bx, byy) : V3(-9, -9, -9)
            } }
            pm.setBackHair(c, front.mask)
        }
        let torsoHalf = 0.4 * pm.shoulderW * s
        pm.place(s: s, H: H, toW: { q in SIMD2((q.x - cx) * s, (by1 - q.y) * s) },
                 zRow: { py in rowZ[min(max(Int(py.rounded()), 0), rowZ.count - 1)] },
                 half: { py in
                     let y = min(max(Int(py.rounded()), 0), front.mask.h - 1)
                     var tmax: Float = 0
                     for x in 0..<w { tmax = max(tmax, tMap[y * w + x]) }
                     return max(tmax * rowK[y] * s, py < pm.waistY ? torsoHalf : 0)
                 },
                 sample: { m, px, py in front.bspline(m, px, py, outside: -1e3) },
                 toPix: toPix)
    }
    let personK = (person?.eyeD ?? 1) * s * 0.25
    func fieldRest(_ p: V3) -> Float {
        var f = bodyField(p)
        if !tubes.isEmpty {
            var d = Float.infinity
            for tb in tubes { d = min(d, tb.dist(p)) }
            f = smin(f, d, tubeBlend)
        }
        for pl in plates { f = smin(f, plateDist(pl, p), pl.th) }
        for b in balls { f = min(f, simd_length(p - b.c) - b.r) }
        if let he = headE { f = smin(f, ellipsoid(p, he.c, he.r), 0.25 * he.r.x) }
        if let ne = noseE { f = smin(f, ellipsoid(p, ne.c, ne.r), 0.6 * ne.r.x) }
        return f
    }
    func field(_ p: V3) -> Float {
        var f = fieldRest(p)
        if let pm = person { f = smin(f, pm.field(p, personK), 0.015 * H) }
        return ground ? smax(f, -p.y, 0.05 * H) : f  // flat base with a rounded edge
    }
    /// which part a surface point belongs to: -1 body, else stroke index; and where along it (0...1)
    let tubeArc: [[Float]] = tubes.map { tb in
        var acc: [Float] = [0]
        for i in 1..<tb.pts.count { acc.append(acc[i - 1] + simd_distance(tb.pts[i], tb.pts[i - 1])) }
        return acc.map { $0 / max(acc.last!, 1e-6) }
    }
    func partAt(_ p: V3) -> (si: Int, u: Float) {
        var best = bodyField(p), who = -1, u: Float = 0
        do {  // body islands (claws, toes) belong to the part they were cut from
            let (px, py) = toPix(p)
            let ix = min(max(Int(px.rounded()), 0), w - 1), iy = min(max(Int(py.rounded()), 0), front.mask.h - 1)
            let si = islandOwner[iy * w + ix]
            if si >= 0 {
                who = si
                let pts = strokes[si].pts, q = SIMD2(px, py)
                var bd = Float.infinity
                for i in 0..<(pts.count - 1) {
                    let a = pts[i], b = pts[i + 1], ab = b - a
                    let t = min(max(simd_dot(q - a, ab) / max(simd_dot(ab, ab), 1e-6), 0), 1)
                    let dd = simd_distance(q, a + ab * t)
                    if dd < bd { bd = dd; u = (Float(i) + t) / Float(pts.count - 1) }
                }
            }
        }
        for (ti, tb) in tubes.enumerated() {
            let d = tb.dist(p)
            if d < best - 1e-5 {
                best = d; who = tubeIdx[ti]
                var bd = Float.infinity
                for i in 0..<(tb.pts.count - 1) {
                    let a = tb.pts[i], b = tb.pts[i + 1], ab = b - a
                    let t = min(max(simd_dot(p - a, ab) / max(simd_dot(ab, ab), 1e-12), 0), 1)
                    let dd = simd_distance(p, a + ab * t)
                    if dd < bd { bd = dd; u = tubeArc[ti][i] + (tubeArc[ti][i + 1] - tubeArc[ti][i]) * t }
                }
                if ti >= tubeIdx0.count { u = bridgeU[ti - tubeIdx0.count] }
            }
        }
        for pl in plates {
            let d = plateDist(pl, p)
            if d < best - 1e-5 {
                best = d; who = pl.si
                let (px, py) = toPix(p)
                let q = SIMD2(px, py), pts = strokes[pl.si].pts
                var bd = Float.infinity
                for i in 0..<(pts.count - 1) {
                    let a = pts[i], b = pts[i + 1], ab = b - a
                    let t = min(max(simd_dot(q - a, ab) / max(simd_dot(ab, ab), 1e-6), 0), 1)
                    let dd = simd_distance(q, a + ab * t)
                    if dd < bd { bd = dd; u = (Float(i) + t) / Float(pts.count - 1) }
                }
            }
        }
        return (who, u)
    }
    var maxDepth: Float = 0
    for y in 0..<front.mask.h { for x in 0..<w { maxDepth = max(maxDepth, tMap[y * w + x] * rowK[y] * s + abs(rowZ[y])) } }
    for tb in tubes { maxDepth = max(maxDepth, abs(tb.lo.z), abs(tb.hi.z)) }
    for b in balls { maxDepth = max(maxDepth, abs(b.c.z) + b.r) }
    if let he = headE { maxDepth = max(maxDepth, abs(he.c.z) + he.r.z + 0.1 * H) }
    if person != nil { maxDepth += 0.15 * H }
    for pl in plates { maxDepth = max(maxDepth, abs(pl.z) + pl.th); for v in pl.zmap { maxDepth = max(maxDepth, abs(v) + pl.th) } }
    if relief != nil { maxDepth += 0.07 * H }
    if let bt = backT {
        for y in 0..<front.mask.h { for x in 0..<w { maxDepth = max(maxDepth, bt[y * w + x] * rowK[y] * s + abs(rowZ[y])) } }
        maxDepth += 0.06 * H
    }
    if dbgOn { print("  back shape: \(backT != nil ? "dome" : "-") spine \(spine != nil) \(postureNote)") }
    let cell = person != nil ? max(min(H / Float(quality.res + 40), 0.2 * (person!.eyeD) * s), H / 420) : max(H / Float(quality.res + 40), s * 0.6)
    let pad = 4 * cell + 4 * s  // the surface must never touch the grid border (would leave holes)
    let lo = V3((Float(front.x0) - cx) * s - pad, -pad, -maxDepth - pad)
    let hi = V3((Float(front.x1) - cx) * s + pad, H + pad, maxDepth + pad)
    let dbg = ProcessInfo.processInfo.environment["MF_DEBUG"] != nil
    var tick = Date()
    func lap(_ n: String) { if dbg { print("  t \(n): \(String(format: "%.2f", Date().timeIntervalSince(tick)))s"); tick = Date() } }
    lap("prep")
    let mesh = meshImplicit(field, lo: lo, hi: hi, h: cell, smoothIters: 6)
    lap("mesh \(mesh.verts.count)v")

    // colours: flat palette regions. Front view for the front half; the (mirrored) back view
    // for the back half, or — without a back view — a heavily smoothed front map (body colours
    // only, so the face is not copied onto the back).
    var samples: [V3] = []
    let delightOn = (P["delight"] ?? 1) > 0.5
    let frontPaint = delightOn ? smoothPaint(front.img, front.mask) : front.img
    for i in 0..<(front.mask.w * front.mask.h) where front.mask.m[i] { samples.append(frontPaint.rgb(i % w, i / w)) }
    if let bv = back {  // same treatment as the front, and half the weight: the front decides the colours
        let bp = delightOn ? smoothPaint(bv.img, bv.mask) : bv.img
        var c = 0
        for i in 0..<(bv.mask.w * bv.mask.h) where bv.mask.m[i] { if c % 2 == 0 { samples.append(bp.rgb(i % bv.mask.w, i / bv.mask.w)) }; c += 1 }
    }
    var palette = quantize(samples, k: min(max(ncol, 2), 16))
    // drop tiny clusters (anti-aliasing colours) by merging them into their nearest neighbour
    do {
        var cnt = [Int](repeating: 0, count: palette.count)
        let step = max(1, samples.count / 8000)
        for i in stride(from: 0, to: samples.count, by: step) { cnt[nearestIndex(samples[i], palette)] += 1 }
        let total = cnt.reduce(0, +)
        let kept = palette.indices.filter { cnt[$0] * 200 >= total }
        if kept.count >= 2 { palette = kept.map { palette[$0] } }
    }
    let delight = (P["delight"] ?? 1) > 0.5
    let frontLab = cleanLabels(front, palette, delight: delight)
    let fh = front.mask.h
    // back labels expressed in front-view pixel space
    var backLabFront = [Int](repeating: 0, count: w * fh)
    if let bv = back {
        let bl = cleanLabels(bv, palette, delight: delight)
        let bs = H / bv.heightPx
        for y in 0..<fh {
            for x in 0..<w {
                let X = (Float(x) - cx) * s, Y = (by1 - Float(y)) * s
                let bx = min(max(Int((X / bs + bv.centerX).rounded()), 0), bv.mask.w - 1)
                let byy = min(max(Int((Float(bv.y1) - Y / bs).rounded()), 0), bv.mask.h - 1)
                backLabFront[y * w + x] = bl[byy * bv.mask.w + bx]
            }
        }
    } else {
        backLabFront = backFallback(frontLab, front.mask)
    }
    // atlas (2W x H, upsampled 3x): label boundaries are interpolated with a small Gaussian vote,
    // so outlines of eyes/mouth become smooth curves instead of enlarged pixels
    let up = 3
    let AW = 2 * w * up, AH = fh * up
    var atlas = [UInt8](repeating: 255, count: AW * AH * 4)
    let k = palette.count
    var votes = [Float](repeating: 0, count: k)
    // "original colours": the front half keeps the picture's own colours (detailed / painted art)
    // painted / detailed pictures (thousands of distinct colours) keep their own colours: flat
    // colour regions only suit cel-style art. "rawAuto" lets the picture decide unless the user
    // chose explicitly.
    let painterly: Bool = {
        var seen = Set<Int>()
        var n = 0
        for i in stride(from: 0, to: front.mask.m.count, by: 2) where front.mask.m[i] {
            let c: V3 = front.img.rgb(i % w, i / w)
            seen.insert(Int(c.x * 31) << 10 | Int(c.y * 31) << 5 | Int(c.z * 31)); n += 1
        }
        return n > 2000 && seen.count > 450
    }()
    let rawColors = (P["raw"] ?? 0) > 0.5 || ((P["rawAuto"] ?? 1) > 0.5 && painterly)
    if dbgOn { print("  colours: painterly \(painterly) raw \(rawColors)") }
    let inkLabel = palette.map { 0.3 * $0.x + 0.59 * $0.y + 0.11 * $0.z < 0.28 }
    // without a back picture the back is inferred from the front picture's own colours
    let rim = RimFill(mask: front.mask, sdist: front.sdist)
    var frontRaw: [V3]? = rawColors ? rim.fill((0..<(w * fh)).map { front.img.rgb($0 % w, $0 / w) }) : nil
    var backRaw: [V3]? = nil
    if rawColors {
        if let bv = back {
            // the back picture's own colours, laid onto the front picture's pixels (mirrored view)
            let bs = H / bv.heightPx
            var c = [V3](repeating: .zero, count: w * fh)
            for y in 0..<fh { for x in 0..<w {
                let X = (Float(x) - cx) * s, Y = (by1 - Float(y)) * s
                let bx = min(max(Int((X / bs + bv.centerX).rounded()), 0), bv.mask.w - 1)
                let byy = min(max(Int((Float(bv.y1) - Y / bs).rounded()), 0), bv.mask.h - 1)
                c[y * w + x] = bv.img.rgb(bx, byy)
            } }
            backRaw = rim.fill(c)
            // each picture carries its own lighting, so where the front and the back meet (the
            // side) they disagree: towards the outline both fade to their common average
            if var f = frontRaw, var b = backRaw {
                for i in 0..<(w * fh) where front.mask.m[i] || rim.inBand[i] {
                    let wd = max(0.35 * rim.lm[i], 3)
                    let a = 1 - min(max(front.sdist[i] / wd, 0), 1)
                    guard a > 0 else { continue }
                    let m = (f[i] + b[i]) / 2
                    f[i] = f[i] * (1 - a) + m * a; b[i] = b[i] * (1 - a) + m * a
                }
                frontRaw = f; backRaw = b
            }
        } else {
            backRaw = rim.fill(synthBackColours(front.img, front.mask, sdist: front.sdist, front: frontLab, back: backLabFront))
        }
    }
    let atlasFrontLab = rim.fill(frontLab, k: palette.count)
    let atlasBackLab = back == nil ? rim.fill(backLabFront, k: palette.count) : backLabFront
    for (half, lab) in [(0, atlasFrontLab), (1, atlasBackLab)] {
        for Y in 0..<AH {
            let sy = (Float(Y) + 0.5) / Float(up) - 0.5
            let y0 = Int(floor(sy))
            for X in 0..<(w * up) {
                let sx = (Float(X) + 0.5) / Float(up) - 0.5
                let x0 = Int(floor(sx))
                if rawColors && (half == 0 || backRaw != nil) {
                    let fx = min(max(sx, 0), Float(w - 1)), fy = min(max(sy, 0), Float(fh - 1))
                    let ix = min(Int(fx), w - 2), iy = min(Int(fy), fh - 2), ax = fx - Float(ix), ay = fy - Float(iy)
                    let pick: (Int, Int) -> V3 = { x, y in half == 0 ? frontRaw![y * w + x] : backRaw![y * w + x] }
                    let c00: V3 = pick(ix, iy), c10: V3 = pick(ix + 1, iy)
                    let c01: V3 = pick(ix, iy + 1), c11: V3 = pick(ix + 1, iy + 1)
                    let top: V3 = c00 * (1 - ax) + c10 * ax
                    let bot: V3 = c01 * (1 - ax) + c11 * ax
                    let c: V3 = top * (1 - ay) + bot * ay
                    let o = (Y * AW + X + half * w * up) * 4
                    atlas[o] = UInt8(clamp01(c.x) * 255); atlas[o + 1] = UInt8(clamp01(c.y) * 255)
                    atlas[o + 2] = UInt8(clamp01(c.z) * 255)
                    continue
                }
                for i in 0..<k { votes[i] = 0 }
                for yy in (y0 - 2)...(y0 + 3) {
                    let cy = min(max(yy, 0), fh - 1)
                    let dy = Float(yy) - sy
                    for xx in (x0 - 2)...(x0 + 3) {
                        let cxp = min(max(xx, 0), w - 1)
                        let dx = Float(xx) - sx
                        votes[lab[cy * w + cxp]] += exp(-(dx * dx + dy * dy) / (2 * 0.95 * 0.95))
                    }
                }
                // a wider kernel turns pixel staircases into smooth curves; ink gets a bonus so
                // thin lines are not eaten by the wider vote
                for i in 0..<k where inkLabel[i] { votes[i] *= 1.35 }
                var best = 0
                for i in 1..<k where votes[i] > votes[best] { best = i }
                let c = palette[best]
                let o = (Y * AW + X + half * w * up) * 4
                atlas[o] = UInt8(clamp01(c.x) * 255); atlas[o + 1] = UInt8(clamp01(c.y) * 255)
                atlas[o + 2] = UInt8(clamp01(c.z) * 255)
            }
        }
    }
    lap("texture")
    let texture = TextureAtlas(w: AW, h: AH, rgba: atlas, uvOf: { p, back in
        let (px, py) = toPix(p)
        let cxp = min(max(px, 0.5), Float(w) - 0.5), cyp = min(max(py, 0.5), Float(fh) - 0.5)
        return SIMD2((cxp + (back ? Float(w) : 0)) / Float(2 * w), cyp / Float(fh))
    }, behind: { p in
        // facing away from the viewer of the front picture (by the surface normal, so a limb or
        // wing set back in depth still shows the picture on its front)
        let e = cell * 0.5
        return field(p + V3(0, 0, e)) < field(p - V3(0, 0, e))
    })
    func label(_ p: V3) -> Int {
        let (px, py) = toPix(p)
        let ix = min(max(Int(px.rounded()), 0), w - 1), iy = min(max(Int(py.rounded()), 0), fh - 1)
        return texture.behind(p) ? backLabFront[iy * w + ix] : frontLab[iy * w + ix]
    }
    let slotsFor: ([V3]) -> [Int] = { vs in vs.map { label($0) } }
    let budget = quality.tris * 3 / 2 * (person != nil ? 2 : 1)  // round organic shapes need more triangles; faces more still
    /// post-decimation fairing: smooth facets, then snap back onto the exact surface
    func fair(_ vs: inout [V3], _ fs: [Tri]) {
        let before = vs
        let nb = neighbors(vs.count, fs)
        taubin(&vs, nb, iters: 3)
        defer {
            // never fold a triangle: faces whose orientation disagrees with the surface normal after
            // fairing get their vertices restored (twice, as restoring can expose a neighbour)
            for _ in 0..<2 {
                var bad = Set<Int>()
                for t in fs {
                    let a = vs[Int(t.x)], b = vs[Int(t.y)], c = vs[Int(t.z)]
                    let n = simd_cross(b - a, c - a)
                    let ctr = (a + b + c) / 3, e = cell * 0.5
                    let g = V3(field(ctr + V3(e, 0, 0)) - field(ctr - V3(e, 0, 0)),
                               field(ctr + V3(0, e, 0)) - field(ctr - V3(0, e, 0)),
                               field(ctr + V3(0, 0, e)) - field(ctr - V3(0, 0, e)))
                    if simd_dot(n, g) <= 0 { bad.insert(Int(t.x)); bad.insert(Int(t.y)); bad.insert(Int(t.z)) }
                }
                if bad.isEmpty { break }
                for i in bad { vs[i] = before[i] }
            }
        }
        for i in vs.indices {
            let p0 = vs[i]
            var p = p0
            for _ in 0..<2 {
                let e = cell * 0.5
                let g = V3(field(p + V3(e, 0, 0)) - field(p - V3(e, 0, 0)), field(p + V3(0, e, 0)) - field(p - V3(0, e, 0)),
                           field(p + V3(0, 0, e)) - field(p - V3(0, 0, e))) / (2 * e)
                p -= (field(p) / max(simd_dot(g, g), 1e-6)) * g
            }
            let d = p - p0, l = simd_length(d)
            vs[i] = l > cell ? p0 + d * (cell / l) : p
        }
    }
    var (dv, df) = decimate(mesh.verts, mesh.faces, target: budget, minQuality: 0.3)  // colours come from the texture
    lap("decimate")
    fair(&dv, df)
    lap("fair")
    func normalsOf(_ vs: [V3]) -> [V3] {
        vs.map { v in
            var g = V3(0, 0, 0)
            for step: Float in [0.5, 1.5, 4] {  // flat spots in the field: look a bit further
                g = V3(field(v + V3(cell * step, 0, 0)) - field(v - V3(cell * step, 0, 0)),
                       field(v + V3(0, cell * step, 0)) - field(v - V3(0, cell * step, 0)),
                       field(v + V3(0, 0, cell * step)) - field(v - V3(0, 0, cell * step)))
                if simd_length(g) > 1e-7 && g.x.isFinite && g.y.isFinite && g.z.isFinite { break }
            }
            let n = simd_length(g) > 1e-7 ? simd_normalize(g) : V3(0, 1, 0)
            return n.x.isFinite ? n : V3(0, 1, 0)
        }
    }
    let dn = normalsOf(dv)
    fixOrientation(dv, &df, dn)  // final guarantee: no see-through (back-facing) triangles
    let main = LOD(verts: dv, faces: df, normals: dn)
    lap("normals")
    var lodList: [LOD] = []
    if lods {
        var src = main
        for r: Float in [0.45, 0.18] {
            var (lv, lf) = decimate(src.verts, src.faces, target: Int(Float(budget) * r), minQuality: 0.25)
            fair(&lv, lf)
            let ln = normalsOf(lv)
            fixOrientation(lv, &lf, ln)
            let l = LOD(verts: lv, faces: lf, normals: ln)
            lodList.append(l)
            src = l
        }
    }
    // skeleton: limbs found in the silhouette get bone chains; otherwise the blob rig
    // (root / body / top, weights by height)
    let rigged = (P["limbs"] ?? 1) > 0.5 && person == nil
        ? buildImageRig(front, H: H, s: s, cx: cx, by1: by1, hints: RigHints(spec.imageHint ?? ""),
                        marks: strokes.indices.map { si -> (String, [SIMD2<Float>], [Float], Float) in
                            let st = strokes[si]
                            let z = plates.first { $0.si == si }.map { $0.z - zRowAt(st.pts[0].y) } ?? Float(st.layer) * zStep + ringZ[si] * 0.7
                            return (st.kind, st.pts, st.r, z)
                        },
                        zAt: { py in rowZ[min(max(Int(py.rounded()), 0), rowZ.count - 1)] },
                        depthAt: { py in
                            let y = min(max(Int(py.rounded()), 0), front.mask.h - 1)
                            var tmax: Float = 0
                            for x in 0..<w { tmax = max(tmax, tMap[y * w + x]) }
                            return tmax * rowK[y] * s
                        })
        : nil
    var bones: [Bone]
    let weightsFor: ([V3], [Tri]) -> ([SIMD4<UInt16>], [SIMD4<Float>])
    var personSummary = ""
    if let pm = person {
        // human skeleton: body bones from the pose, arms along their tubes, wings on their plates,
        // legs hidden in the lower body (a skirt follows them when walking)
        bones = pm.bones
        var armChains: [Int: (names: [String], fr: (Float, Float))] = [:]
        for (si, fr) in personArmFracs {
            let st = strokes[si]
            let side: Float = st.pts[0].x >= cx ? 1 : -1
            let sf = side > 0 ? "_L" : "_R"
            func at(_ f: Float) -> V3 {
                let i = min(Int(f * Float(st.pts.count - 1)), st.pts.count - 1)
                let q = st.pts[i]
                return V3((q.x - cx) * s, (by1 - q.y) * s, zRowAt(q.y))
            }
            let a = at(0), e = at(fr.0), wv = at(fr.1), t = at(1)
            bones.append(Bone("upper_arm" + sf, a, e, "chest", "arm", side: side, meta: ["index": 0, "count": 2]))
            bones.append(Bone("forearm" + sf, e, wv, "upper_arm" + sf, "arm", side: side, meta: ["index": 1, "count": 2]))
            bones.append(Bone("hand" + sf, wv, t, "forearm" + sf, "hand", side: side))
            armChains[si] = (["upper_arm" + sf, "forearm" + sf, "hand" + sf], fr)
        }
        var wingInfo: [Int: (root: SIMD2<Float>, lat: Float, names: [String])] = [:]
        for pl in plates {
            let st = strokes[pl.si]
            let root = st.pts[0]
            var tip = root, best: Float = 0
            for i in 0..<pl.sd.count where pl.sd[i] > 0 {
                let q = SIMD2(Float(i % w), Float(i / w)), d = simd_distance(q, root)
                if d > best { best = d; tip = q }
            }
            let side: Float = root.x >= cx ? 1 : -1
            let sf = side > 0 ? "_L" : "_R"
            func W(_ q: SIMD2<Float>) -> V3 {
                V3((q.x - cx) * s, (by1 - q.y) * s, front.bspline(pl.zmap, q.x, q.y, outside: pl.z))
            }
            let mid = root + (tip - root) * 0.45
            bones.append(Bone("wing" + sf, W(root), W(mid), "chest", "wing", side: side, meta: ["index": 0, "count": 2]))
            bones.append(Bone("wingtip" + sf, W(mid), W(tip), "wing" + sf, "wing", side: side, meta: ["index": 1, "count": 2]))
            wingInfo[pl.si] = (root, max(abs(tip.x - root.x), 1), ["wing" + sf, "wingtip" + sf])
        }
        personSummary = "人型 腕\(armChains.count) 翼\(wingInfo.count)"
        let names = bones.map(\.name)
        let idx = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, $0) })
        let hipBone = pm.bones[0]
        let waistYw = hipBone.tail.y, hipX = hipBone.head.x
        let sig = 0.3 * pm.eyeD * s
        weightsFor = { vs, _ in
            var jj = [SIMD4<UInt16>](), ww = [SIMD4<Float>]()
            for v in vs {
                var wts: [Int: Float] = [:]
                let dp = pm.parts.map { ($0.bone, $0.f(v)) }
                let dPerson = dp.map { $0.1 }.min() ?? .infinity
                let dRest = fieldRest(v)
                if dPerson < dRest {
                    for (b, d) in dp where d < dPerson + 4 * sig { wts[idx[b]!, default: 0] += expf(-(d - dPerson) / sig) }
                    // back hair below the shoulders follows the upper body, its top the head
                } else {
                    let (si, u) = partAt(v)
                    if si >= 0, let ch = armChains[si] {
                        let f = [Float(0), ch.fr.0, ch.fr.1, 1]
                        var k = 0
                        while k < 2 && u > f[k + 1] { k += 1 }
                        let tt = (u - f[k]) / max(f[k + 1] - f[k], 1e-4)
                        wts[idx[ch.names[k]]!, default: 0] += 1
                        if tt < 0.15 && k > 0 { wts[idx[ch.names[k - 1]]!, default: 0] += 1 - tt / 0.15 }
                        if u < 0.08 { wts[idx["chest"]!, default: 0] += 1 - u / 0.08 }
                    } else if si >= 0, let wi = wingInfo[si] {
                        let (px, _) = toPix(v)
                        let lat = min(abs(px - wi.root.x) / wi.lat, 1)
                        let a = min(max((lat - 0.35) / 0.2, 0), 1)
                        wts[idx[wi.names[0]]!, default: 0] += 1 - a
                        wts[idx[wi.names[1]]!, default: 0] += a
                        if lat < 0.08 { wts[idx["chest"]!, default: 0] += 1 - lat / 0.08 }
                    } else if v.y < waistYw {
                        // lower body: the hips near the waist, the legs further down (skirt sways)
                        let t = min(max((waistYw - v.y) / max(waistYw, 1e-4), 0), 1)
                        let sideL = v.x >= hipX
                        wts[idx["hips"]!, default: 0] += 1 - 0.75 * t
                        wts[idx[sideL ? "thigh_L" : "thigh_R"]!, default: 0] += 0.6 * t
                        wts[idx[sideL ? "thigh_R" : "thigh_L"]!, default: 0] += 0.15 * t
                    } else {
                        wts[idx["chest"]!, default: 0] += 1
                    }
                }
                let top = wts.sorted { $0.value > $1.value }.prefix(4)
                let sum = max(top.reduce(0) { $0 + $1.value }, 1e-6)
                var J = SIMD4<UInt16>(0, 0, 0, 0), Wt = SIMD4<Float>(0, 0, 0, 0)
                for (q, e) in top.enumerated() { J[q] = UInt16(e.key); Wt[q] = e.value / sum }
                jj.append(J); ww.append(Wt)
            }
            return (jj, ww)
        }
    } else if let r = rigged {
        bones = r.bones
        let names = r.bones.map(\.name), prims = r.prims
        let chains = r.chains
        weightsFor = { vs, fs in
            var (jj, ww) = skinWeights(vs, fs, prims, boneNames: names, sigma: 0.025 * H, smooth: 4)
            guard !chains.isEmpty else { return (jj, ww) }
            // drawn parts: the vertex belongs to the part whose surface it lies on; weights run
            // along that part's bone chain, blending into the body at the root
            let idx = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, $0) })
            for i in vs.indices {
                let (si, u) = partAt(vs[i])
                guard si >= 0, let ch = chains[si] else { continue }
                var wts: [Int: Float] = [:]
                let n = ch.bones.count
                var k = 0
                while k < n - 1 && u > ch.fracs[k + 1] { k += 1 }
                let lo = ch.fracs[k], hi = ch.fracs[k + 1]
                let tt = (u - lo) / max(hi - lo, 1e-4)
                let blend: Float = 0.12
                if tt < blend && k > 0 {
                    let a = 0.5 + 0.5 * tt / blend
                    wts[idx[ch.bones[k]]!, default: 0] += a; wts[idx[ch.bones[k - 1]]!, default: 0] += 1 - a
                } else if tt > 1 - blend && k < n - 1 {
                    let a = 0.5 + 0.5 * (1 - tt) / blend
                    wts[idx[ch.bones[k]]!, default: 0] += a; wts[idx[ch.bones[k + 1]]!, default: 0] += 1 - a
                } else {
                    wts[idx[ch.bones[k]]!, default: 0] += 1
                }
                if u < 0.12, let pb = idx[ch.parent] {  // root: share with the body bone it grows from
                    let a = u / 0.12
                    for key in wts.keys { wts[key]! *= 0.4 + 0.6 * a }
                    wts[pb, default: 0] += 0.6 * (1 - a)
                }
                let top = wts.sorted { $0.value > $1.value }.prefix(4)
                let sum = top.reduce(0) { $0 + $1.value }
                var J = SIMD4<UInt16>(0, 0, 0, 0), W = SIMD4<Float>(0, 0, 0, 0)
                for (q, e) in top.enumerated() { J[q] = UInt16(e.key); W[q] = e.value / sum }
                jj[i] = J; ww[i] = W
            }
            return (jj, ww)
        }
    } else {
        bones = [Bone("root", V3(0, 0, 0), V3(0, 0.15 * H, 0), nil, "root"),
                 Bone("body", V3(0, 0, 0), V3(0, 0.5 * H, 0), "root", "body"),
                 Bone("top", V3(0, 0.5 * H, 0), V3(0, H, 0), "body", "top")]
        weightsFor = { vs, _ in
            var j = [SIMD4<UInt16>](), wts = [SIMD4<Float>]()
            for v in vs {
                let u = v.y / H
                let wr = 1 - smooth01(u / 0.25)
                let wt = smooth01((u - 0.45) / 0.35)
                let wb = max(0, 1 - wr - wt)
                let s = wr + wt + wb
                j.append(SIMD4(0, 1, 2, 0))
                wts.append(SIMD4(wr / s, wb / s, wt / s, 0))
            }
            return (j, wts)
        }
    }
    let (jj, ww) = weightsFor(main.verts, main.faces)
    var colors = palette
    while colors.count < Slot.allCases.count { colors.append(V3(0.5, 0.5, 0.5)) }
    let m = Monster(spec: spec, quality: quality, bones: bones, prims: [], main: main, slot: slotsFor(main.verts),
                    joints: jj, weights: ww, colors: colors, emissive: [V3](repeating: .zero, count: colors.count),
                    material: MATERIAL_PRESETS[spec.material] ?? MATERIAL_PRESETS["skin"]!, lods: lodList, sigma: 0,
                    seconds: Date().timeIntervalSince(t0), slotsFor: slotsFor, weightsFor: weightsFor)
    m.texture = texture
    if person != nil {
        m.animKind = .biped
        m.rigSummary = personSummary
    } else if let r = rigged {
        m.animKind = r.animKind
        m.rigSummary = r.summary
    }
    return m
}

/// When the image is missing/unusable: a plain slime so the app never crashes.
private func fallbackMonster(_ spec: Spec, quality: Quality, t0: Date) -> Monster {
    var s = Spec.make(.slime, seed: 0, name: spec.name)
    s.params["hue"] = 0
    s.params["sat"] = 0
    return buildMonster(s, quality: quality, lods: false)
}

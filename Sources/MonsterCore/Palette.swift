import Compression
import Foundation
import simd

struct MaterialPreset {
    let rough: Float, metal: Float, alpha: Float, pattern: String, rim: Float
}

let MATERIAL_PRESETS: [String: MaterialPreset] = [
    "skin": .init(rough: 0.7, metal: 0, alpha: 1, pattern: "none", rim: 0.25),
    "scale": .init(rough: 0.5, metal: 0.05, alpha: 1, pattern: "scales", rim: 0.3),
    "fur": .init(rough: 0.95, metal: 0, alpha: 1, pattern: "fur", rim: 0.45),
    "jelly": .init(rough: 0.15, metal: 0, alpha: 0.82, pattern: "none", rim: 0.6),
    "metal": .init(rough: 0.3, metal: 0.9, alpha: 1, pattern: "panels", rim: 0.3),
    "rock": .init(rough: 1, metal: 0, alpha: 1, pattern: "rock", rim: 0.15),
    "plant": .init(rough: 0.8, metal: 0, alpha: 1, pattern: "veins", rim: 0.3),
    "bone": .init(rough: 0.75, metal: 0, alpha: 1, pattern: "none", rim: 0.2),
    "crystal": .init(rough: 0.05, metal: 0.2, alpha: 0.9, pattern: "facets", rim: 0.7),
    "fire": .init(rough: 0.6, metal: 0, alpha: 1, pattern: "flame", rim: 0.8),
    "ghost": .init(rough: 0.4, metal: 0, alpha: 0.6, pattern: "none", rim: 0.9),
    "chitin": .init(rough: 0.35, metal: 0.1, alpha: 1, pattern: "none", rim: 0.35),
]

func hsv(_ h: Float, _ s: Float, _ v: Float) -> V3 {
    let hh = (h - floor(h)) * 6
    let s = clamp01(s), v = clamp01(v)
    let i = Int(hh) % 6
    let f = hh - floor(hh)
    let p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f))
    switch i {
    case 0: return V3(v, t, p)
    case 1: return V3(q, v, p)
    case 2: return V3(p, v, t)
    case 3: return V3(p, q, v)
    case 4: return V3(t, p, v)
    default: return V3(v, p, q)
    }
}

/// -> (base colours, emissive colours) indexed by Slot.rawValue
func makePalette(_ p: [String: Float], material: String) -> ([V3], [V3]) {
    let h = p["hue"] ?? 0.33, s = p["sat"] ?? 0.55, v = p["val"] ?? 0.8
    let eh = p["eye_hue"] ?? 0.6, ah = p["accent_hue"] ?? 0.08
    var cols = [V3](repeating: .zero, count: Slot.allCases.count)
    cols[Slot.body.rawValue] = hsv(h, s, v)
    cols[Slot.belly.rawValue] = hsv(h + 0.04, s * 0.45, min(1, v * 1.15))
    cols[Slot.accent.rawValue] = hsv(ah, 0.6, material == "chitin" ? 0.55 : 0.85)
    cols[Slot.dark.rawValue] = hsv(h, 0.5, 0.18) * 0.6 + V3(0.35, 0.05, 0.08) * 0.4
    cols[Slot.eye.rawValue] = V3(0.97, 0.97, 0.95)
    cols[Slot.pupil.rawValue] = hsv(eh, 0.7, 0.25)
    cols[Slot.glint.rawValue] = V3(1, 1, 1)
    cols[Slot.tooth.rawValue] = V3(0.96, 0.94, 0.86)
    cols[Slot.membrane.rawValue] = hsv(h + 0.03, s * 0.8, v * 0.75)
    cols[Slot.spot.rawValue] = hsv(h - 0.03, min(1, s * 1.2), v * 0.7)
    if material == "chitin" {
        cols[Slot.eye.rawValue] = hsv(eh, 0.6, 0.35)
        cols[Slot.glint.rawValue] = hsv(eh, 0.2, 0.95)
    }
    var emis = [V3](repeating: .zero, count: cols.count)
    let e = p["emissive"] ?? 0
    if e > 0 {
        emis[Slot.accent.rawValue] = cols[Slot.accent.rawValue] * e
        emis[Slot.pupil.rawValue] = hsv(eh, 0.8, 1) * e
    }
    if material == "fire" { emis[Slot.accent.rawValue] = hsv(0.08, 0.9, 1) * max(e, 0.8) }
    return (cols, emis)
}

let PAL_CELL = 8
let PAL_GRID = 4

func slotUV(_ i: Int) -> SIMD2<Float> {
    SIMD2((Float(i % PAL_GRID) + 0.5) / Float(PAL_GRID), (Float(i / PAL_GRID) + 0.5) / Float(PAL_GRID))
}

/// RGBA pixels, row-major from the top.
func paletteImage(_ cols: [V3]) -> [UInt8] {
    let W = PAL_GRID * PAL_CELL
    var img = [UInt8](repeating: 255, count: W * W * 4)
    for (i, c) in cols.enumerated() {
        let cx = i % PAL_GRID, cy = i / PAL_GRID
        for y in (cy * PAL_CELL)..<((cy + 1) * PAL_CELL) {
            for x in (cx * PAL_CELL)..<((cx + 1) * PAL_CELL) {
                let o = (y * W + x) * 4
                img[o] = UInt8(clamp01(c.x) * 255)
                img[o + 1] = UInt8(clamp01(c.y) * 255)
                img[o + 2] = UInt8(clamp01(c.z) * 255)
            }
        }
    }
    return img
}

// MARK: - minimal PNG encoder (stored deflate blocks; no external libs)
private let crcTable: [UInt32] = (0..<256).map { n -> UInt32 in
    var c = UInt32(n)
    for _ in 0..<8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
    return c
}

private func crc32(_ data: [UInt8]) -> UInt32 {
    var c: UInt32 = 0xFFFF_FFFF
    for b in data { c = crcTable[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
    return c ^ 0xFFFF_FFFF
}

private func be32(_ v: UInt32) -> [UInt8] { [UInt8(v >> 24), UInt8((v >> 16) & 0xFF), UInt8((v >> 8) & 0xFF), UInt8(v & 0xFF)] }

func pngData(rgba: [UInt8], width: Int, height: Int) -> Data {
    var raw: [UInt8] = []
    raw.reserveCapacity((width * 4 + 1) * height)
    for y in 0..<height {
        raw.append(0)
        raw.append(contentsOf: rgba[(y * width * 4)..<((y + 1) * width * 4)])
    }
    var z: [UInt8] = [0x78, 0x01]
    var cap = raw.count + raw.count / 10 + 1024
    var dst = [UInt8](repeating: 0, count: cap)
    let n = compression_encode_buffer(&dst, cap, raw, raw.count, nil, COMPRESSION_ZLIB)  // raw DEFLATE
    if n > 0 {
        z = [0x78, 0x9C] + dst[0..<n]
    }
    cap = 0
    var pos = n > 0 ? raw.count : 0
    while pos < raw.count || raw.isEmpty {
        let n = min(65535, raw.count - pos)
        let final: UInt8 = pos + n >= raw.count ? 1 : 0
        z.append(final)
        z.append(UInt8(n & 0xFF)); z.append(UInt8(n >> 8))
        z.append(UInt8(~n & 0xFF)); z.append(UInt8((~n >> 8) & 0xFF))
        z.append(contentsOf: raw[pos..<(pos + n)])
        pos += n
        if raw.isEmpty { break }
    }
    var a: UInt32 = 1, b: UInt32 = 0
    for x in raw { a = (a + UInt32(x)) % 65521; b = (b + a) % 65521 }
    z.append(contentsOf: be32((b << 16) | a))
    func chunk(_ type: String, _ d: [UInt8]) -> [UInt8] {
        let t = Array(type.utf8)
        return be32(UInt32(d.count)) + t + d + be32(crc32(t + d))
    }
    var out: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    out += chunk("IHDR", be32(UInt32(width)) + be32(UInt32(height)) + [8, 6, 0, 0, 0])
    out += chunk("IDAT", z)
    out += chunk("IEND", [])
    return Data(out)
}

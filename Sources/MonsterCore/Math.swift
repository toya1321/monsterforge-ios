import Foundation
import simd

typealias V3 = SIMD3<Float>
typealias M3 = simd_float3x3
typealias M4 = simd_float4x4

@inline(__always) func sgn(_ x: Float) -> Float { x > 0 ? 1 : (x < 0 ? -1 : 0) }
@inline(__always) func clamp01(_ x: Float) -> Float { min(max(x, 0), 1) }

@inline(__always) func unit(_ v: V3) -> V3 {
    let l = simd_length(v)
    return l > 1e-9 ? v / l : V3(0, 0, 0)
}

func smooth01(_ x: Float) -> Float {
    let t = clamp01(x)
    return t * t * (3 - 2 * t)
}

/// trapezoid envelope: 0 before a, ramps to 1 at b, holds, ramps to 0 from c to d
func env(_ u: Float, _ a: Float, _ b: Float, _ c: Float, _ d: Float) -> Float {
    smooth01((u - a) / max(b - a, 1e-6)) * (1 - smooth01((u - c) / max(d - c, 1e-6)))
}

func rotX(_ a: Float) -> M3 {
    let c = cos(a), s = sin(a)
    return M3(rows: [V3(1, 0, 0), V3(0, c, -s), V3(0, s, c)])
}

func rotY(_ a: Float) -> M3 {
    let c = cos(a), s = sin(a)
    return M3(rows: [V3(c, 0, s), V3(0, 1, 0), V3(-s, 0, c)])
}

func rotZ(_ a: Float) -> M3 {
    let c = cos(a), s = sin(a)
    return M3(rows: [V3(c, -s, 0), V3(s, c, 0), V3(0, 0, 1)])
}

/// R = Rz * Ry * Rx (X applied first)
func euler(_ e: V3) -> M3 { rotZ(e.z) * rotY(e.y) * rotX(e.x) }

/// Deterministic RNG (SplitMix64) so a seed always gives the same monster on every device.
struct RNG {
    var state: UInt64
    init(_ seed: Int) { state = UInt64(bitPattern: Int64(seed)) &+ 0x9E37_79B9_7F4A_7C15 }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func uniform(_ a: Float = 0, _ b: Float = 1) -> Float {
        let x = Float(next() >> 40) / Float(1 << 24)
        return a + (b - a) * x
    }

    mutating func normal(_ sigma: Float = 1) -> Float {
        let u1 = max(uniform(), 1e-7), u2 = uniform()
        return sigma * sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
    }

    mutating func int(_ n: Int) -> Int { Int(next() % UInt64(max(n, 1))) }
}

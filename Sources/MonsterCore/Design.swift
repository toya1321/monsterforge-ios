import Foundation

// MARK: text -> spec (rule-based keywords, Japanese & English)
private let TYPE_WORDS: [(BodyType, [String])] = [
    (.slime, ["スライム", "ゼリー", "粘液", "ぷるぷる", "slime", "jelly", "blob", "goo"]),
    (.dragon, ["ドラゴン", "竜", "龍", "ワイバーン", "dragon", "wyvern", "drake"]),
    (.insect, ["昆虫", "虫", "蜘蛛", "クモ", "アリ", "蟻", "甲虫", "insect", "bug", "spider", "ant", "beetle"]),
    (.quadruped, ["四足", "獣", "犬", "猫", "狼", "オオカミ", "ネコ", "イヌ", "トラ", "キツネ", "quadruped", "wolf", "cat",
                  "dog", "beast", "tiger", "fox"]),
    (.biped, ["二足", "人型", "ゴブリン", "小鬼", "鬼", "インプ", "biped", "goblin", "imp", "humanoid", "ogre"]),
]
private let COLOR_WORDS: [(String, Float)] = [
    ("黄緑", 0.25), ("水色", 0.5), ("オレンジ", 0.07), ("ピンク", 0.92), ("赤", 0), ("橙", 0.07), ("黄", 0.14),
    ("緑", 0.33), ("青", 0.6), ("紫", 0.76), ("桃", 0.92), ("茶", 0.07), ("red", 0), ("orange", 0.07),
    ("yellow", 0.14), ("green", 0.33), ("cyan", 0.5), ("blue", 0.6), ("purple", 0.76), ("pink", 0.92), ("brown", 0.07),
]
private let ELEMENTS: [([String], [String: Float], String?)] = [
    (["炎", "火", "fire", "flame"], ["hue": 0.02, "emissive": 0.6, "accent_hue": 0.1], "fire"),
    (["氷", "雪", "ice", "frost"], ["hue": 0.55, "sat": 0.35, "val": 0.95, "accent_hue": 0.58], "crystal"),
    (["雷", "電気", "thunder", "electric"], ["hue": 0.14, "emissive": 0.5, "accent_hue": 0.6, "spikes": 4], nil),
    (["草", "植物", "葉", "plant", "leaf", "grass"], ["hue": 0.3, "accent_hue": 0.95], "plant"),
    (["岩", "石", "rock", "stone"], ["hue": 0.08, "sat": 0.15, "val": 0.55, "chubby": 0.6], "rock"),
    (["鋼", "機械", "メカ", "metal", "steel", "mech"], ["hue": 0.6, "sat": 0.1, "val": 0.7], "metal"),
    (["幽霊", "ゴースト", "霊", "ghost", "spirit"], ["hue": 0.7, "sat": 0.25, "val": 0.95, "emissive": 0.3], "ghost"),
    (["毒", "poison", "toxic"], ["hue": 0.78, "pattern": 1, "accent_hue": 0.3], nil),
    (["水", "海", "water", "sea"], ["hue": 0.58], "jelly"),
    (["闇", "影", "dark", "shadow"], ["hue": 0.75, "sat": 0.4, "val": 0.3, "emissive": 0.4, "eye_hue": 0], nil),
]
private let FEATURES: [([String], [String: Float], String?)] = [
    (["一本角", "ユニコーン", "single horn", "unicorn"], ["horn_count": 1, "horn_len": 1.4], nil),
    (["三本角", "3本角", "three horns"], ["horn_count": 3], nil),
    (["角", "ツノ", "horn"], ["horn_count": 2], nil),
    (["翼", "羽", "wing"], ["wing_span": 1.2], nil),
    (["牙", "キバ", "fang", "tusk"], ["fangs": 1], nil),
    (["長い尻尾", "long tail"], ["tail_len": 1.7], nil),
    (["尻尾なし", "no tail", "tailless"], ["tail_len": 0], nil),
    (["尻尾", "しっぽ", "tail"], ["tail_len": 1.1], nil),
    (["トゲ", "棘", "spike", "spiky"], ["spikes": 5], nil),
    (["耳", "ear"], ["ear_size": 1], nil),
    (["斑点", "まだら", "spot"], ["pattern": 1], nil),
    (["縞", "しま", "stripe"], ["pattern": 2], nil),
    (["光る", "発光", "glow"], ["emissive": 0.7], nil),
    (["8本脚", "八本脚", "蜘蛛", "spider", "eight legs"], ["leg_pairs": 4], nil),
    (["4本脚", "四本脚"], ["leg_pairs": 2], nil),
    (["長い首", "long neck"], ["neck_len": 1.8], nil),
    (["長い脚", "long legs"], ["leg_len": 1.4], nil),
    (["短い脚", "短足", "short legs"], ["leg_len": 0.7], nil),
    (["鼻", "マズル", "snout", "muzzle"], ["snout_len": 1], nil),
    (["巨大", "大きい", "でかい", "big", "huge"], ["size": 1.4], nil),
    (["小さい", "ちいさい", "ミニ", "small", "tiny"], ["size": 0.7], nil),
    (["かわいい", "可愛い", "キュート", "cute"], ["head_size": 1.35, "eye_size": 1.35, "fangs": 0, "spikes": 0,
                                         "chubby": 1.3], nil),
    (["凶暴", "怖い", "強そう", "fierce", "scary"], ["fangs": 1, "eye_size": 0.8, "spikes": 5, "horn_count": 2,
                                             "head_size": 0.95, "sat": 0.7, "val": 0.6], nil),
    (["太った", "ぽっちゃり", "丸い", "fat", "chubby", "round"], ["body_w": 1.35, "body_h": 1.2, "chubby": 1.5], nil),
    (["細い", "スリム", "痩せた", "thin", "slim"], ["body_w": 0.75, "leg_thick": 0.75, "arm_thick": 0.8], nil),
    (["目が大きい", "big eyes"], ["eye_size": 1.5], nil),
    (["目が小さい", "small eyes"], ["eye_size": 0.7], nil),
    (["白", "white"], ["sat": 0.08, "val": 0.95], nil),
    (["黒", "black"], ["val": 0.25, "sat": 0.3], nil),
    (["金", "ゴールド", "gold"], ["hue": 0.12, "sat": 0.75, "val": 0.95], "metal"),
    (["銀", "シルバー", "silver"], ["sat": 0.05, "val": 0.85], "metal"),
    (["鱗", "うろこ", "scale"], [:], "scale"),
    (["毛", "もふもふ", "fur", "fluffy"], ["chubby": 1.3], "fur"),
    (["甲殻", "殻", "shell", "carapace"], ["spikes": 3], "chitin"),
    (["骨", "bone", "skeleton"], ["sat": 0.1, "val": 0.9], "bone"),
    (["結晶", "クリスタル", "crystal"], ["emissive": 0.3], "crystal"),
]

private func has(_ text: String, _ words: [String]) -> Bool {
    let t = text.lowercased()
    return words.contains { t.contains($0.lowercased()) }
}

/// Returns the spec and a list of what was understood.
func specFromText(_ text: String, seed: Int, name: String? = nil) -> (Spec, [String]) {
    var understood: [String] = []
    var body: BodyType = has(text, ["翼", "wing"]) ? .dragon : .biped
    var found = false
    for (t, words) in TYPE_WORDS where has(text, words) {
        body = t
        found = true
        understood.append("体型:\(t.label)")
        break
    }
    if !found { understood.append("体型:既定(\(body.label))") }
    var over: [String: Float] = [:]
    var material: String? = nil
    for (kws, vals, mat) in ELEMENTS where has(text, kws) {
        for (k, v) in vals { over[k] = v }
        if let m = mat { material = m }
        understood.append("属性:\(kws[0])")
    }
    for (c, h) in COLOR_WORDS where text.lowercased().contains(c) {
        over["hue"] = h
        understood.append("色:\(c)")
        break
    }
    var hornSet = false
    for (kws, vals, mat) in FEATURES where has(text, kws) {
        if vals["horn_count"] != nil {
            if hornSet { continue }
            hornSet = true
        }
        for (k, v) in vals { over[k] = v }
        if let m = mat { material = m }
        understood.append(kws[0])
    }
    var spec = Spec.make(body, seed: seed, name: name, overrides: over, material: material)
    spec.sourceText = text
    return (spec, understood)
}

// MARK: variation tools
private let HUES: Set<String> = ["hue", "accent_hue", "eye_hue"]

func randomize(_ spec: Spec, seed: Int, amount: Float) -> Spec {
    var s = spec
    var rng = RNG(seed &* 7919 &+ 13)
    for d in SCHEMA {
        guard var v = s.params[d.key] else { continue }
        if HUES.contains(d.key) {
            v = (v + rng.normal(amount * 0.3)).truncatingRemainder(dividingBy: 1)
            if v < 0 { v += 1 }
        } else if d.isInt {
            if rng.uniform() < amount * 0.5 { v += Float(rng.int(3) - 1) }
        } else {
            v += rng.normal(amount * (d.max - d.min) * 0.25)
        }
        s.params[d.key] = v
    }
    clampParams(&s.params)
    s.seed = seed
    s.name = "\(spec.bodyType.rawValue)_\(seed)"
    return s
}

func colorVariants(_ spec: Spec, n: Int = 3) -> [Spec] {
    (0..<n).map { i in
        var s = spec
        func wrap(_ x: Float) -> Float { x - floor(x) }
        if i == n - 1 {
            s.params["hue"] = wrap((s.params["hue"] ?? 0) + 0.5)
            s.params["accent_hue"] = wrap((s.params["accent_hue"] ?? 0) + 0.35)
            s.params["sat"] = min(1, (s.params["sat"] ?? 0.5) * 1.2)
            s.params["emissive"] = max(s.params["emissive"] ?? 0, 0.25)
            s.name = spec.name + "_rare"
        } else {
            s.params["hue"] = wrap((s.params["hue"] ?? 0) + Float(i + 1) / Float(n + 1))
            s.name = spec.name + "_c\(i + 1)"
        }
        s.variantOf = spec.name
        return s
    }
}

func evolve(_ spec: Spec, stage: Int = 2) -> Spec {
    var s = spec
    var p = s.params
    func mul(_ k: String, _ f: Float) { p[k] = (p[k] ?? 1) * f }
    for _ in 0..<(stage - 1) {
        mul("size", 1.22); mul("head_size", 0.9); mul("eye_size", 0.9); mul("horn_len", 1.2)
        if spec.bodyType != .slime { p["horn_count"] = min(3, (p["horn_count"] ?? 0) + 1) }
        p["spikes"] = (p["spikes"] ?? 0) + 2
        p["fangs"] = 1
        mul("tail_len", 1.15)
        if (p["wing_span"] ?? 0) > 0 { mul("wing_span", 1.2) }
        p["sat"] = min(1, (p["sat"] ?? 0.5) * 1.1)
        mul("val", 0.92); mul("leg_thick", 1.1); mul("chubby", 0.9)
        if spec.bodyType == .slime { p["crest"] = 2 }
    }
    p["emissive"] = max(p["emissive"] ?? 0, 0.15 * Float(stage - 1))
    clampParams(&p)
    s.params = p
    s.name = spec.name + "_evo\(stage)"
    s.evolvedFrom = spec.name
    return s
}

/// 配合: keeps one parent's skeleton (animation compatible) and mixes genes from both.
func breed(_ a: Spec, _ b: Spec, seed: Int, mutation: Float = 0.08) -> Spec {
    var rng = RNG(seed &* 31 &+ 7)
    let baseIsA = rng.uniform() < 0.6
    let base = baseIsA ? a : b, other = baseIsA ? b : a
    var child = base
    for d in SCHEMA {
        guard let va = base.params[d.key], let vb = other.params[d.key] else { continue }
        var v: Float
        if HUES.contains(d.key) {
            var diff = (vb - va + 0.5).truncatingRemainder(dividingBy: 1)
            if diff < 0 { diff += 1 }
            diff -= 0.5
            v = va + diff * rng.uniform(0.25, 0.75)
            v -= floor(v)
        } else if d.isInt {
            v = rng.uniform() < 0.5 ? va : vb
        } else {
            let t = rng.uniform(0.25, 0.75)
            v = va * (1 - t) + vb * t + rng.normal(mutation * (d.max - d.min) * 0.2)
        }
        child.params[d.key] = v
    }
    child.material = rng.uniform() < 0.5 ? base.material : other.material
    clampParams(&child.params)
    child.seed = seed
    child.name = "\(a.name)x\(b.name)_\(seed)"
    child.parents = [a.name, b.name]
    return child
}

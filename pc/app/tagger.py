"""What is in the picture, the way a person would say it: anime image tagger (WD ViT Tagger v3, ONNX,
Apache-2.0, runs locally on the CPU). "1girl, angel, feathered wings, pink hair, long dress, holding orb..."
The tags decide the obvious things up front - humanoid or not, wings, tail, a long skirt, how many arms and
legs - instead of leaving them to settings or to guessing from the 3-D shape."""
import csv
import os
import urllib.request

import numpy as np
from PIL import Image

REPO = "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/main/"
FILES = ("model.onnx", "selected_tags.csv")


def ensure_model(root, log=print):
    d = os.path.join(root, "models", "wdtagger")
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        p = os.path.join(d, f)
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            continue
        if f == "model.onnx":
            log("絵の内容を読むAI(WD Tagger)をダウンロード中(約380MB、初回だけ)")
        urllib.request.urlretrieve(REPO + f, p + ".part")
        os.replace(p + ".part", p)
    return d


_S = {}


def tags(path, root, log=print, thresh=0.35):
    """{tag: probability} for one picture"""
    d = ensure_model(root, log)
    if d not in _S:
        import onnxruntime as ort
        sess = ort.InferenceSession(os.path.join(d, "model.onnx"), providers=["CPUExecutionProvider"])
        names = []
        with open(os.path.join(d, "selected_tags.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names.append((row["name"], int(row["category"])))
        _S[d] = (sess, names)
    sess, names = _S[d]
    inp = sess.get_inputs()[0]
    size = int(inp.shape[1]) if isinstance(inp.shape[1], int) else 448
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    im = bg.convert("RGB")
    w, h = im.size; s = max(w, h)
    sq = Image.new("RGB", (s, s), (255, 255, 255)); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    sq = sq.resize((size, size), Image.BICUBIC)
    x = np.asarray(sq).astype(np.float32)[:, :, ::-1]          # BGR, 0..255, NHWC
    prob = sess.run(None, {inp.name: np.ascontiguousarray(x[None])})[0][0]
    # the tag list writes "pink_hair"; everything here uses plain words
    return {n.replace("_", " "): float(p) for (n, c), p in zip(names, prob) if c != 9 and p >= thresh}


def _any(t, *keys, th=0.35):
    return max((t.get(k, 0.0) for k in keys), default=0.0) >= th


def understand(t):
    """the obvious facts about the character from its tags"""
    t = {k.replace("_", " "): v for k, v in t.items()}
    person = _any(t, "1girl", "1boy", "solo", "multiple girls", "humanoid", "1other", th=0.5) or \
        _any(t, "elf", "angel", "demon girl", "monster girl", "knight", "witch", "android")
    no_humans = t.get("no humans", 0) > 0.5
    beast = _any(t, "animal", "dog", "cat", "wolf", "horse", "dragon", "dinosaur", "lion", "fox", "bear", "pokemon (creature)", th=0.5)
    blob = _any(t, "slime (creature)", "slime (substance)", "blob", "ghost", "jellyfish", th=0.5)
    if person and not (no_humans and beast):
        kind = "humanoid"
    elif blob:
        kind = "blob"
    elif beast or no_humans:
        kind = "quadruped" if beast else "humanoid"
    else:
        kind = None
    wings = _any(t, "wings", "angel wings", "feathered wings", "bat wings", "dragon wings", "demon wings", "insect wings",
                 "butterfly wings", "fairy wings", "white wings", "black wings")
    tail = _any(t, "tail", "dragon tail", "demon tail", "fox tail", "cat tail", "wolf tail", "monkey tail", "lizard tail")
    skirt = _any(t, "long dress", "long skirt", "gown", "robe", "wedding dress", "ball gown", "very long dress", "hakama skirt",
                 "floor-length dress", th=0.3)
    # a dress in a full-body picture where no legs, feet or shoes show anywhere: it reaches the floor
    legs_seen = _any(t, "legs", "bare legs", "thighs", "thighhighs", "pantyhose", "knees", "feet", "barefoot", "shoes",
                     "boots", "sandals", "high heels", "socks", "kneehighs", "zettai ryouiki", "miniskirt", "short dress",
                     "shorts", "pants", th=0.3)
    if not skirt and _any(t, "dress", "white dress", "skirt", th=0.4) and t.get("full body", 0) > 0.3 and not legs_seen:
        skirt = True
    arms = 4 if _any(t, "multiple arms", "extra arms", "four arms", th=0.5) else 2
    legs = 0 if _any(t, "lamia", "mermaid", "no legs", "snake tail", th=0.5) else 2
    held = None
    for k, name in (("holding orb", "オーブ"), ("orb", "オーブ"), ("crystal ball", "水晶玉"), ("holding ball", "ボール"),
                    ("holding sword", "剣"), ("holding staff", "杖"), ("holding weapon", "武器"), ("holding book", "本")):
        if t.get(k, 0) >= 0.35:
            held = name; break
    hair = next((k.replace(" hair", "") for k, _ in sorted(t.items(), key=lambda kv: -kv[1])
                 if k.endswith(" hair") and k.split()[0] in ("pink", "blonde", "black", "white", "red", "blue", "green",
                                                            "purple", "brown", "silver", "grey", "orange", "aqua")), None)
    return {"kind": kind, "wings": wings, "tail": tail, "skirt": skirt, "arms": arms, "legs": legs, "held": held,
            "hair": hair, "angel": _any(t, "angel", "halo", "angel wings")}


JP_COL = {"pink": "ピンク", "blonde": "金", "black": "黒", "white": "白", "red": "赤", "blue": "青", "green": "緑",
          "purple": "紫", "brown": "茶", "silver": "銀", "grey": "灰", "orange": "オレンジ", "aqua": "水色"}


def describe(u):
    parts = []
    parts.append({"humanoid": "人型", "quadruped": "四足", "blob": "不定形"}.get(u["kind"], "形は不明"))
    if u["kind"] == "humanoid":
        parts.append(f"腕{u['arms']}本・足{u['legs']}本" if u["legs"] else f"腕{u['arms']}本・足なし")
    if u["angel"]:
        parts.append("天使")
    if u["wings"]:
        parts.append("翼あり")
    if u["tail"]:
        parts.append("尻尾あり")
    if u["skirt"]:
        parts.append("ロングスカート")
    if u["hair"]:
        parts.append(f"{JP_COL.get(u['hair'], u['hair'])}色の髪")
    if u["held"]:
        parts.append(f"手に{u['held']}")
    return "・".join(parts)

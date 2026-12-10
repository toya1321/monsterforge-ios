"""Check which way each picture looks (front / back / facing left / facing right) before generating,
so a picture put in the wrong slot is caught instead of confusing the 3D generator."""
import numpy as np
from PIL import Image
from scipy import ndimage
from .texproj import _srgb2lab, picture


def _prep(path):
    rgb, mask = picture(path, 512)
    ys, xs = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max()
    low = mask[y1 - (y1 - y0) // 4:y1 + 1]; lx = np.nonzero(low.any(0))[0]
    axis = (lx.min() + lx.max()) / 2 if len(lx) else xs.mean()
    hh = int(0.3 * (y1 - y0)); half = int(0.15 * (y1 - y0))
    region = np.zeros_like(mask); region[y0:y0 + hh, max(0, int(axis - half)):int(axis + half)] = True
    head = mask & region
    lab = _srgb2lab(rgb.astype(np.float64))
    w = mask.shape[1]; sh = int(round(axis - w / 2))
    m2 = np.roll(mask, -sh, axis=1); sym = (m2 & m2[:, ::-1]).sum() / max((m2 | m2[:, ::-1]).sum(), 1)
    return dict(lab=lab, mask=mask, head=head, half=half, axis=axis, y0=y0, y1=y1, sym=float(sym))


def front_skin(f):
    """skin colour = the face in the front picture (light, warm, low chroma pixels in the middle of the head)"""
    lab = f["lab"]; h = f["head"]
    cy = f["y0"] + int(0.62 * (0.3 * (f["y1"] - f["y0"]))); r = max(3, f["half"] // 3)
    box = np.zeros_like(h); box[cy - r:cy + r, int(f["axis"] - r):int(f["axis"] + r)] = True
    v = lab[box & h]
    v = v[(v[:, 0] > 55) & (np.hypot(v[:, 1], v[:, 2]) < 35)]
    return np.median(v, 0) if len(v) > 10 else np.array([85.0, 10.0, 12.0])


def front_hair(f):
    lab = f["lab"]; h = f["head"]
    top = h.copy(); top[f["y0"] + int(0.1 * (f["y1"] - f["y0"])):] = False
    v = lab[top]
    return np.median(v, 0) if len(v) > 10 else np.array([50.0, 40.0, 0.0])


def describe(f, skin, hair=None):
    lab = f["lab"]; h = f["head"]
    d = np.linalg.norm((lab - skin) * [0.6, 1, 1], axis=-1)
    sk = h & (d < 7)
    if hair is not None:
        sk &= np.linalg.norm((lab - hair) * [0.6, 1, 1], axis=-1) > d + 6     # clearly closer to skin than to hair
    frac = sk.sum() / max(h.sum(), 1)
    hairfrac = 0.0
    if hair is not None:
        # the middle of the head: face in front, hair at the back
        mid = h.copy(); yy = np.arange(h.shape[0])[:, None]
        mid &= (yy > f["y0"] + 0.12 * (f["y1"] - f["y0"])) & (yy < f["y0"] + 0.26 * (f["y1"] - f["y0"]))
        mid &= np.abs(np.arange(h.shape[1])[None, :] - f["axis"]) < 0.5 * f["half"]
        hairfrac = float((mid & (np.linalg.norm((lab - hair) * [0.5, 1, 1], axis=-1) < 22)).sum() / max(mid.sum(), 1))
    off = 0.0
    if sk.sum() > 15:
        off = (np.nonzero(sk)[1].mean() - np.nonzero(h)[1].mean()) / max(f["half"], 1)
    return dict(skin=float(frac), off=float(off), sym=f["sym"], hair=hairfrac)


def kinds(paths):
    pre = {k: _prep(p) for k, p in paths.items()}
    skin = front_skin(pre["front"]) if "front" in pre else np.array([85.0, 10.0, 12.0])
    hair = front_hair(pre["front"]) if "front" in pre else None
    info = {k: describe(v, skin, hair) for k, v in pre.items()}
    fs = info.get("front", {}).get("skin", 0.2)
    kind = {}
    for k, v in info.items():
        if k == "front":
            kind[k] = "front"
        elif v["sym"] > 0.75:      # a symmetric outline that is not the front: the back
            kind[k] = "back"
        else:
            kind[k] = "right" if v["off"] > 0 else "left"
    return kind, info


def check_slots(paths, side_facing="right", log=print):
    """paths: {'front','side','back','side2'} -> corrected dict + messages"""
    kind, info = kinds(paths)
    want = {"front": "front", "back": "back", "side": side_facing, "side2": "left" if side_facing == "right" else "right"}
    msgs = []
    bad = [k for k in paths if kind[k] != want[k]]
    found = sorted(kind[k] for k in paths if k != "front")
    consistent = found.count("front") == 0 and found.count("back") <= 1 and found.count("left") <= 1 and found.count("right") <= 1
    if not bad or not consistent:
        return dict(paths), side_facing, msgs, kind
    # try to put every picture where it belongs (front stays where the user put it)
    out = {"front": paths["front"]} if "front" in paths else {}
    pool = {k: v for k, v in paths.items() if k != "front"}
    by_kind = {}
    for k, p in pool.items():
        by_kind.setdefault(kind[k], []).append(k)
    if "back" in by_kind:
        out["back"] = paths[by_kind["back"][0]]
    sides = [k for k in pool if kind[k] in ("left", "right")]
    facing = side_facing
    if sides:
        first = sides[0]
        out["side"] = paths[first]; facing = kind[first]
        if len(sides) > 1:
            out["side2"] = paths[sides[1]]
    names = {"front": "正面", "side": "横", "back": "背面", "side2": "反対の横"}
    kj = {"front": "正面", "back": "背面", "right": "右向き", "left": "左向き"}
    for k in bad:
        msgs.append(f"「{names[k]}」の欄の絵は {kj[kind[k]]} に見えます")
    return out, facing, msgs, kind

"""Re-draw a drawn face the way anime 3D games paint them: one flat skin tone, clean vector eyes
(eye white, iris with a soft gradient, pupil, highlights, a bold tapered upper lash line), thin brows and a
small mouth line - positioned, sized and coloured from the original picture, but none of its pencil texture."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from .texproj import _srgb2lab, toonify


def _ellipse_of(mask):
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    ev, evec = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
    a, b = 2 * np.sqrt(np.maximum(ev[::-1], 1e-6))
    return cx, cy, a, b, ang


def analyse(rgb, mask):
    """find skin, eyes, brows and mouth in a face crop. returns None when no face is found"""
    h, w = mask.shape
    lab = _srgb2lab(rgb.astype(np.float64)); L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    cand = mask & (L > 62) & (A > 1) & (A < 28) & (B > 3) & (B < 32)
    if cand.sum() < 0.03 * h * w:
        return None
    sk = np.median(lab[cand], 0)
    near = mask & (np.abs(L - sk[0]) < 18) & (np.hypot(A - sk[1], B - sk[2]) < 7) & (A > 3.5)
    near = ndimage.binary_closing(near, iterations=2)
    lab_cc, n = ndimage.label(near)
    if not n:
        return None
    # the face: the big skin area closest to the middle of the crop
    best = None
    for i in range(1, n + 1):
        cc = lab_cc == i; sz = cc.sum()
        if sz < 0.02 * h * w:
            continue
        ys, xs = np.nonzero(cc)
        d = np.hypot(xs.mean() / w - 0.5, ys.mean() / h - 0.55)
        sc = sz * (1.2 - d)
        if best is None or sc > best[0]:
            best = (sc, cc)
    if best is None:
        return None
    r_ = max(3, int(0.035 * max(h, w)))
    face = ndimage.binary_fill_holes(ndimage.binary_closing(best[1], structure=np.ones((3, 3)), iterations=r_)) & mask
    fy, fx = np.nonzero(face); fy0, fy1, fx0, fx1 = fy.min(), fy.max(), fx.min(), fx.max()
    feat = face & ~near & (L < sk[0] - 12)
    feat = ndimage.binary_opening(feat, iterations=1)
    cc, n = ndimage.label(feat)
    comps = []
    for i in range(1, n + 1):
        m = cc == i
        if m.sum() < 12:
            continue
        ys, xs = np.nonzero(m)
        comps.append(dict(m=m, n=int(m.sum()), cx=xs.mean(), cy=ys.mean(), x0=xs.min(), x1=xs.max(), y0=ys.min(), y1=ys.max()))
    fh = fy1 - fy0; fw = fx1 - fx0
    # eyes: the two biggest blobs side by side in the upper part of the face
    eyes = [c for c in comps if c["cy"] < fy0 + 0.75 * fh]
    eyes.sort(key=lambda c: -c["n"])
    pair = None
    for i in range(min(6, len(eyes))):
        for j in range(i + 1, min(6, len(eyes))):
            a, b = eyes[i], eyes[j]
            if abs(a["cy"] - b["cy"]) < 0.12 * fh and abs(a["cx"] - b["cx"]) > 0.22 * fw and min(a["n"], b["n"]) > 0.35 * max(a["n"], b["n"]):
                pair = sorted([a, b], key=lambda c: c["cx"]); break
        if pair:
            break
    if not pair:
        analyse.debug = dict(comps=[(int(c["cx"]), int(c["cy"]), c["n"]) for c in comps], fbox=(fx0, fy0, fx1, fy1))
        return None
    ey = np.mean([e["cy"] for e in pair]); eh = np.mean([e["y1"] - e["y0"] for e in pair])
    brows = []
    for e in pair:
        cands = [c for c in comps if all(c is not q for q in pair) and c["cy"] < e["y0"] and e["y0"] - c["cy"] < 1.6 * eh
                 and abs(c["cx"] - e["cx"]) < 0.8 * (e["x1"] - e["x0"]) and (c["x1"] - c["x0"]) > 1.8 * (c["y1"] - c["y0"])]
        brows.append(max(cands, key=lambda c: c["n"]) if cands else None)
    mouth = [c for c in comps if all(c is not q for q in pair) and c["cy"] > ey + 1.2 * eh and abs(c["cx"] - (pair[0]["cx"] + pair[1]["cx"]) / 2) < 0.2 * fw]
    mouth = max(mouth, key=lambda c: c["n"]) if mouth else None
    return dict(lab=lab, skin=sk, near=near, face=face, eyes=pair, brows=brows, mouth=mouth, fbox=(fx0, fy0, fx1, fy1))


def _lab2rgb255(lab):
    from .texproj import _lab2srgb
    return tuple(int(v * 255 + 0.5) for v in _lab2srgb(np.asarray(lab, float)))


def redraw(rgb, mask, scale=4):
    """rgb: face crop 0..1, mask: creature pixels. returns the re-drawn crop (same size) or None"""
    info = analyse(rgb, mask)
    if info is None:
        return None
    h, w = mask.shape
    base = toonify(rgb, mask, k=24)                     # hair, ears, accessories: flat anime colours
    lab = info["lab"]; sk = info["skin"]
    S = scale
    img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)).resize((w * S, h * S), Image.LANCZOS)
    skin_rgb = _lab2rgb255([sk[0] + 3, sk[1], sk[2]])
    # flat skin over the whole face, features erased (they are drawn again below)
    face_fill = ndimage.binary_dilation(info["face"], iterations=1) & mask
    fm = Image.fromarray((face_fill * 255).astype(np.uint8)).resize((w * S, h * S), Image.BILINEAR).filter(ImageFilter.GaussianBlur(S * 0.6))
    img = Image.composite(Image.new("RGB", img.size, skin_rgb), img, fm)
    d = ImageDraw.Draw(img)
    line_col = _lab2rgb255([max(10, sk[0] - 70), sk[1] * 0.8 + 8, sk[2] * 0.4])
    # soft blush
    blush = Image.new("L", img.size, 0); bd = ImageDraw.Draw(blush)
    for e in info["eyes"]:
        ew = (e["x1"] - e["x0"]) * S; cx = e["cx"] * S; cy = (e["y1"] + 0.55 * (e["y1"] - e["y0"])) * S
        bd.ellipse([cx - ew * 0.45, cy - ew * 0.16, cx + ew * 0.45, cy + ew * 0.16], fill=70)
    blush = blush.filter(ImageFilter.GaussianBlur(S * 3))
    img = Image.composite(Image.new("RGB", img.size, _lab2rgb255([sk[0] - 4, sk[1] + 14, sk[2] + 2])), img, blush)
    d = ImageDraw.Draw(img)
    centre_x = (info["eyes"][0]["cx"] + info["eyes"][1]["cx"]) / 2
    for e in info["eyes"]:
        m = e["m"]; cx, cy, a, b, ang = _ellipse_of(m)
        x0, x1, y0, y1 = e["x0"], e["x1"], e["y0"], e["y1"]
        ew = (x1 - x0 + 1); eh = (y1 - y0 + 1)
        outer = 1 if cx > centre_x else -1            # which side is the outer corner
        # iris colour: the most colourful pixels inside the eye
        el = lab[m]; chroma = np.hypot(el[:, 1], el[:, 2])
        iris = el[chroma >= np.percentile(chroma, 70)]
        ic = np.median(iris, 0) if len(iris) else np.array([45, 0, -20])
        ic = np.array([np.clip(ic[0], 35, 70), ic[1] * 1.25, ic[2] * 1.25])
        # eye white: an almond from corner to corner
        top = cy - eh * 0.45; bot = cy + eh * 0.42
        pts = []
        for t in np.linspace(0, 1, 40):
            x = x0 + (x1 - x0) * t
            pts.append((x * S, (top + (cy - top) * (2 * t - 1) ** 2 * 0.55 + (0.12 * eh * outer * (t - 0.5))) * S))
        for t in np.linspace(1, 0, 40):
            x = x0 + (x1 - x0) * t
            pts.append((x * S, (bot - (bot - cy) * (2 * t - 1) ** 2 * 0.6) * S))
        d.polygon(pts, fill=(250, 248, 250))
        # iris + pupil + highlights, clipped to the almond
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(layer)
        ir = min(ew * 0.33, eh * 0.62); icx = cx - 0.03 * ew * outer; icy = cy + 0.05 * eh
        for k in range(12, 0, -1):                     # gradient: dark at the top, light at the bottom
            t = k / 12
            col = _lab2rgb255([ic[0] * (0.55 + 0.6 * (1 - t)), ic[1], ic[2]])
            oy = icy + ir * 0.3 * (1 - t)
            ld.ellipse([(icx - ir * t) * S, (oy - ir * 1.12 * t) * S, (icx + ir * t) * S, (oy + ir * 1.12 * t) * S], fill=col + (255,))
        ld.ellipse([(icx - ir * 0.42) * S, (icy - ir * 0.5) * S, (icx + ir * 0.42) * S, (icy + ir * 0.42) * S], fill=_lab2rgb255([12, ic[1] * 0.5, ic[2] * 0.5]) + (255,))
        ld.ellipse([(icx - ir * 0.62) * S, (icy - ir * 0.78) * S, (icx - ir * 0.12) * S, (icy - ir * 0.3) * S], fill=(255, 255, 255, 245))
        ld.ellipse([(icx + ir * 0.25) * S, (icy + ir * 0.35) * S, (icx + ir * 0.5) * S, (icy + ir * 0.6) * S], fill=(255, 255, 255, 200))
        clip = Image.new("L", img.size, 0); ImageDraw.Draw(clip).polygon(pts, fill=255)
        layer.putalpha(Image.fromarray(np.minimum(np.asarray(layer.getchannel("A")), np.asarray(clip))))
        img.paste(layer, (0, 0), layer); d = ImageDraw.Draw(img)
        # bold upper lash line, thicker toward the outer corner, with a small flick
        up = pts[:40]
        for i_ in range(len(up) - 1):
            t = i_ / (len(up) - 1); tt = t if outer > 0 else 1 - t
            wdt = max(1, int(S * eh * (0.07 + 0.16 * tt ** 1.5)))
            d.line([up[i_], up[i_ + 1]], fill=line_col, width=wdt)
        oc = up[-1] if outer > 0 else up[0]
        d.line([oc, (oc[0] + outer * ew * 0.16 * S, oc[1] - eh * 0.16 * S)], fill=line_col, width=max(1, int(S * eh * 0.12)))
        lo = pts[40:]
        sel = lo[8:32] if True else lo
        d.line(sel, fill=_lab2rgb255([sk[0] - 40, sk[1] + 6, sk[2] - 2]), width=max(1, int(S * eh * 0.045)))
    # brows: a thin tapered stroke along the drawn one
    hair_l = lab[info["face"] == 0]
    for e, br in zip(info["eyes"], info["brows"]):
        if br is not None:
            ys, xs = np.nonzero(br["m"])
            c = np.polyfit(xs, ys, 2) if xs.max() - xs.min() > 3 else np.array([0, 0, ys.mean()])
            col = np.median(lab[br["m"]], 0)
            xx = np.linspace(xs.min(), xs.max(), 30)
        else:
            ew = e["x1"] - e["x0"]; xx = np.linspace(e["x0"], e["x1"], 30)
            c = np.array([0.0, 0.0, e["y0"] - 0.45 * (e["y1"] - e["y0"])]); col = np.array([sk[0] - 45, sk[1] + 10, sk[2]])
        yy = np.polyval(c, xx)
        bc = _lab2rgb255([min(col[0], sk[0] - 35), col[1], col[2]])
        for i_ in range(len(xx) - 1):
            t = i_ / (len(xx) - 1)
            d.line([(xx[i_] * S, yy[i_] * S), (xx[i_ + 1] * S, yy[i_ + 1] * S)], fill=bc,
                   width=max(1, int(S * (e["y1"] - e["y0"]) * 0.09 * (1 - abs(2 * t - 1) * 0.7))))
    # mouth: a short soft line
    if info["mouth"] is not None:
        mo = info["mouth"]; ys, xs = np.nonzero(mo["m"])
        c = np.polyfit(xs, ys, 2) if xs.max() - xs.min() > 3 else np.array([0, 0, ys.mean()])
        xx = np.linspace(xs.min(), xs.max(), 20); yy = np.polyval(c, xx)
        mc = _lab2rgb255([sk[0] - 35, sk[1] + 22, sk[2] + 4])
        d.line(list(zip(xx * S, yy * S)), fill=mc, width=max(1, int(S * 1.2)))
    img = img.filter(ImageFilter.SMOOTH)
    out = np.asarray(img.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255 if S > 1 else np.asarray(img).astype(np.float32) / 255
    return out, img, info

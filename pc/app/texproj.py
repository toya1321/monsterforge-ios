"""Use the original front picture to (1) find which way the generated model faces and (2) repaint the
camera-facing part of its colour texture at the picture's full resolution (faces get the drawn eyes back).

The generator is pixel-aligned to the front view, so an orthographic fit of the model's silhouette to the
picture's silhouette (scale + offset, refined by IoU) is enough to line them up.
"""
import io
import numpy as np
from PIL import Image
from scipy import ndimage


# ---------------------------------------------------------------- picture
def picture(path, maxside=1024):
    im = Image.open(path)
    im = im.convert("RGBA")
    if max(im.size) > maxside:
        im.thumbnail((maxside, maxside), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255
    rgb, al = a[..., :3], a[..., 3]
    if al.min() < 0.5:
        mask = al > 0.5
    else:  # no transparency: background = colour of the border
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(border, 0)
        mask = np.linalg.norm(rgb - bg, axis=-1) > 0.12
        mask = ndimage.binary_opening(mask, iterations=2)
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.where(sizes > 0.02 * sizes.max())[0])
        mask = keep
    mask = ndimage.binary_fill_holes(mask)
    return rgb, mask


# ---------------------------------------------------------------- model textures
def _image_of(model, prim):
    if prim.material is None or prim.uv is None:
        return None
    mat = model.materials[prim.material]
    t = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
    if not t:
        return None
    src = model.textures[t["index"]].get("source")
    if src is None or model.image_bytes[src] is None:
        return None
    return src


def textures(model):
    out = {}
    for p in model.prims:
        s = _image_of(model, p)
        if s is not None and s not in out:
            out[s] = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
    return out


def sample_colours(model, n=600000, seed=1):
    """surface points with colour + normal"""
    rng = np.random.default_rng(seed)
    tex = textures(model)
    areas = []
    for p in model.prims:
        F = p.idx.reshape(-1, 3); a, b, c = p.pos[F[:, 0]], p.pos[F[:, 1]], p.pos[F[:, 2]]
        areas.append(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2)
    tot = sum(x.sum() for x in areas)
    P, N, C = [], [], []
    for p, ar in zip(model.prims, areas):
        k = int(n * ar.sum() / max(tot, 1e-12))
        if k < 1:
            continue
        F = p.idx.reshape(-1, 3)
        t = rng.choice(len(F), size=k, p=ar / ar.sum())
        u = rng.random(k); v = rng.random(k); f = u + v > 1; u[f] = 1 - u[f]; v[f] = 1 - v[f]
        w = np.stack([1 - u - v, u, v], 1)
        tri = F[t]
        P.append(np.einsum("ki,kij->kj", w, p.pos[tri]))
        fn = np.cross(p.pos[tri[:, 1]] - p.pos[tri[:, 0]], p.pos[tri[:, 2]] - p.pos[tri[:, 0]])
        N.append(fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12))
        s = _image_of(model, p)
        if s is not None:
            uv = np.einsum("ki,kij->kj", w, p.uv[tri].astype(np.float64))
            T = tex[s]; h, wd = T.shape[:2]
            C.append(T[np.clip((uv[:, 1] % 1) * h, 0, h - 1).astype(int), np.clip((uv[:, 0] % 1) * wd, 0, wd - 1).astype(int)])
        elif p.col is not None:
            C.append(np.einsum("ki,kij->kj", w, p.col[tri][:, :, :3]))
        else:
            bc = (model.materials[p.material].get("pbrMetallicRoughness") or {}).get("baseColorFactor", [0.8] * 4) if p.material is not None else [0.8] * 4
            C.append(np.tile(np.array(bc[:3], np.float32), (k, 1)))
    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


# ---------------------------------------------------------------- front-view fitting
def _yaw(P, k):
    a = np.pi / 2 * k; c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return P @ R.T, R


def _render(P, C, lo, cs, shape):
    """orthographic view from +Z: front-most point per pixel"""
    h, w = shape
    i = ((P[:, 0] - lo[0]) / cs).astype(int); j = ((lo[1] - P[:, 1]) / cs).astype(int)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    i, j, z = i[ok], j[ok], P[ok, 2]
    key = j * w + i
    order = np.lexsort((z, key))           # last per key = largest z
    last = np.r_[key[order][1:] != key[order][:-1], True]
    sel = order[last]
    depth = np.full(h * w, -np.inf); depth[key[sel]] = z[sel]
    col = np.zeros((h * w, 3)); have = np.zeros(h * w, bool)
    if C is not None:
        col[key[sel]] = C[ok][sel]
    have[key[sel]] = True
    return depth.reshape(h, w), col.reshape(h, w, 3), have.reshape(h, w)


def fit(P, mask):
    """mesh x,y -> picture pixels. returns (lo, cs) so that pixel = ((x-lo0)/cs, (lo1-y)/cs) and IoU"""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx0, mx1 = P[:, 0].min(), P[:, 0].max(); my0, my1 = P[:, 1].min(), P[:, 1].max()
    cs = (my1 - my0) / max(y1 - y0, 1)            # height decides scale
    cx = (mx0 + mx1) / 2; px = (x0 + x1) / 2
    lo = np.array([cx - px * cs, my1 + y0 * cs])
    small = 4                                      # evaluate on a reduced grid
    ms = mask[::small, ::small]

    def iou_of(ds, dx, dy):
        c2 = cs * ds
        l2 = np.array([cx - (px + dx) * c2, (my1 + my0) / 2 + ((y0 + y1) / 2 + dy) * c2])
        _, _, have = _render(P, None, l2, c2 * small, ms.shape)
        have = ndimage.binary_closing(have, iterations=2)
        return (have & ms).sum() / max((have | ms).sum(), 1), l2, c2
    p_ = [1.0, 0.0, 0.0]
    for _ in range(2):                             # coordinate search: scale, then x, then y
        p_[0] = max((0.96, 0.98, 1.0, 1.02, 1.04), key=lambda v: iou_of(v * p_[0] if _ else v, p_[1], p_[2])[0]) * (p_[0] if _ else 1)
        p_[1] = max((p_[1] - 6, p_[1] - 3, p_[1], p_[1] + 3, p_[1] + 6), key=lambda v: iou_of(p_[0], v, p_[2])[0])
        p_[2] = max((p_[2] - 6, p_[2] - 3, p_[2], p_[2] + 3, p_[2] + 6), key=lambda v: iou_of(p_[0], p_[1], v)[0])
    best = iou_of(*p_)
    return best[1], best[2], best[0]


def _view_err(Q, C, rgb, mask):
    """how badly a rendered view matches a picture (blurred colour, both raw and contrast-normalised)"""
    lo, cs, iou = fit(Q, mask)
    _, col, have = _render(Q, C, lo, cs, mask.shape)
    have = ndimage.binary_closing(have, iterations=2)
    m = have & mask
    if m.sum() < 200:
        return 9.0, iou
    def blur(x):
        return np.stack([ndimage.gaussian_filter(x[..., c] * m, 2) / (ndimage.gaussian_filter(m.astype(float), 2) + 1e-6) for c in range(3)], -1)
    a = blur(col)[m]; b = blur(rgb)[m]
    raw = float(np.mean(np.abs(a - b)))
    an = (a - a.mean(0)) / (a.std(0) + 1e-3); bn = (b - b.mean(0)) / (b.std(0) + 1e-3)
    norm = float(np.mean(np.abs(an - bn)))
    return (raw * 3 + norm * 0.5) * (1.6 - iou), iou


def detect_yaw(model, pics, log=print):
    """pics: {'front': path, 'back': path, 'side': path, 'side2': path}. returns yaw steps that make the model face +Z.
    Every available picture votes (back = front + 180°, sides = ±90°), so a symmetric silhouette cannot fool it."""
    P, N, C = sample_colours(model, 200000)
    data = {k: picture(v, 384) for k, v in pics.items() if v}
    tot = np.zeros(4)
    detail = []
    for k in range(4):
        e_sum = 0.0; parts = []
        for name, (rgb, mask) in data.items():
            if name == "front":
                Q, _ = _yaw(P, k); e, iou = _view_err(Q, C, rgb, mask)
            elif name == "back":
                Q, _ = _yaw(P, k + 2); e, iou = _view_err(Q, C, rgb, mask)
            else:   # side pictures: either side may be shown
                e = min(_view_err(_yaw(P, k + d)[0], C, rgb, mask)[0] for d in (1, 3)); iou = 0
            w = 1.0 if name in ("front", "back") else 0.5
            e_sum += w * e; parts.append(f"{name}:{e:.2f}")
        tot[k] = e_sum; detail.append(parts)
    order = np.argsort(tot); k = int(order[0])
    conf = float(tot[order[1]] / max(tot[order[0]], 1e-9))
    log("向きの判定: " + ", ".join(f"{90 * i}°={tot[i]:.2f}" for i in range(4)) + f" → {90 * k}° (確信度 {conf:.2f})")
    return k, conf


def skin_colour(model, pic_path, head_y, neck_y, log=print):
    """typical skin colour of the face in the front picture (sRGB 0..1)"""
    rgb, mask = picture(pic_path, 1024)
    P, _, _ = sample_colours(model, 150000)
    lo, cs, iou = fit(P, picture(pic_path, 512)[1])
    cs = cs * 512 / max(rgb.shape[:2]) if max(rgb.shape[:2]) > 512 else cs
    H = P[:, 1].max() - P[:, 1].min()
    out = []
    for y in np.linspace(neck_y + 0.15 * (head_y - neck_y), neck_y + 0.55 * (head_y - neck_y), 6):
        j = int((lo[1] - y) / cs); i0 = int((0.0 - lo[0]) / cs); r = int(0.05 * H / cs)
        box = rgb[max(j - r, 0):j + r, max(i0 - r, 0):i0 + r].reshape(-1, 3)
        mb = mask[max(j - r, 0):j + r, max(i0 - r, 0):i0 + r].reshape(-1)
        box = box[mb]
        if len(box):
            mx = box.max(1); mn = box.min(1); sat = (mx - mn) / (mx + 1e-6)
            ok = (box[:, 0] >= box[:, 1] + 0.03) & (box[:, 1] >= box[:, 2] + 0.02) & (mx > 0.55) & (sat > 0.06) & (sat < 0.55)
            out.append(box[ok])
    cands = np.concatenate(out) if out else np.zeros((0, 3))
    if len(cands) < 30:
        log("肌の色が見つからないので標準の肌色を使います")
        return [1.0, 0.85, 0.75]
    c = np.median(cands, 0)
    log(f"肌の色 RGB({int(c[0] * 255)}, {int(c[1] * 255)}, {int(c[2] * 255)})")
    return [float(x) for x in c]


# ---------------------------------------------------------------- texel positions
def _texels(p, tw, th):
    """every texel covered by a UV triangle: (ty, tx, tri index, barycentric (n,3))"""
    F = p.idx.reshape(-1, 3)
    uv = p.uv[F].astype(np.float64) % 1.0 if False else p.uv[F].astype(np.float64)
    X = uv[..., 0] * tw - 0.5; Y = uv[..., 1] * th - 0.5
    x0 = np.floor(X.min(1)).astype(int); x1 = np.ceil(X.max(1)).astype(int)
    y0 = np.floor(Y.min(1)).astype(int); y1 = np.ceil(Y.max(1)).astype(int)
    bw = np.maximum(x1 - x0 + 1, 1); bh = np.maximum(y1 - y0 + 1, 1)
    out = []
    size = np.maximum(bw, bh)
    for S in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        sel = np.where((size <= S) & (size > S // 2 if S > 2 else size <= 2))[0]
        if not len(sel):
            continue
        for chunk in np.array_split(sel, max(1, len(sel) * S * S // 4_000_000 + 1)):
            g = np.arange(S)
            gx = x0[chunk, None, None] + g[None, None, :]
            gy = y0[chunk, None, None] + g[None, :, None]
            gx = np.broadcast_to(gx, (len(chunk), S, S)); gy = np.broadcast_to(gy, (len(chunk), S, S))
            ax, ay = X[chunk, 0][:, None, None], Y[chunk, 0][:, None, None]
            bx, by = X[chunk, 1][:, None, None], Y[chunk, 1][:, None, None]
            cx, cy = X[chunk, 2][:, None, None], Y[chunk, 2][:, None, None]
            d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            d = np.where(np.abs(d) < 1e-12, 1e-12, d)
            l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d
            l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
            l2 = 1 - l0 - l1
            e = -0.02
            inside = (l0 >= e) & (l1 >= e) & (l2 >= e) & (gx >= 0) & (gx < tw) & (gy >= 0) & (gy < th)
            ti, yy, xx = np.nonzero(inside)
            if not len(ti):
                continue
            bary = np.stack([l0[ti, yy, xx], l1[ti, yy, xx], l2[ti, yy, xx]], 1)
            out.append((gy[ti, yy, xx], gx[ti, yy, xx], chunk[ti], np.clip(bary, 0, 1) / np.clip(bary, 0, 1).sum(1, keepdims=True)))
    if not out:
        return None
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


def _score(Q, C, rgb, mask):
    lo, cs, iou = fit(Q, mask)
    _, col, have = _render(Q, C, lo, cs, mask.shape)
    m = have & mask
    if m.sum() < 100:
        return 1e9, iou, lo, cs
    a = col[m]; b = rgb[m]
    a = (a - a.mean(0)) / (a.std(0) + 1e-3); b = (b - b.mean(0)) / (b.std(0) + 1e-3)
    return float(np.mean((a - b) ** 2)) * (1.5 - iou), iou, lo, cs


def project_views(model, views, log=print):
    """views: [(picture path, yaw candidates, weight)] e.g. front (0,), back (2,), side (1, 3).
    The model must already face +Z. Camera-facing texels take the picture colour."""
    Psamp, Nsamp, Csamp = sample_colours(model, 600000)
    plans = []
    for path, cands, wt in views:
        rgb_s, mask_s = picture(path, 512)
        best = None
        for k in cands:
            Q, R = _yaw(Psamp, k)
            sc, iou, lo, cs = _score(Q[::3], Csamp[::3], rgb_s, mask_s)
            if best is None or sc < best[0]:
                best = (sc, iou, k, R)
        sc, iou, k, R = best
        name = path.replace("\\", "/").split("/")[-1]
        if iou < 0.78:
            log(f"{name}: 形が合わないので使いません (一致度 {iou:.2f})")
            continue
        rgb, mask = picture(path, 2048)
        Q = Psamp @ R.T
        lo, cs, iou = fit(Q, mask_s)
        cs_full = cs * 512 / max(rgb.shape[:2]) if max(rgb.shape[:2]) > 512 else cs
        lo = lo.copy()
        dsz = (rgb.shape[0] // 2 + 1, rgb.shape[1] // 2 + 1)
        depth, _, _ = _render(Q, None, lo, cs_full * 2, dsz)
        depth = ndimage.grey_dilation(np.where(np.isfinite(depth), depth, -1e9), size=5)
        plans.append(dict(rgb=rgb, mask=ndimage.binary_erosion(mask, iterations=3), R=R, lo=lo, cs=cs_full, depth=depth, wt=wt))
        log(f"{name}: {90 * k}° から投影 (一致度 {iou:.2f})")
    if not plans:
        return 0
    H = Psamp[:, 1].max() - Psamp[:, 1].min(); eps = 0.012 * H
    done = set()
    for p in model.prims:
        s = _image_of(model, p)
        if s is None or s in done:
            continue
        done.add(s)
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        tx = _texels(p, tw, th)
        if tx is None:
            continue
        ty, txx, tri, bary = tx
        F = p.idx.reshape(-1, 3)
        pos0 = np.einsum("ki,kij->kj", bary, p.pos[F[tri]])
        if p.nrm is not None:
            nrm0 = np.einsum("ki,kij->kj", bary, p.nrm[F[tri]])
        else:
            nrm0 = np.cross(p.pos[F[tri, 1]] - p.pos[F[tri, 0]], p.pos[F[tri, 2]] - p.pos[F[tri, 0]])
        nrm0 /= np.linalg.norm(nrm0, axis=1, keepdims=True) + 1e-12
        acc = np.zeros((len(ty), 3)); wsum = np.zeros(len(ty)); wmax = np.zeros(len(ty))
        for pl in plans:
            pos = pos0 @ pl["R"].T; nrm = nrm0 @ pl["R"].T; rgb = pl["rgb"]
            px = (pos[:, 0] - pl["lo"][0]) / pl["cs"]; py = (pl["lo"][1] - pos[:, 1]) / pl["cs"]
            inb = (px >= 0) & (py >= 0) & (px < rgb.shape[1] - 1) & (py < rgb.shape[0] - 1)
            ii = np.clip(px.astype(int), 0, rgb.shape[1] - 1); jj = np.clip(py.astype(int), 0, rgb.shape[0] - 1)
            dz = pl["depth"][np.clip(jj // 2, 0, pl["depth"].shape[0] - 1), np.clip(ii // 2, 0, pl["depth"].shape[1] - 1)]
            vis = inb & (pos[:, 2] >= dz - eps) & pl["mask"][jj, ii]
            w = np.clip((nrm[:, 2] - 0.25) / 0.45, 0, 1) ** 1.5 * vis * pl["wt"]
            fx = np.clip(px - 0.5, 0, rgb.shape[1] - 1.001); fy = np.clip(py - 0.5, 0, rgb.shape[0] - 1.001)
            x0 = fx.astype(int); y0 = fy.astype(int); ax = (fx - x0)[:, None]; ay = (fy - y0)[:, None]
            pc = (rgb[y0, x0] * (1 - ax) * (1 - ay) + rgb[y0, x0 + 1] * ax * (1 - ay) + rgb[y0 + 1, x0] * (1 - ax) * ay +
                  rgb[y0 + 1, x0 + 1] * ax * ay)
            acc += pc * w[:, None]; wsum += w; wmax = np.maximum(wmax, w)
        A = np.zeros((th, tw, 3)); Ws = np.zeros((th, tw)); Wm = np.zeros((th, tw)); cnt = np.zeros((th, tw))
        np.add.at(A, (ty, txx), acc); np.add.at(Ws, (ty, txx), wsum); np.add.at(Wm, (ty, txx), np.minimum(wmax, 1)); np.add.at(cnt, (ty, txx), 1)
        newc = np.where(Ws[..., None] > 1e-6, A / np.maximum(Ws, 1e-9)[..., None], T)
        Wb = np.where(cnt > 0, Wm / np.maximum(cnt, 1), 0)[..., None]
        T2 = T * (1 - Wb) + newc * Wb
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        log(f"テクスチャ {tw}x{th} に元の絵を焼き込み ({int((Wb[..., 0] > 0.5).sum())} 画素)")
    return len(plans)

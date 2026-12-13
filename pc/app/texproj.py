"""Use the original front picture to (1) find which way the generated model faces and (2) repaint the
camera-facing part of its colour texture at the picture's full resolution (faces get the drawn eyes back).

The generator is pixel-aligned to the front view, so an orthographic fit of the model's silhouette to the
picture's silhouette (scale + offset, refined by IoU) is enough to line them up.
"""
import io
import os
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
    have[key[sel]] = True
    if C is not None:
        # a sparse pixel may only show a far surface through a gap: drop points well behind their neighbours
        dz = ndimage.maximum_filter(np.where(np.isfinite(depth), depth, -1e9).reshape(h, w), size=5).reshape(-1)
        span = (P[:, 2].max() - P[:, 2].min()) if len(P) else 1.0
        good = z[sel] >= dz[key[sel]] - 0.06 * span
        col[key[sel][good]] = C[ok][sel][good]
        have = np.zeros(h * w, bool); have[key[sel][good]] = True
        cimg = col.reshape(h, w, 3); himg = have.reshape(h, w)
        # fill the holes left behind from the nearest kept pixel
        if (~himg).any() and himg.any():
            _, ind = ndimage.distance_transform_edt(~himg, return_indices=True)
            near = np.hypot(*(np.indices(himg.shape) - ind)) < 3
            cimg = np.where(near[..., None], cimg[ind[0], ind[1]], cimg); himg = himg | near
        return depth.reshape(h, w), cimg, himg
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
    A = blur(col); B = blur(rgb)
    a = A[m]; b = B[m]
    raw = float(np.mean(np.abs(a - b)))
    an = (a - a.mean(0)) / (a.std(0) + 1e-3); bn = (b - b.mean(0)) / (b.std(0) + 1e-3)
    norm = float(np.mean(np.abs(an - bn)))
    # the head decides front/back best (face vs back of the hair): extra weight on the top-centre of the drawing
    ys, xs = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max(); cx = np.median(xs); wd = xs.max() - xs.min()
    head = np.zeros_like(m)
    head[y0:int(y0 + 0.3 * (y1 - y0)), max(0, int(cx - 0.18 * wd)):int(cx + 0.18 * wd)] = True
    hm = head & m
    hterm = float(np.mean(np.abs(A[hm] - B[hm]))) if hm.sum() > 50 else raw
    # distinctive colours (a blue orb, an orange sash...) tell left from right: weight by saturation
    def sat(X):
        return X.max(-1) - X.min(-1)
    sw = np.maximum(sat(A), sat(B))[m]
    sterm = float(np.sum(np.abs(a - b).sum(1) * sw) / max(sw.sum(), 1e-6))
    return (raw * 3 + norm * 0.5 + hterm * 4 + sterm * 3) * (1.6 - iou), iou


def detect_yaw(model, pics, log=print, side_facing=None):
    """pics: {'front': path, 'back': path, 'side': path, 'side2': path}.
    returns (yaw steps, mirrored?, confidence) that make the model face +Z and match the drawing.
    Every available picture votes (back = front + 180°, sides = ±90°) and mirrored versions are tried too."""
    P, N, C = sample_colours(model, 500000)
    data = {k: picture(v, 256) for k, v in pics.items() if v}
    # a picture whose outline fits the model badly in every direction says nothing reliable: leave it out
    for name in [n for n in data if n != "front"]:
        rgb, mask = data[name]
        best_iou = max(_view_err(_yaw(P, k)[0], C, rgb, mask)[1] for k in range(4))
        if best_iou < 0.72:
            log(f"向きの判定: {name} の絵は形が合わないので使いません (一致度 {best_iou:.2f})")
            data.pop(name)
    res = []
    for mir in (False, True):
        for k in range(4):
            e_sum = 0.0
            for name, (rgb, mask) in data.items():
                def view(extra):
                    Q, _ = _yaw(P, k + extra)
                    if mir:     # mirror after turning, like load_normalised; for other views turn the mirrored model
                        Q0, _ = _yaw(P, k); Q0 = Q0 * [-1, 1, 1]; Q, _ = _yaw(Q0, extra)
                    return Q
                if name == "front":
                    e, _ = _view_err(view(0), C, rgb, mask)
                elif name == "back":
                    e, _ = _view_err(view(2), C, rgb, mask)
                elif side_facing in ("right", "left"):
                    # a picture facing right shows the creature's right side (= turn by +90°); side2 is the other one
                    d = 1 if (side_facing == "right") == (name == "side") else 3
                    e, _ = _view_err(view(d), C, rgb, mask)
                else:
                    e = min(_view_err(view(d), C, rgb, mask)[0] for d in (1, 3))
                e_sum += (2.0 if name == "front" else 1.0 if (name == "back" or side_facing) else 0.5) * e
            res.append((e_sum, k, mir))
    # 1) which way it faces: best total per turn (either mirroring), compared with the next best turn
    per_k = {k: min(r[0] for r in res if r[1] == k) for k in range(4)}
    ks = sorted(per_k, key=per_k.get); k = ks[0]
    conf_yaw = per_k[ks[1]] / max(per_k[k], 1e-9)
    # 2) mirrored or not: every picture votes twice (silhouette overlap, distinctive colours) at a finer scale
    votes = [0, 0]
    for name, path in pics.items():
        if not path:
            continue
        rgb, mask = picture(path, 512)
        if name == "front":
            ex = 0
        elif name == "back":
            ex = 2
        elif side_facing in ("right", "left"):
            ex = 1 if (side_facing == "right") == (name == "side") else 3
        else:
            continue
        stats = []
        for mir in (False, True):
            Q, _ = _yaw(P, k)
            if mir:
                Q = Q * [-1, 1, 1]
            Q, _ = _yaw(Q, ex)
            lo, cs, iou = fit(Q, mask); _, col, have = _render(Q, C, lo, cs, mask.shape)
            mm = have & mask
            sw = np.maximum(col.max(-1) - col.min(-1), rgb.max(-1) - rgb.min(-1))[mm]
            sd = float((np.abs(col - rgb)[mm].sum(1) * sw).sum() / max(sw.sum(), 1e-6))
            stats.append((iou, sd))
        if abs(stats[0][0] - stats[1][0]) > 0.002:
            votes[int(stats[1][0] > stats[0][0])] += 1
        if abs(stats[0][1] - stats[1][1]) > 0.002:
            votes[int(stats[1][1] < stats[0][1])] += 1
    if votes[0] == votes[1]:          # tie: fall back to the overall score
        mir = min((r for r in res if r[1] == k), key=lambda r: r[0])[2]
    else:
        mir = votes[1] > votes[0]
    # an unsure mirror only matters for lopsided models, and then the local alignment and the clash test
    # keep the painting safe, so only the facing direction has to be sure
    conf = float(conf_yaw)
    log("向きの判定: " + ", ".join(f"{90 * kk}°={per_k[kk]:.2f}" for kk in range(4)) + f" → {90 * k}° (確信度 {conf_yaw:.2f})"
        + f" / 左右反転 {'あり' if mir else 'なし'} (票 {votes[1]}:{votes[0]})")
    return k, mir, conf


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


def _make_plan(Psamp, Csamp, path, R, wt, rgb_s=None, mask_s=None):
    """everything needed to look up a picture colour for a 3D point: fit, local flow, depth and depth edges"""
    if rgb_s is None:
        rgb_s, mask_s = picture(path, 512)
    rgb, mask = picture(path, 2048)
    Q = Psamp @ R.T
    lo, cs, iou = fit(Q, mask_s)
    cs_full = cs * 512 / max(rgb.shape[:2]) if max(rgb.shape[:2]) > 512 else cs
    lo = lo.copy()
    dsz = (rgb.shape[0] // 2 + 1, rgb.shape[1] // 2 + 1)
    depth, _, _ = _render(Q, None, lo, cs_full * 2, dsz)
    d0 = np.where(np.isfinite(depth), depth, np.nan)
    depth = ndimage.grey_dilation(np.where(np.isfinite(depth), depth, -1e9), size=5)
    # where one part passes in front of another (arm over hair, hand over the dress) the picture and the
    # model never line up exactly: those seams are left to the model's own colours
    H = Q[:, 1].max() - Q[:, 1].min()
    dd = depth                                         # hole-filled front-most depth (-1e9 = background)
    fg = dd > -1e8
    jump = np.zeros(dd.shape, bool)
    for ax in (0, 1):
        a = np.diff(dd, axis=ax); both = (fg[1:] & fg[:-1]) if ax == 0 else (fg[:, 1:] & fg[:, :-1])
        e = (np.abs(a) > 0.04 * H) & both
        if ax == 0:
            jump[:-1] |= e; jump[1:] |= e
        else:
            jump[:, :-1] |= e; jump[:, 1:] |= e
    edge = ndimage.binary_dilation(jump, iterations=3)
    _, col_s, have_s = _render(Q, Csamp, lo, cs, mask_s.shape)
    fdx, fdy = flow(col_s, have_s, rgb_s, mask_s)
    return dict(rgb=rgb, mask=ndimage.binary_erosion(mask, iterations=3), R=R, lo=lo, cs=cs_full, depth=depth, wt=wt,
                fdx=fdx, fdy=fdy, fs=mask_s.shape[0] / rgb.shape[0], edge=edge, iou=iou, H=H)


def _lookup(pl, pos, eps=0.012, use_seams=True, use_flow=True):
    """3D points (model space) -> picture pixel coords, visibility, seam flag"""
    p = pos @ pl["R"].T; rgb = pl["rgb"]
    px = (p[:, 0] - pl["lo"][0]) / pl["cs"]; py = (pl["lo"][1] - p[:, 1]) / pl["cs"]
    ii0 = np.clip(px.astype(int), 0, rgb.shape[1] - 1); jj0 = np.clip(py.astype(int), 0, rgb.shape[0] - 1)
    hj = np.clip(jj0 // 2, 0, pl["depth"].shape[0] - 1); hi = np.clip(ii0 // 2, 0, pl["depth"].shape[1] - 1)
    occl = p[:, 2] >= pl["depth"][hj, hi] - eps * pl["H"]
    seam = pl["edge"][hj, hi] if use_seams else np.zeros(len(p), bool)
    fs = pl["fs"]
    cx_, cy_ = px * fs, py * fs
    if use_flow == "rigid" and "rigid" in pl:   # one shift + scale for the whole face: aligned, never distorted
        sc_, mn_, mf_ = pl["rigid"]
        px = mf_[0] + sc_ * (px - mn_[0]); py = mf_[1] + sc_ * (py - mn_[1])
        if "chin" in pl:                        # stretch below the eyes so the drawn chin meets the model's
            ey, k = pl["chin"]
            py = np.where(py > ey, ey + (py - ey) * k, py)
        cx_ = cy_ = None
    elif not use_flow:          # plain projection: keeps the drawing's proportions exactly
        cx_ = cy_ = None
    px = px if cx_ is None else px + ndimage.map_coordinates(pl["fdx"], [cy_, cx_], order=1, mode="nearest") / fs
    py = py if cx_ is None else py + ndimage.map_coordinates(pl["fdy"], [cy_, cx_], order=1, mode="nearest") / fs
    inb = (px >= 0) & (py >= 0) & (px < rgb.shape[1] - 1) & (py < rgb.shape[0] - 1)
    ii = np.clip(px.astype(int), 0, rgb.shape[1] - 1); jj = np.clip(py.astype(int), 0, rgb.shape[0] - 1)
    vis = inb & occl & pl["mask"][jj, ii]
    return px, py, vis, seam


def project_views(model, views, log=print, mode="color"):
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
        plans.append(_make_plan(Psamp, Csamp, path, R, wt, rgb_s, mask_s))
        pl = plans[-1]
        log(f"{name}: {90 * k}° から投影 (一致度 {pl['iou']:.2f}, ずれ補正 平均 {np.hypot(pl['fdx'], pl['fdy'])[mask_s].mean() / (mask_s.shape[0] / 100):.1f}%)")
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
        accr = np.zeros((len(ty), 3)); wsr = np.zeros(len(ty)); wmr = np.zeros(len(ty))     # (clashes included)
        for pl in plans:
            nrm = nrm0 @ pl["R"].T; rgb = pl["rgb"]
            px, py, vis, seam = _lookup(pl, pos0)
            vis = vis & ~seam
            nz = np.clip(nrm[:, 2], 0, 1)
            fx = np.clip(px - 0.5, 0, rgb.shape[1] - 1.001); fy = np.clip(py - 0.5, 0, rgb.shape[0] - 1.001)
            x0 = fx.astype(int); y0 = fy.astype(int); ax = (fx - x0)[:, None]; ay = (fy - y0)[:, None]
            pc = (rgb[y0, x0] * (1 - ax) * (1 - ay) + rgb[y0, x0 + 1] * ax * (1 - ay) + rgb[y0 + 1, x0] * (1 - ax) * ay +
                  rgb[y0 + 1, x0 + 1] * ax * ay)
            # the picture and the model disagree where something covers something else differently
            # (an orb in front of a wing...): skip clearly different materials, keep same-hue recolours (red -> pink hair)
            old = T[ty, txx]
            def hs(X):
                mx = X.max(1); mn = X.min(1); sat = (mx - mn) / (mx + 1e-6)
                r, g, b = X[:, 0], X[:, 1], X[:, 2]
                hue = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)
                return hue, sat
            h1, s1 = hs(pc); h2, s2 = hs(old)
            dh = np.abs(np.angle(np.exp(1j * (h1 - h2))))
            clash = ((s1 > 0.2) & (s2 > 0.2) & (dh > np.radians(55))) | ((s1 > 0.45) & (s2 < 0.12)) | ((s2 > 0.45) & (s1 < 0.12)) \
                | ((s2 < 0.15) & (s1 > 0.25) & (old.max(1) > 0.6))     # a white glove must not catch the hair behind it
            # nearly winner-takes-all between pictures, so a side picture never adds a second eye to the face
            w = (nz ** 8) * vis * pl["wt"] * np.where(clash, 0.0, 1.0)
            facing = np.clip((nz - 0.25) / 0.35, 0, 1) * vis * np.where(clash, 0.0, 1.0)
            acc += pc * w[:, None]; wsum += w; wmax = np.maximum(wmax, facing)
            # (the plain projection, without the shift that pulls the drawing onto the model's own marks: for
            #  marks the model got wrong that shift drags the drawing's eyes into the wrong shape)
            pxr, pyr, visr, seamr = _lookup(pl, pos0, use_flow=False)
            visr = visr & ~seamr
            fxr = np.clip(pxr - 0.5, 0, rgb.shape[1] - 1.001); fyr = np.clip(pyr - 0.5, 0, rgb.shape[0] - 1.001)
            xr0 = fxr.astype(int); yr0 = fyr.astype(int); bx = (fxr - xr0)[:, None]; by = (fyr - yr0)[:, None]
            pcr = (rgb[yr0, xr0] * (1 - bx) * (1 - by) + rgb[yr0, xr0 + 1] * bx * (1 - by) + rgb[yr0 + 1, xr0] * (1 - bx) * by +
                   rgb[yr0 + 1, xr0 + 1] * bx * by)
            wr = (nz ** 8) * visr * pl["wt"]
            accr += pcr * wr[:, None]; wsr += wr; wmr = np.maximum(wmr, np.clip((nz - 0.25) / 0.35, 0, 1) * visr)
        A = np.zeros((th, tw, 3)); Ws = np.zeros((th, tw)); Wm = np.zeros((th, tw)); cnt = np.zeros((th, tw))
        np.add.at(A, (ty, txx), acc); np.add.at(Ws, (ty, txx), wsum); np.add.at(Wm, (ty, txx), np.minimum(wmax, 1)); np.add.at(cnt, (ty, txx), 1)
        newc = np.where(Ws[..., None] > 1e-6, A / np.maximum(Ws, 1e-9)[..., None], T)
        Wb = np.where(cnt > 0, Wm / np.maximum(cnt, 1), 0)[..., None]
        if mode == "color":
            # Colour match only: the generator's own texture stays (it is clean and seamless); every texel is
            # shifted by how its AI colour differs from the drawing where both are reliable. Nothing from the
            # pictures is pasted, so nothing can be pasted in the wrong place (a sleeve on the hair...).
            good = (Wb[..., 0] > 0.85) & (cnt > 0)
            if good.sum() < 500:
                log("色合わせ: 合わせられる場所が少ないのでスキップ"); continue
            from scipy.spatial import cKDTree
            src = T[good]; dst = newc[good]
            rng = np.random.default_rng(0)
            pick = rng.choice(len(src), size=min(80000, len(src)), replace=False)
            tree = cKDTree(src[pick]); delta = (dst - src)[pick]
            flat = T.reshape(-1, 3)
            # a smooth colour lookup table (17^3, trilinear) -> no banding between neighbouring colours
            G = 17
            g = np.linspace(0, 1, G)
            grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            dist, idx = tree.query(grid, k=48)
            d = delta[idx]
            med = np.median(d, 1)
            spread = np.median(np.abs(d - med[:, None, :]), 1).mean(1)
            conf = np.clip(1.3 - spread / 0.25, 0, 1) * np.clip(1.6 - dist.mean(1) / 0.12, 0, 1)
            lut = (med * conf[:, None]).reshape(G, G, G, 3)
            for c_ in range(3):
                lut[..., c_] = ndimage.gaussian_filter(lut[..., c_], 0.8)
            coords = (flat * (G - 1)).T
            corr = np.stack([ndimage.map_coordinates(lut[..., c_], coords, order=1, mode="nearest") for c_ in range(3)], 1)
            T2 = np.clip(flat + corr, 0, 1).reshape(T.shape)
            # the table works by colour alone, so a dark reflection on a ball can be taken for dark hair and
            # turn pink. Where a picture shows the spot and the AI's own colour was closer to the drawing than
            # the corrected one, keep the AI's colour (the correction must never make a spot less like the drawing)
            L0 = _srgb2lab(T.reshape(-1, 3)).reshape(T.shape); L2 = _srgb2lab(T2.reshape(-1, 3)).reshape(T.shape)
            Ln = _srgb2lab(np.clip(newc, 0, 1).reshape(-1, 3)).reshape(T.shape)
            d2 = np.linalg.norm(L2 - Ln, axis=-1); d0 = np.linalg.norm(L0 - Ln, axis=-1)
            # only a real change of hue counts (blue -> pink); brightening grey feathers to white is the point
            h0 = np.arctan2(L0[..., 2], L0[..., 1]); h2 = np.arctan2(L2[..., 2], L2[..., 1])
            dh = np.abs((h2 - h0 + np.pi) % (2 * np.pi) - np.pi)
            chroma = np.minimum(np.hypot(L0[..., 1], L0[..., 2]), np.hypot(L2[..., 1], L2[..., 2]))
            worse = good & (d2 > 25) & (d0 + 8 < d2) & (dh > 1.0) & (chroma > 12)
            worse = ndimage.binary_dilation(worse, iterations=2) & (cnt > 0)
            if worse.any():
                T2[worse] = T[worse]
                log(f"色合わせで絵から離れる {int(worse.sum())} 画素は元の色のままにしました")
            # Colour matching can only recolour what the generator made. Where it drew something else - black
            # blobs for eyes the drawing has as yellow rings with pupils, a smudge for a highlight - matching
            # cannot bring the drawing back. Such spots - patches, clearly seen from the front, where even the
            # matched colour is far from the drawing, not thin edges (a slight misalignment) - take the
            # drawing's own picture.
            if os.environ.get("MF_PATCHFIX", "1") == "1":
                Ar = np.zeros((th, tw, 3)); Wsr = np.zeros((th, tw)); Wmr = np.zeros((th, tw))
                np.add.at(Ar, (ty, txx), accr); np.add.at(Wsr, (ty, txx), wsr); np.add.at(Wmr, (ty, txx), np.minimum(wmr, 1))
                newr = np.where(Wsr[..., None] > 1e-6, Ar / np.maximum(Wsr, 1e-9)[..., None], T)
                Wbr = np.where(cnt > 0, Wmr / np.maximum(cnt, 1), 0)
                Lr = _srgb2lab(np.clip(newr, 0, 1).reshape(-1, 3)).reshape(T.shape)
                L2b = _srgb2lab(np.clip(T2, 0, 1).reshape(-1, 3)).reshape(T.shape)
                dd = np.linalg.norm(L2b - Lr, axis=-1)
                sure = (Wbr > 0.9) & (cnt > 0)
                off = sure & (dd > float(os.environ.get("MF_PATCHDE", "32")))
                off = ndimage.binary_opening(off, iterations=2)
                if os.environ.get("MF_PATCHDBG"):
                    np.savez(os.environ["MF_PATCHDBG"], dd=dd, sure=sure, off=off, newc=newr, T2=T2)
                lab_, n_ = ndimage.label(off)
                if n_:
                    sizes = ndimage.sum(off, lab_, range(1, n_ + 1))
                    lim_hi = 0.08 * max(int(sure.sum()), 1); lim_lo = max(40, 0.004 * int(sure.sum()))
                    keep = np.zeros(n_ + 1, bool)
                    for i_, sz in enumerate(sizes, 1):
                        if lim_lo <= sz <= lim_hi:
                            # (a patch lying wholly where the drawing is seen clearly, not one running off to
                            #  where it is not: that is an outline mismatch)
                            # (and round it the drawing and the model agree: the patch sits on the right spot,
                            #  it is not something drawn in front of something else)
                            ring = ndimage.binary_dilation(lab_ == i_, iterations=4) & ~ndimage.binary_dilation(lab_ == i_, iterations=1) & (cnt > 0)
                            if ring.any() and sure[ring].mean() > 0.8 and np.median(dd[ring]) < 18:
                                keep[i_] = True
                    patch = keep[lab_]
                    if patch.any():
                        patch = ndimage.binary_dilation(patch, iterations=2) & sure
                        a_ = ndimage.gaussian_filter(patch.astype(np.float32), 1.0)[..., None]
                        T2 = T2 * (1 - a_) + np.clip(newr, 0, 1) * a_
                        log(f"色合わせで直せない模様(目など) {int(keep.sum())} か所は元の絵の色にしました({int(patch.sum())} 画素)")
            b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
            model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
            log(f"テクスチャ {tw}x{th} の色を元の絵に合わせました(貼り付けなし)")
            continue
        T2 = T * (1 - Wb) + newc * Wb
        # parts no picture shows (inner hair strands, under the arms...) get the same colour correction as
        # the painted texels of the same AI colour (the generator's red hair -> the drawing's pink hair)
        good = (Wb[..., 0] > 0.85) & (cnt > 0)
        if good.sum() > 500:
            from scipy.spatial import cKDTree
            src = T[good]; dst = newc[good]
            rng = np.random.default_rng(0)
            pick = rng.choice(len(src), size=min(60000, len(src)), replace=False)
            tree = cKDTree(src[pick]); delta = (dst - src)[pick]
            todo = (Wb[..., 0] < 0.85)
            q = T[todo]
            dist, idx = tree.query(q, k=12)
            wgt = np.exp(-dist / 0.06)
            dlt = (delta[idx] * wgt[..., None]).sum(1) / (wgt.sum(1, keepdims=True) + 1e-9)
            close = np.clip(1.5 - dist.mean(1) / 0.08, 0, 1)[:, None]
            T2[todo] = np.clip(T2[todo] + (1 - Wb[todo]) * dlt * close, 0, 1)
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        log(f"テクスチャ {tw}x{th} に元の絵を焼き込み ({int((Wb[..., 0] > 0.5).sum())} 画素)")
    return len(plans)


# ---------------------------------------------------------------- non-rigid alignment
def _gray(x):
    return x[..., 0] * 0.3 + x[..., 1] * 0.55 + x[..., 2] * 0.15


def _warp(img, dx, dy):
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return ndimage.map_coordinates(img, [yy + dy, xx + dx], order=1, mode="nearest")


def flow(A, ma, B, mb, levels=(4, 2, 1), radius=(8, 4, 3), win=(9, 11, 13), log=None):
    """dense displacement (dx, dy) so that picture B at (x+dx, y+dy) shows what render A shows at (x, y).
    coarse-to-fine; each level warps B by the current field and tests every small shift with windowed
    zero-mean normalised cross-correlation (insensitive to the render's colours being off), then
    smooths the winning shifts weighted by how sure they are."""
    h, w = A.shape[:2]
    dx = np.zeros((h, w)); dy = np.zeros((h, w))
    ga = ndimage.gaussian_filter(_gray(A), 1.0); gb = ndimage.gaussian_filter(_gray(B), 1.0)
    for f, r, wn in zip(levels, radius, win):
        hs, ws = h // f, w // f
        a = ndimage.zoom(ga, (hs / h, ws / w), order=1)
        m = ndimage.zoom(ma.astype(float), (hs / h, ws / w), order=1) > 0.5
        b_full = _warp(gb, dx, dy)
        b = ndimage.zoom(b_full, (hs / h, ws / w), order=1)
        U = lambda x: ndimage.uniform_filter(x, wn)
        ma_ = U(a); va = U(a * a) - ma_ ** 2
        best = np.full((hs, ws), -2.0); bx = np.zeros((hs, ws)); by = np.zeros((hs, ws))
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                bs = ndimage.shift(b, (-oy, -ox), order=0, mode="nearest")
                mb_ = U(bs); vb = U(bs * bs) - mb_ ** 2
                cov = U(a * bs) - ma_ * mb_
                ncc = cov / np.sqrt(np.maximum(va * vb, 1e-8))
                upd = ncc > best
                best[upd] = ncc[upd]; bx[upd] = ox; by[upd] = oy
        tex = np.sqrt(np.maximum(va, 0)) > 0.02           # flat areas say nothing
        conf = np.clip(best, 0, 1) ** 2 * m * tex
        sig = max(2.0, 6.0 / f * 2)
        den = ndimage.gaussian_filter(conf, sig) + 1e-6
        sx = ndimage.gaussian_filter(bx * conf, sig) / den
        sy = ndimage.gaussian_filter(by * conf, sig) / den
        # fill unsure regions from far away (very smooth), then add to the field at full resolution
        den2 = ndimage.gaussian_filter(conf, sig * 4) + 1e-6
        sx = np.where(den > 0.05, sx, ndimage.gaussian_filter(bx * conf, sig * 4) / den2)
        sy = np.where(den > 0.05, sy, ndimage.gaussian_filter(by * conf, sig * 4) / den2)
        dx = dx + ndimage.zoom(sx, (h / hs, w / ws), order=1)[:h, :w] * f
        dy = dy + ndimage.zoom(sy, (h / hs, w / ws), order=1)[:h, :w] * f
    if log:
        log(f"絵とのずれ補正: 平均 {np.hypot(dx, dy)[ma].mean():.1f} 画素")
    return dx, dy


# ---------------------------------------------------------------- face decal
def face_decal(model, pic_path, centre, radius, log=print, tex_size=2048, hires_path=None, enhance=None, nose_uv=None, face_uvs=None):
    """The generator's texture atlas gives the face only a few dozen texels, so drawn eyes turn into blocks.
    Cut the camera-facing part of the head out into its own piece whose texture IS the drawing (upscaled),
    mapped through the same fitted + flow-corrected projection: the face keeps every pixel of the picture."""
    from PIL import ImageFilter
    Psamp, Nsamp, Csamp = sample_colours(model, 600000)
    _, R = _yaw(Psamp, 0)
    pl = _make_plan(Psamp, Csamp, pic_path, R, 1.0)
    rgb_full = pl["rgb"]
    centre = np.asarray(centre, float)
    # hair colour of this model: the top of the head
    ht_ = (np.linalg.norm((Psamp - centre)[:, [0, 2]], axis=1) < 0.6 * radius) & (Psamp[:, 1] > centre[1] + 0.6 * radius)
    hair_lab = np.median(_srgb2lab(np.clip(Csamp[ht_], 0, 1)), 0) if ht_.sum() > 30 else None
    hz = (np.linalg.norm((Psamp - centre)[:, :2], axis=1) < 0.45 * radius) & (np.abs(Psamp[:, 2] - centre[2]) < 1.2 * radius)
    face_front = np.percentile(Psamp[hz, 2], 97) if hz.sum() > 20 else centre[2] + radius
    # the model's own chin: below the mouth, where the front of the face steps back to the neck
    chin_y = centre[1] - 1.1 * radius
    col = Psamp[(np.abs(Psamp[:, 0] - centre[0]) < 0.08 * radius) & (Nsamp[:, 2] > 0.2)]
    ys_ = np.arange(centre[1] - 0.75 * radius, centre[1] - 1.3 * radius, -0.03 * radius)   # below the mouth
    zf_ = []
    for y_ in ys_:
        b_ = col[np.abs(col[:, 1] - y_) < 0.03 * radius]
        zf_.append(b_[:, 2].max() if len(b_) else np.nan)
    zf_ = np.array(zf_)
    if np.isfinite(zf_).sum() > 8:
        ok_ = np.isfinite(zf_)
        zf_ = np.interp(np.arange(len(zf_)), np.where(ok_)[0], zf_[ok_])      # fill empty rows
        dz = np.diff(zf_)
        k_ = int(np.argmin(dz))                # biggest step back
        if dz[k_] < -0.04 * radius:
            chin_y = ys_[k_ + 1] - 0.02 * radius
    # where the per-pixel alignment puts the face on average (position and size only)
    fz = np.linalg.norm((Psamp - centre) * [1, 1, 0.7], axis=1) < radius * 0.8
    if fz.sum() > 50:
        ax, ay, _, _ = _lookup(pl, Psamp[fz], use_flow=False)
        bx, by, _, _ = _lookup(pl, Psamp[fz])
        A = np.stack([ax, ay], 1); B = np.stack([bx, by], 1)
        mn, mf = A.mean(0), B.mean(0)
        sc_ = float(np.clip(((A - mn) * (B - mf)).sum() / max(((A - mn) ** 2).sum(), 1e-9), 0.85, 1.15))
        pl["rigid"] = (sc_, mn, mf)
    # where is the chin in the DRAWING? the dark outline below the mouth in the middle of the face.
    cut_y = chin_y
    try:
        # the chin's outline as seen from the front: going down the middle of the face, where the surface
        # turns from facing forward to facing down
        colp = (np.abs(Psamp[:, 0] - centre[0]) < 0.06 * radius)
        edge_y, edge_z = chin_y, None
        for y_ in np.arange(centre[1] - 0.6 * radius, chin_y - 0.01 * radius, -0.02 * radius):
            b_ = colp & (np.abs(Psamp[:, 1] - y_) < 0.02 * radius)
            if b_.sum() < 3:
                continue
            k_ = np.where(b_)[0][np.argmax(Psamp[b_, 2])]
            if Nsamp[k_, 2] < 0.45:
                edge_y, edge_z = y_, Psamp[k_, 2]; break
        zf0 = edge_z if edge_z is not None else np.percentile(Psamp[np.abs(Psamp[:, 1] - chin_y) < 0.03 * radius][:, 2], 95)
        eye = np.array([[centre[0], centre[1] - 0.3 * radius, face_front]])
        chm = np.array([[centre[0], edge_y, zf0]])
        ex_, ey_, _, _ = _lookup(pl, eye, use_flow="rigid")
        cx_m, cy_m, _, _ = _lookup(pl, chm, use_flow="rigid")
        ey_, cy_m, cx_m = float(ey_[0]), float(cy_m[0]), float(cx_m[0])
        g = _gray(pl["rgb"])
        x0_ = int(np.clip(cx_m, 2, g.shape[1] - 3))
        span = cy_m - ey_
        rows = np.arange(int(ey_ + 0.55 * span), int(min(g.shape[0] - 1, ey_ + 1.4 * span)))
        if span > 4 and len(rows) > 3:
            prof = g[rows][:, x0_ - 2:x0_ + 3].mean(1)
            dark = np.where(prof < np.median(prof) - 0.12)[0]   # real lines, not shading
            j_ = int(dark[0]) if len(dark) else -1                # the FIRST line under the mouth = the chin
            if j_ >= 0:
                k = float(np.clip((rows[j_] - ey_) / span, 0.8, 1.35))
                # (measured only: stretching the drawing to it lengthened the face - left as a check)
                pl["_chin_k"] = k
    except Exception:
        pass
    from scipy.spatial import cKDTree
    _ctree = cKDTree(Psamp)
    sel_all = []
    for p in model.prims:
        F = p.idx.reshape(-1, 3)
        if p.uv is None or len(F) == 0:
            sel_all.append(np.zeros(len(F), bool)); continue
        if p.material is not None and model.materials[p.material].get("name") == "tmpl_face":
            # (the template face carries its own picture, matched to its nose, mouth and eyes)
            sel_all.append(np.zeros(len(F), bool)); continue
        c = p.pos[F].mean(1)
        fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        dv = (c - centre) * [1, 1, 0.7]; dv[:, 1] *= np.where(dv[:, 1] < 0, 0.8, 1.0)   # reach down to the chin
        near = np.linalg.norm(dv, axis=1) < radius
        # the head only: nothing in front of the face (a held ball, a hand) and nothing below the chin (chest)
        near &= (c[:, 2] < face_front + 0.15 * radius) & (c[:, 1] > cut_y)
        # nothing high up in the hair: the face ends at the forehead under the fringe
        near &= c[:, 1] < centre[1] + 0.1 * radius
        # generous depth test: eye sockets and mouth sit a little behind the cheeks
        px, py, vis, seam = _lookup(pl, c, eps=0.05, use_seams=False, use_flow="rigid")
        # the inner face takes every forward-ish face: creases at the eyes/nose must not leave slits that show
        # the generator's own (different) eyes through the drawing
        # the face proper (eyes, nose, mouth) sits in the lower part of the head circle
        fcen = centre + np.array([0.0, -0.35 * radius, 0.0])
        inner = np.linalg.norm((c - fcen)[:, :2], axis=1) < radius * 0.62
        # (only the front of the head: the side behind the eyes, toward the ear, is not the face)
        inner &= c[:, 2] > face_front - 0.4 * radius
        # (in the inner face anything seen from the front counts, even folded little flaps facing away)
        # (the underside of the chin faces down: the drawing's chin line would be smeared over it)
        sel = near & ((fn[:, 2] > 0.25) | (inner & (c[:, 1] > fcen[1] - 0.25 * radius))) & vis
        # towards the rim of the head the picture shows what is IN FRONT (hair over the ears): where the
        # drawing's colour there disagrees strongly with the model's own colour, keep the model's
        # only out at the sides of the head (ears), never across the eyes/brows
        # (ears face sideways; the corners of wide-set eyes face forwards and must keep the drawing)
        # outside the inner face (eyes, nose, mouth) the drawing may show things that hang IN FRONT of the
        # model there: hair over the ears, earrings beside the jaw. Where the drawing and the model disagree
        # strongly in colour, the model keeps its own.
        # far out at the side of the head the drawing shows the ear sticking out sideways, which the model has
        # further back: a drawn ear there would land on the temple as a stray line
        sel &= inner | (np.abs(c[:, 0] - centre[0]) < 0.72 * radius) | (fn[:, 2] > 0.75)
        # the drawing is a front view: on surfaces turned well to the side it would be smeared out (an eye
        # stretched over the side of the face). Only surfaces facing the front enough take it.
        sel &= (fn[:, 2] > 0.55) | (np.abs(c[:, 0] - centre[0]) < 0.2 * radius)
        # (but never surfaces turned sideways or down: the folds under the chin and beside the jaw near the
        #  middle line got the drawing's jaw outline stretched over them and showed as black smears from the side)
        side_on = fn[:, 2] < 0.3
        sel &= ~side_on
        blocked = ~(inner | (np.abs(c[:, 0] - centre[0]) < 0.72 * radius) | (fn[:, 2] > 0.75)) | side_on
        rim = sel & ~inner & (np.abs(c[:, 0] - centre[0]) > 0.55 * radius)   # the sides (ears, earrings)
        if rim.any():
            ix = np.clip(np.round(py[rim]).astype(int), 0, rgb_full.shape[0] - 1)
            jx = np.clip(np.round(px[rim]).astype(int), 0, rgb_full.shape[1] - 1)
            pc = rgb_full[ix, jx]
            _, nn = _ctree.query(c[rim]); bc = Csamp[nn]
            de = np.linalg.norm(_srgb2lab(np.clip(pc, 0, 1)) - _srgb2lab(np.clip(bc, 0, 1)), axis=1)
            r_idx = np.where(rim)[0]; sel[r_idx[de > 28]] = False
            blocked[r_idx[de > 28]] = True
        # where the MODEL has hair (a lock of the fringe), the drawing behind it - an eye, the tiara, the
        # forehead - must not be painted onto that lock: the lock keeps its hair colour
        if hair_lab is not None and sel.any():
            si = np.where(sel)[0]
            ix = np.clip(np.round(py[si]).astype(int), 0, rgb_full.shape[0] - 1)
            jx = np.clip(np.round(px[si]).astype(int), 0, rgb_full.shape[1] - 1)
            pl_ = _srgb2lab(np.clip(rgb_full[ix, jx], 0, 1))
            _, nn = _ctree.query(c[si]); bl_ = _srgb2lab(np.clip(Csamp[nn], 0, 1))
            # (shaded hair is darker or lighter but keeps its hue: compare colour, not brightness)
            # (inside the face proper - eyes, nose, mouth - only a clear match counts: red blush or a pink eye
            #  corner of the generator's own face must not punch holes into the drawing)
            base_hair = (np.linalg.norm(bl_ - hair_lab, axis=1) < 22) | \
                (~inner[si] & (np.linalg.norm(bl_[:, 1:] - hair_lab[1:], axis=1) < 16) & (np.abs(bl_[:, 0] - hair_lab[0]) < 30))
            pic_hair = np.linalg.norm(pl_ - hair_lab, axis=1) < 30
            # (hair that is hair in both keeps the model's own strands too: mixing the drawn strands with the
            #  model's leaves jagged patches; the drawing is for the face itself)
            sel[si[base_hair]] = False
            # (a single hair-coloured face alone in the face is the generator's lip or eye corner, not a lock:
            #  the hole filling below may give it back to the drawing; real locks are many faces together)
            n_lock = int((base_hair & ~pic_hair).sum())
            if n_lock:
                log(f"前髪など髪の部分に顔の絵が貼られないようにしました({n_lock} 面)")
        # single faces left out in the middle of the face (a tiny fold under the lip...) would show the
        # generator's own colour as a speck: a face whose neighbours are all in the drawing joins it
        if sel.any():
            try:
                vid = p.idx.reshape(-1, 3)
                ext = (p.pos.max(0) - p.pos.min(0)).max()
                _, weld = np.unique(np.round(p.pos / (ext * 1e-5)).astype(np.int64), axis=0, return_inverse=True)
                Fw = weld.reshape(-1)[vid]
                for _ in range(2):
                    e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
                    key = e[:, 0] * (Fw.max() + 1) + e[:, 1]
                    fid = np.tile(np.arange(len(Fw)), 3)
                    order = np.argsort(key); ks = key[order]; fs_ = fid[order]
                    same = ks[1:] == ks[:-1]
                    a_, b_ = fs_[:-1][same], fs_[1:][same]
                    cnt = np.zeros(len(Fw)); tot = np.zeros(len(Fw))
                    np.add.at(tot, a_, 1); np.add.at(tot, b_, 1)
                    np.add.at(cnt, a_, sel[b_]); np.add.at(cnt, b_, sel[a_])
                    fill = ~sel & ~blocked & (tot >= 2) & (cnt >= tot) & near & vis
                    if not fill.any():
                        break
                    sel = sel | fill
            except Exception:
                pass
        sel_all.append(sel)
    n = int(sum(x.sum() for x in sel_all))
    if n < 50:
        log("顔の高精細化: 顔が見つからないのでスキップ")
        return False
    # where is the drawn nose on the model? (so the model's nose can be put exactly under it)
    model._nose_tip = None
    if nose_uv is not None:
        try:
            npx = np.array([nose_uv[0] * rgb_full.shape[1], nose_uv[1] * rgb_full.shape[0]])
            best = None
            for p, sel in zip(model.prims, sel_all):
                if not sel.any():
                    continue
                v = np.unique(p.idx.reshape(-1, 3)[sel])
                px, py, _, _ = _lookup(pl, p.pos[v], use_flow="rigid")
                d = np.hypot(px - npx[0], py - npx[1])
                # the front-most of the points that land on the drawn nose
                close = d < max(1.5, d.min() + 1.0)
                k = v[close][np.argmax(p.pos[v[close], 2])]
                if best is None or d.min() < best[0]:
                    best = (d.min(), p.pos[k].copy())
            span = 0.06 * rgb_full.shape[0]
            if best is not None and best[0] < span:
                model._nose_tip = best[1]
        except Exception:
            model._nose_tip = None
    # the drawn eyes on the model (for shaping the face like a game character's)
    model._face_marks = None
    if face_uvs:
        try:
            marks = {}
            for nm_, uv_ in face_uvs.items():
                tp_ = np.array([uv_[0] * rgb_full.shape[1], uv_[1] * rgb_full.shape[0]])
                best = None
                for p, sel in zip(model.prims, sel_all):
                    if not sel.any():
                        continue
                    v = np.unique(p.idx.reshape(-1, 3)[sel])
                    px, py, _, _ = _lookup(pl, p.pos[v], use_flow="rigid")
                    d = np.hypot(px - tp_[0], py - tp_[1])
                    if best is None or d.min() < best[0]:
                        best = (d.min(), p.pos[v[np.argmin(d)]].copy())
                if best is not None and best[0] < 0.08 * rgb_full.shape[0]:
                    marks[nm_] = best[1]
            if "eye_L" in marks and "eye_R" in marks:
                marks["chin_y"] = float(chin_y)
                model._face_marks = marks
        except Exception:
            model._face_marks = None
    # picture region the face covers
    pts = []
    for p, sel in zip(model.prims, sel_all):
        if sel.any():
            v = np.unique(p.idx.reshape(-1, 3)[sel])
            px, py, _, _ = _lookup(pl, p.pos[v], use_flow="rigid"); pts.append(np.stack([px, py], 1))
    pts = np.concatenate(pts)
    x0, y0 = np.floor(pts.min(0)) - 4; x1, y1 = np.ceil(pts.max(0)) + 4
    x0 = max(0, x0); y0 = max(0, y0); x1 = min(rgb_full.shape[1], x1); y1 = min(rgb_full.shape[0], y1)
    crop = rgb_full[int(y0):int(y1), int(x0):int(x1)]
    model._decal_crop = (float(x0), float(y0), float(x1), float(y1), rgb_full.shape[1], rgb_full.shape[0])
    cm = picture(pic_path, 2048)[1][int(y0):int(y1), int(x0):int(x1)]
    hi = None
    if hires_path:
        try:   # the same picture enlarged by an AI upscaler: same framing, k times the pixels
            him = Image.open(hires_path).convert("RGB"); k = him.size[0] / rgb_full.shape[1]
            hi = np.asarray(him.crop((int(x0 * k), int(y0 * k), int(x1 * k), int(y1 * k)))).astype(np.float32) / 255
        except Exception:
            hi = None
    if hi is not None:
        cmh = np.asarray(Image.fromarray(cm.astype(np.uint8) * 255).resize((hi.shape[1], hi.shape[0]), Image.NEAREST)) > 127
        crop, cm = hi, cmh
    if (~cm).any() and cm.any():          # no background colour may bleed in at the edges
        _, ind = ndimage.distance_transform_edt(~cm, return_indices=True)
        crop = crop[ind[0], ind[1]]
    img = Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8))
    side = int(min(tex_size, max(512, (1 if hi is not None else 4) * max(img.size))))
    img = img.resize((side, side), Image.LANCZOS)
    if hi is None:
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
    model._face_enhanced = False
    if enhance is not None:
        try:
            e = enhance(img)
            if e is not None:
                img = e.convert("RGB").resize((side, side), Image.LANCZOS); model._face_enhanced = True
        except Exception as ex:
            log(f"アニメ顔の描き直しはスキップ: {ex}")
    b = io.BytesIO(); img.save(b, "PNG")
    model.image_bytes.append(b.getvalue()); model.images.append({"mimeType": "image/png"})
    tex = {"source": len(model.images) - 1}
    if model.samplers:
        tex["sampler"] = 0
    model.textures.append(tex)
    model.materials.append({"name": "mf_face", "doubleSided": True,
                            "pbrMetallicRoughness": {"baseColorTexture": {"index": len(model.textures) - 1},
                                                     "metallicFactor": 0.0, "roughnessFactor": 0.75}})
    mi = len(model.materials) - 1
    from . import glb as _g
    new = []
    for p, sel in zip(list(model.prims), sel_all):
        if not sel.any():
            continue
        F = p.idx.reshape(-1, 3)
        Fs = F[sel]; v, inv = np.unique(Fs, return_inverse=True)
        q = _g.Prim(); q.pos = p.pos[v].copy(); q.nrm = None if p.nrm is None else p.nrm[v].copy()
        px, py, _, _ = _lookup(pl, q.pos, use_flow="rigid")
        q.uv = np.stack([(px - x0) / (x1 - x0), (py - y0) / (y1 - y0)], 1).astype(np.float32)
        q.idx = inv.reshape(-1).astype(np.uint32); q.material = mi
        new.append(q)
        p.idx = F[~sel].reshape(-1).astype(np.uint32)
    model.prims += new
    # under the chin the model keeps its own (often grey, shadowy) colour: give it the face's skin, a shade darker
    try:
        cz = (np.linalg.norm((Psamp - (centre + np.array([0, -0.35 * radius, 0])))[:, :2], axis=1) < 0.4 * radius) & (Nsamp[:, 2] > 0.6)
        if hair_lab is not None:
            cz &= np.linalg.norm(_srgb2lab(np.clip(Csamp, 0, 1)) - hair_lab, axis=1) > 25
        if cz.sum() > 30:
            skin_rgb = np.median(Csamp[cz], 0) * 0.9

            def under_chin(X, fnr):
                return (X[:, 1] < chin_y + 0.12 * radius) & (X[:, 1] > chin_y - 0.35 * radius) & \
                    (np.abs(X[:, 0] - centre[0]) < 0.55 * radius) & (fnr[:, 1] < -0.3) & (X[:, 2] > centre[2] - 0.2 * radius)
            paint_region(model, under_chin, skin_rgb, avoid_lab=hair_lab)
    except Exception:
        pass
    log(f"顔を高精細化しました({n} 面、元の絵 {int(x1 - x0)}x{int(y1 - y0)} 画素 → テクスチャ {side}x{side}"
        f"{'、AI拡大あり' if hi is not None else ''})")
    return True


# ---------------------------------------------------------------- anime / toon look
def _srgb2lab(c):
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _lab2srgb(lab):
    fy = (lab[..., 0] + 16) / 116; fx = fy + lab[..., 1] / 500; fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1.0, 1.089])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = np.clip(xyz @ M.T, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _kmeans(X, k, iters=14, seed=0):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                       # k-means++ seeding
        d = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d / max(d.sum(), 1e-12))])
    C = np.array(C)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            sel = X[lab == j]
            if len(sel):
                C[j] = sel.mean(0)
    return C


def kuwahara(rgb, r=3):
    """edge-preserving flattening: each pixel takes the mean of whichever of its 4 neighbouring squares is
    the most uniform -> paper grain and pencil hatching vanish, edges stay sharp"""
    n = r + 1
    mean = np.stack([ndimage.uniform_filter(rgb[..., c], n) for c in range(3)], -1)
    sq = ndimage.uniform_filter((rgb ** 2).sum(-1), n) - (mean ** 2).sum(-1)
    best = None; out = None
    for dy in (-r // 2, r // 2 + (r % 2)):
        for dx in (-r // 2, r // 2 + (r % 2)):
            v = np.roll(sq, (dy, dx), (0, 1)); m = np.roll(mean, (dy, dx), (0, 1))
            if best is None:
                best, out = v, m.copy()
            else:
                upd = v < best; best = np.where(upd, v, best); out[upd] = m[upd]
    return out


def toonify(rgb, valid=None, k=18, lines=True, merge=9.0, flat_r=4, skin=False):
    """Turn a painted texture into anime-game colours: every colour family becomes one flat tone (the lit
    side of it - baked pencil shadows and paper grain disappear, the 3D lighting / toon shader makes the
    shadows instead), small speckles are voted away, and dark line art (eye outlines, lashes, brows, mouth)
    stays crisp. rgb: (h,w,3) 0..1, valid: texels that belong to the model."""
    h, w = rgb.shape[:2]
    if valid is None:
        valid = np.ones((h, w), bool)
    flatimg = kuwahara(kuwahara(rgb.astype(np.float64), flat_r), 2)
    lab0 = _srgb2lab(rgb.astype(np.float64))        # original: for the line art
    lab = _srgb2lab(flatimg)
    feat = lab * np.array([0.6, 1.0, 1.0])      # colour families: hue/chroma matter more than lightness
    idx = np.flatnonzero(valid.ravel())
    if len(idx) < 100:
        return rgb
    rng = np.random.default_rng(1)
    samp = feat.reshape(-1, 3)[rng.choice(idx, size=min(40000, len(idx)), replace=False)]
    C = _kmeans(samp, k)
    F = feat.reshape(-1, 3)
    labels = np.zeros(h * w, np.int32); best = np.full(h * w, np.inf)
    for j in range(k):                           # memory-friendly nearest centre
        d = ((F - C[j]) ** 2).sum(1); upd = d < best; best[upd] = d[upd]; labels[upd] = j
    labels = labels.reshape(h, w)
    # merge colour families that differ only by shading (skin and skin-in-shadow become one skin)
    cnt = np.bincount(labels[valid].ravel(), minlength=k).astype(float)
    cen = np.array([lab[labels == j].mean(0) if cnt[j] else C[j] / np.array([0.6, 1, 1]) for j in range(k)])
    parent = list(range(k))
    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    while True:
        roots = sorted({root(j) for j in range(k) if cnt[j] > 0})
        best = None
        for i_, a in enumerate(roots):
            for b in roots[i_ + 1:]:
                chroma = min(np.hypot(*cen[a][1:]), np.hypot(*cen[b][1:]))
                wl = 0.3 if chroma > 8 else 0.9       # whites / greys are told apart by lightness
                d = np.sqrt((((cen[a] - cen[b]) * [wl, 1, 1]) ** 2).sum())
                if best is None or d < best[0]:
                    best = (d, a, b)
        if best is None or best[0] > merge or len(roots) <= 6:
            break
        _, a, b = best
        cen[a] = (cen[a] * cnt[a] + cen[b] * cnt[b]) / (cnt[a] + cnt[b]); cnt[a] += cnt[b]; cnt[b] = 0; parent[b] = a
    labels = np.vectorize(root)(np.arange(k))[labels]
    if skin:
        # a face: every shade of skin becomes ONE skin tone (anime faces are flat), eyes/lips/brows stay
        rts = [j for j in range(k) if cnt[j] > 0]
        sk = [j for j in rts if 2 < cen[j][1] < 32 and 4 < cen[j][2] < 38 and cen[j][0] > 55]
        if sk:
            s0 = max(sk, key=lambda j: cnt[j])
            for j in rts:
                if j != s0 and np.hypot(cen[j][1] - cen[s0][1], cen[j][2] - cen[s0][2]) < 11 and abs(cen[j][0] - cen[s0][0]) < 22:
                    labels[labels == j] = s0
    # majority vote removes pencil grain and single-texel noise, then tiny islands melt into their surroundings
    ks = sorted(set(np.unique(labels[valid]).tolist()))
    for win in (5, 5):
        votes = np.stack([ndimage.uniform_filter((labels == j).astype(np.float32) * valid, win) for j in ks])
        labels = np.array(ks)[np.argmax(votes, 0)]
    keep = np.zeros((h, w), bool)
    for j in ks:
        cc, n = ndimage.label((labels == j) & valid)
        if n:
            sz = ndimage.sum(np.ones_like(cc), cc, range(1, n + 1))
            keep |= np.isin(cc, 1 + np.where(sz >= max(20, h * w * 0.00003))[0])
    if (~keep & valid).any() and keep.any():
        _, ind = ndimage.distance_transform_edt(~keep, return_indices=True)
        labels = np.where(keep, labels, labels[ind[0], ind[1]])
    # flat colour of each family: its lit side
    flat = np.zeros((k, 3))
    for j in range(k):
        m = (labels == j) & valid
        if m.sum() < 5:
            flat[j] = _lab2srgb(C[j] / np.array([0.6, 1.0, 1.0])); continue
        v = lab[m]
        flat[j] = _lab2srgb(np.array([np.percentile(v[:, 0], 60), np.median(v[:, 1]) * 1.08, np.median(v[:, 2]) * 1.08]))
    out = flat[labels]
    if lines:
        # line art: clearly darker than what surrounds it -> a sharp dark stroke in the local hue
        L = lab0[..., 0]
        local = ndimage.maximum_filter(ndimage.uniform_filter(L, 5), 7)
        ln = valid & (L < local - 22) & (L < 55)
        ln = ndimage.binary_opening(ln, structure=np.ones((2, 2))) | (valid & (L < 25))
        dark = _lab2srgb(np.stack([np.clip(L * 0.65, 5, 35), lab0[..., 1] * 0.7, lab0[..., 2] * 0.7], -1))
        out = np.where(ln[..., None], dark, out)
    # soften only the stair-steps of the boundaries (1 texel), keep the regions flat
    soft = np.stack([ndimage.gaussian_filter(out[..., c], 0.7) for c in range(3)], -1)
    out = np.where(valid[..., None], soft, rgb)
    return out.astype(np.float32)


def covered_texels(model, image_index, shape):
    """which texels of an image are used by any triangle (atlas islands)"""
    th, tw = shape
    m = np.zeros((th, tw), bool)
    for p in model.prims:
        if _image_of(model, p) != image_index:
            continue
        tx = _texels(p, tw, th)
        if tx is not None:
            m[tx[0], tx[1]] = True
    return ndimage.binary_dilation(m, iterations=2)


def toonify_model(model, log=print, only=None, face=False):
    if not face:          # the generator's own texture is already clean: toon = matte material + toon shading
        strip_pbr(model)
        return
    """toon colours for every colour texture (or only the given image indices)"""
    done = set()
    for p in model.prims:
        s = _image_of(model, p)
        if s is None or s in done or (only is not None and s not in only):
            continue
        done.add(s)
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        valid = covered_texels(model, s, T.shape[:2])
        T2 = toonify(T, valid, k=28 if face else 26, merge=9.0, flat_r=max(3, T.shape[0] // 280) if face else 4, skin=face)
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
    strip_pbr(model)
    log(f"アニメ調の色に変換しました(テクスチャ {len(done)} 枚)")


def strip_pbr(model):
    """toon shading wants matte colour only: drop the generator's bump / metal / AO maps"""
    for mat in model.materials:
        pb = mat.setdefault("pbrMetallicRoughness", {})
        pb.pop("metallicRoughnessTexture", None); pb["metallicFactor"] = 0.0; pb["roughnessFactor"] = 1.0
        mat.pop("normalTexture", None); mat.pop("occlusionTexture", None)



def lineart(img):
    """white-on-black line drawing of a picture (for the anime-lineart ControlNet)"""
    a = np.asarray(img.convert("RGB")).astype(np.float64) / 255
    L = _srgb2lab(a)[..., 0]
    local = ndimage.maximum_filter(ndimage.uniform_filter(L, 5), 9)
    ln = np.clip((local - L - 10) / 25, 0, 1)
    ln = ndimage.gaussian_filter(ln, 0.8)
    return Image.fromarray((np.clip(ln * 1.4, 0, 1) * 255).astype(np.uint8)).convert("RGB")


def clean_skin(model, skin_srgb, hair_srgb, log=print, frac=0.62, head=None):
    """stray hair-coloured specks and streaks on bare skin (chest, ears...): the generator paints them where
    hair hangs nearby. A hair-coloured texel whose surroundings on the body are mostly skin becomes skin
    (the local skin colour, so the shading stays). Real hair - big connected masses - is never touched."""
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    hair = _srgb2lab(np.clip(np.asarray(hair_srgb, float)[None], 0, 1))[0]
    if np.linalg.norm(skin - hair) < 25:
        return 0
    allP = model.all_pos; H = allP[:, 1].max() - allP[:, 1].min()
    cs = 0.008 * H; lo = allP.min(0) - cs; n = np.ceil((allP.max(0) - lo) / cs).astype(int) + 2
    changed = 0
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") != "mf_face"]
        if not prims:
            continue
        img = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = img.shape[:2]
        Ys, Xs, Ps = [], [], []
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            Ps.append(np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])); Ys.append(ty); Xs.append(tx)
        if not Ps:
            continue
        ty = np.concatenate(Ys); tx = np.concatenate(Xs); X = np.concatenate(Ps)
        col = img[ty, tx]; lab = _srgb2lab(col)
        ds = np.linalg.norm(lab - skin, axis=1); dh = np.linalg.norm(lab - hair, axis=1)
        is_skin = (ds < 22) & (ds < dh); is_hair = (dh < 30) & (dh < ds * 0.8)
        ij = np.clip(((X - lo) / cs).astype(int), 0, n - 1)
        S = np.zeros(n, np.float32); Hh = np.zeros(n, np.float32)
        np.add.at(S, (ij[is_skin, 0], ij[is_skin, 1], ij[is_skin, 2]), 1)
        np.add.at(Hh, (ij[is_hair, 0], ij[is_hair, 1], ij[is_hair, 2]), 1)
        sc = np.zeros(n + [3], np.float32) if False else np.zeros(tuple(n) + (3,), np.float32)
        for k in range(3):
            np.add.at(sc[..., k], (ij[is_skin, 0], ij[is_skin, 1], ij[is_skin, 2]), col[is_skin, k])
        from scipy import ndimage
        Sb = ndimage.uniform_filter(S, 5); Hb = ndimage.uniform_filter(Hh, 5)
        scb = np.stack([ndimage.uniform_filter(sc[..., k], 5) for k in range(3)], -1)
        cell = (ij[:, 0], ij[:, 1], ij[:, 2])
        fs = Sb[cell] / np.maximum(Sb[cell] + Hb[cell], 1e-6)
        fix = is_hair & (fs > frac) & (Sb[cell] > 0)
        if head is not None:
            # the top of the head: the scalp under the hair is skin-coloured in the generator's texture, so
            # the hair lying on it would look like specks on skin - it is the hair itself, never touched
            hc, hr_ = np.asarray(head[0], float), float(head[1])
            fix &= ~((np.linalg.norm(X - hc, axis=1) < 1.4 * hr_) & (X[:, 1] > hc[1] + 0.05 * hr_))
        # also the soft fringe of such a speck (between hair and skin colour)
        if not fix.any():
            continue
        newc = scb[cell][fix] / np.maximum(Sb[cell][fix, None], 1e-6)
        img[ty[fix], tx[fix]] = np.clip(newc, 0, 1)
        # widen by one texel so no hair-coloured rim stays
        m = np.zeros((th, tw), bool); m[ty[fix], tx[fix]] = True
        ring = ndimage.binary_dilation(m, iterations=2) & ~m
        if ring.any():
            blur = ndimage.uniform_filter(img, (5, 5, 1))
            img[ring] = 0.5 * img[ring] + 0.5 * blur[ring]
        buf = io.BytesIO(); Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
        model.image_bytes[s] = buf.getvalue(); changed += int(fix.sum())
    if changed:
        log(f"肌に付いた髪の色を肌色に直しました({changed} 画素)")
    return changed


def match_score(model, pics, side_facing=None):
    """how well a generated model agrees with the drawings: the outline and colours in every view, at the
    turn that fits best (lower = better). Used to pick the best of several generations."""
    P, N, C = sample_colours(model, 200000)
    data = {k: picture(v, 320) for k, v in pics.items() if v}
    best = None
    for k in (0, 2):              # the generator outputs the model facing the front picture (or, rarely, reversed)
        tot = 0.0; wsum = 0.0; ious = {}
        for name, (rgb, mask) in data.items():
            if name == "front":
                ex, w = 0, 2.0
            elif name == "back":
                ex, w = 2, 1.0
            elif side_facing in ("right", "left"):
                ex, w = (1 if (side_facing == "right") == (name == "side") else 3), 1.0
            else:
                continue
            Q, _ = _yaw(P, k + ex)
            e, iou = _view_err(Q, C, rgb, mask)
            tot += w * e; wsum += w; ious[name] = iou
        if wsum and (best is None or tot / wsum < best[0]):
            best = (tot / wsum, k, ious)
    return best


def part_colour_transfer(model, inside, pic_path, log=print, name="部品", circle=None, avoid_srgb=None):
    """Give one part (e.g. a held orb) the colours the drawing gives it: the part's texels keep their own
    light and shade but their colour statistics (Lab mean / spread) are moved to those of the same part in
    the front picture. inside(points, face_normals) -> bool mask selects the part's surface in 3-D.
    circle=(centre, radius): read the drawing's colour inside this sphere's outline (away from its rim)."""
    Psamp, Nsamp, Csamp = sample_colours(model, 300000)
    rgb, mask = picture(pic_path, 512)
    Q, R = _yaw(Psamp, 0)
    lo, cs, iou = fit(Q, mask)
    if iou < 0.6:
        return 0
    if circle is not None:
        c0, r0 = circle
        cx, cy = (c0[0] - lo[0]) / cs, (lo[1] - c0[1]) / cs; rr = r0 / cs
        # the drawn ball is near, not exactly at, the projected spot: find its outline (strongest edge circle)
        g = _gray(rgb)
        gm = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
        ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        best = (-1, cx, cy, rr)
        for sr in (0.85, 1.0, 1.15):
            for dy in np.arange(-rr, rr + 0.1, max(1.0, rr / 8)):
                for dx in np.arange(-rr, rr + 0.1, max(1.0, rr / 8)):
                    xs_ = np.clip((cx + dx + sr * rr * np.cos(ang)).astype(int), 0, g.shape[1] - 1)
                    ys_ = np.clip((cy + dy + sr * rr * np.sin(ang)).astype(int), 0, g.shape[0] - 1)
                    v = gm[ys_, xs_].mean()
                    if v > best[0]:
                        best = (v, cx + dx, cy + dy, sr * rr)
        _, cx, cy, rr = best
        yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
        reg = (np.hypot(xx - cx, yy - cy) < 0.65 * rr) & mask
        tgt = _srgb2lab(rgb[reg]) if reg.sum() > 20 else None
    else:
        tgt = None
    if tgt is None:
        return 0
    med = np.median(tgt, 0)
    keep = np.linalg.norm(tgt[:, 1:] - med[1:], axis=1) < 18
    if keep.sum() > 20:
        tgt = tgt[keep]
    mu_t, sd_t = tgt.mean(0), tgt.std(0) + 1e-3
    changed = 0
    from scipy import ndimage as _nd
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None]
        img = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = img.shape[:2]
        allm = np.zeros((th, tw), bool)
        stats = []
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            m = inside(X, fn[tri])
            if m.sum() < 10:
                continue
            allm[ty[m], tx[m]] = True
        if not allm.any():
            continue
        # also the texels at the edges of those patches (seams would keep the old colour as thin lines)
        grown = _nd.binary_dilation(allm, iterations=1)
        if avoid_srgb is not None:
            # fingers resting on the part (a hand holding the ball) keep their skin colour
            av = _srgb2lab(np.clip(np.asarray(avoid_srgb, float)[None], 0, 1))[0]
            if np.linalg.norm(av - med) > 30:
                Lc = _srgb2lab(img)
                skinlike = np.linalg.norm(Lc - av, axis=-1) < 22
                skinlike = _nd.binary_dilation(skinlike, iterations=1)
                allm &= ~skinlike; grown &= ~skinlike
                if not allm.any():
                    continue
        L = _srgb2lab(img[allm])
        mu_s, sd_s = L.mean(0), L.std(0) + 1e-3
        ratio = np.clip(sd_t / sd_s, 0.5, 1.0); ratio[1:] = np.minimum(ratio[1:], 0.2)   # one clean colour, own shading
        Lg = _srgb2lab(img[grown])
        img[grown] = np.clip(_lab2srgb((Lg - mu_s) * ratio + mu_t), 0, 1)
        changed += int(grown.sum())
        b = io.BytesIO(); Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue()
    if changed:
        log(f"{name}の色を元の絵に合わせました({changed} 画素)")
    return changed



def paint_region(model, inside, rgb, avoid_lab=None, keep_shading=0.35):
    """flat-colour the texels of a region (inside(points, face normals) -> mask), keeping a little of their
    own light and shade; texels close to avoid_lab (e.g. hair) are left alone"""
    target = _srgb2lab(np.clip(np.asarray(rgb, float)[None], 0, 1))[0]
    n = 0
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") != "mf_face"]
        img = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = img.shape[:2]
        m_all = np.zeros((th, tw), bool)
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            m = inside(X, fn[tri])
            if avoid_lab is not None and m.any():
                L = _srgb2lab(img[ty[m], tx[m]])
                mi = np.where(m)[0]; m[mi[np.linalg.norm(L - avoid_lab, axis=1) < 22]] = False
            m_all[ty[m], tx[m]] = True
        if not m_all.any():
            continue
        L = _srgb2lab(img[m_all])
        L2 = target + keep_shading * (L - L.mean(0)) * np.array([1, 0.3, 0.3])
        img[m_all] = np.clip(_lab2srgb(L2), 0, 1)
        n += int(m_all.sum())
        b = io.BytesIO(); Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue()
    return n


def hair_fix(model, views, centre, radius, hair_srgb, skin_srgb, log=print):
    """Patches on the head that are not hair although the drawing shows hair there (a pale, feather-like lump
    the generator puts on the back of the head, light specks in the fringe) become hair that matches the hair
    around them: the colour comes from the model's own hair nearby, only the direction of the strands from
    the drawing - so the patch cannot be told apart from the rest of the hair.
    views: [(picture path, yaw k)] - back (2) and front (0). Ears, the tiara, earrings (not hair in the
    drawing) and the face are left alone."""
    from scipy.spatial import cKDTree
    centre = np.asarray(centre, float)
    hair = _srgb2lab(np.clip(np.asarray(hair_srgb, float)[None], 0, 1))[0]
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    Psamp, Nsamp, Csamp = sample_colours(model, 400000)
    plans = []
    for path, k in views:
        try:
            if isinstance(k, (tuple, list)):          # a side view: whichever side fits the picture
                best = None
                for kk in k:
                    _, R = _yaw(Psamp, kk); pl_ = _make_plan(Psamp, Csamp, path, R, 1.0)
                    if best is None or pl_["iou"] > best[1]["iou"]:
                        best = (kk, pl_)
                k, pl = best
            else:
                _, R = _yaw(Psamp, k)
                pl = _make_plan(Psamp, Csamp, path, R, 1.0)
            if pl["iou"] >= 0.78:
                g = _gray(pl["rgb"])
                pl["detail"] = ndimage.gaussian_filter(g, 0.8) - ndimage.gaussian_filter(g, 3)   # strands of the drawing, no colour
                plans.append((k, pl))
        except Exception:
            pass
    if not plans:
        return 0
    Ls = _srgb2lab(np.clip(Csamp, 0, 1))
    is_hair_s = (np.linalg.norm(Ls[:, 1:] - hair[1:], axis=1) < 22) & (np.abs(Ls[:, 0] - hair[0]) < 32)
    dS = Psamp - centre
    head_s = (np.linalg.norm(dS * [1, 0.8, 1], axis=1) < 1.6 * radius) & (dS[:, 1] > -1.6 * radius)
    changed = 0
    back_pts = []; long_pts = []
    # where the ears are (skin sticking out at either side of the head)
    ear_tree = None
    try:
        from scipy.spatial import cKDTree as _KD
        dS_ = Psamp - centre; Ls_ = _srgb2lab(np.clip(Csamp, 0, 1))
        ear_s = (np.abs(dS_[:, 0]) > 0.9 * radius) & (np.abs(dS_[:, 0]) < 1.7 * radius) & (np.abs(dS_[:, 1]) < 0.7 * radius) \
            & (np.linalg.norm(Ls_[:, 1:] - skin[1:], axis=1) < 14) & (np.abs(Ls_[:, 0] - skin[0]) < 20)
        if ear_s.sum() > 30:
            ear_tree = _KD(Psamp[ear_s])
    except Exception:
        ear_tree = None
    # ---- pass 1: where the drawing says "hair" but the model has something else
    jobs = []
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") != "mf_face"]
        if not prims:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        found = []          # (ty, tx, X, strand detail)
        rest = []           # other head texels: (ty, tx, X, colour-allowed mask)
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            d = X - centre
            # the head and, behind it, the hair down the back of the neck
            # (the back of the head reaches further out: long hair stands off it)
            rlim = np.where(d[:, 2] < 0, 1.6, 1.35) * radius
            head = ((np.linalg.norm(d * [1, 0.8, 1], axis=1) < rlim) & (d[:, 1] > -0.9 * radius)) | \
                ((d[:, 1] > -1.5 * radius) & (d[:, 1] <= -0.9 * radius) & (np.abs(d[:, 0]) < 0.9 * radius) & (d[:, 2] < -0.2 * radius))
            # long hair hanging down the back (only where the back drawing shows hair: the wings and the dress
            # beside it are not hair there)
            longhair = ~head & (d[:, 1] > -4.5 * radius) & (np.abs(d[:, 0]) < 1.0 * radius) & (d[:, 2] < -0.3 * radius)
            head = head | longhair
            if not head.any():
                continue
            hi = np.where(head)[0]
            lh = longhair[hi]
            col = T[ty[hi], tx[hi]]; lab = _srgb2lab(col)
            ab_h = np.linalg.norm(lab[:, 1:] - hair[1:], axis=1)
            not_hair = (ab_h > 22) | (np.abs(lab[:, 0] - hair[0]) > 32)
            chroma = np.hypot(lab[:, 1], lab[:, 2])
            is_skin = (np.linalg.norm(lab[:, 1:] - skin[1:], axis=1) < 8) & (chroma > 10) & (np.abs(lab[:, 0] - skin[0]) < 15)
            hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
            gold = (chroma > 30) & (hue > 55) & (hue < 110)
            cand = not_hair & ((chroma < 32) | (ab_h < 22))
            # long hair down the back that the generator half made as feathers: all of it is repainted where
            # the back drawing shows hair, so it comes out as one even mass (not a patchwork)
            cand |= lh & ~gold & ~is_skin
            took = np.zeros(len(hi), bool)
            for k, pl in plans:
                ci = np.where(cand & ~took)[0]
                if not len(ci):
                    break
                Xi = X[hi[ci]]
                if k == 0 and lh[ci].any():
                    ci = ci[~lh[ci]]
                    if not len(ci):
                        continue
                    Xi = X[hi[ci]]
                if k == 0:     # from the front only the hair above the eyes (the face is the face decal's job)
                    # (well above the face: where the eyes are depends on the joints, which may only be guessed,
                    #  and an eye painted over as hair would also keep the drawn face off it)
                    okf = (Xi[:, 1] > centre[1] + 0.2 * radius) & ~is_skin[ci]
                elif k == 2:
                    okf = (Xi[:, 2] < centre[2])              # back half of the head
                else:
                    # from the side: the side of the head behind the ear and the face (skin-coloured patches in
                    # the hair there, where the side drawing shows hair; the ear itself is skin in the drawing)
                    okf = (Xi[:, 2] < centre[2] + 0.15 * radius) & (np.abs(Xi[:, 0] - centre[0]) > 0.45 * radius) \
                        & (Xi[:, 1] > centre[1] - 1.0 * radius) & ~lh[ci]
                    # (the ears stick out sideways: skin out there is the ear, whatever the drawing shows over it)
                    okf &= ~(is_skin[ci] & (np.abs(Xi[:, 0] - centre[0]) > 0.9 * radius))
                    if ear_tree is not None:
                        de_, _ = ear_tree.query(Xi)
                        okf &= de_ > 0.06 * radius
                rad = Xi - centre
                rad[lh[ci], 1] = 0.0                       # hair down the back faces backwards, not down
                rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
                nrm = rad @ pl["R"].T        # (the lump is bumpy: facing judged from the head's centre)
                px, py, vis, seam = _lookup(pl, Xi, eps=0.03)
                use = okf & vis & (nrm[:, 2] > 0.3)
                if not use.any():
                    continue
                rgb = pl["rgb"]
                jj = np.clip(np.round(py[use]).astype(int), 0, rgb.shape[0] - 1)
                ii = np.clip(np.round(px[use]).astype(int), 0, rgb.shape[1] - 1)
                pl_lab = _srgb2lab(np.clip(rgb[jj, ii], 0, 1))
                pic_hair = (np.linalg.norm(pl_lab[:, 1:] - hair[1:], axis=1) < 24) & (np.abs(pl_lab[:, 0] - hair[0]) < 35)
                sel = np.where(use)[0][pic_hair]
                if not len(sel):
                    continue
                gi = hi[ci[sel]]
                found.append((ty[gi], tx[gi], X[gi], pl["detail"][jj[pic_hair], ii[pic_hair]]))
                took[ci[sel]] = True
                if k == 2:
                    back_pts.append(X[gi])
                    long_pts.append(X[gi][lh[ci[sel]]])
            # (down the back only pale bits right next to confirmed hair: the wings beside it stay white)
            r_ = ~took & ~is_skin & ~gold
            pale_ = not_hair[r_] & (chroma[r_] < 32) & (lab[r_, 0] > 50)
            r_lh = lh[r_]
            rest.append((ty[hi[r_]], tx[hi[r_]], X[hi[r_]], pale_, r_lh))
        jobs.append((s, T, found, rest))
    allfound = [f[2] for _, _, fl, _ in jobs for f in fl]
    if not allfound:
        return 0
    FP = np.concatenate(allfound)
    ftree = cKDTree(FP)
    # the model's own hair, away from the patches (their in-between lines are not reliable hair)
    dpatch, _ = ftree.query(Psamp)
    hs_idx = np.where(is_hair_s & head_s & (dpatch > 0.08 * radius))[0]
    if len(hs_idx) < 100:
        return 0
    htree = cKDTree(Psamp[hs_idx])

    def local_hair(X):
        """the model's own hair colour around these points (sRGB)"""
        _, nn = htree.query(X, k=min(256, len(hs_idx)))
        return np.median(Csamp[hs_idx][nn], axis=1)

    # ---- pass 2: paint the patches, and everything inside them (lines between the lump's cells, pale
    #      bits tucked behind a lock), in the hair colour around them with the drawing's strands
    for s, T, found, rest in jobs:
        th, tw = T.shape[:2]
        acc = np.zeros((th, tw, 3), np.float32); wsum = np.zeros((th, tw), np.float32)
        for ty_, tx_, X_, det in found:
            c_ = np.clip(local_hair(X_) * (1 + 0.6 * det)[:, None], 0, 1)
            np.add.at(acc, (ty_, tx_), c_); np.add.at(wsum, (ty_, tx_), 1.0)
        for ty_, tx_, X_, pale, in_lh in rest:
            if not len(X_):
                continue
            dd, _ = ftree.query(X_)
            inside = np.where(in_lh, pale & (dd < 0.06 * radius), (dd < 0.1 * radius) | (pale & (dd < 0.25 * radius)))
            if inside.any():
                c_ = local_hair(X_[inside])
                np.add.at(acc, (ty_[inside], tx_[inside]), c_); np.add.at(wsum, (ty_[inside], tx_[inside]), 1.0)
        m = wsum > 0
        if m.sum() < 20:
            continue
        T2 = T.copy(); T2[m] = acc[m] / wsum[m][:, None]
        # texels just outside the UV islands are still read when the texture is filtered: give them the new
        # colour too, or the old pale colour shows as thin lines along the islands' edges
        try:
            cov = np.zeros((th, tw), bool)
            for p_ in model.prims:
                if _image_of(model, p_) == s and p_.uv is not None:
                    t_ = _texels(p_, tw, th)
                    if t_ is not None:
                        cov[t_[0], t_[1]] = True
            # (only what the patch's own islands would bleed: gutters next to it that no other texel fills)
            ring_ = ndimage.binary_dilation(m, iterations=4) & ~cov
            if ring_.any():
                _, ind = ndimage.distance_transform_edt(~m, return_indices=True)
                T2[ring_] = T2[ind[0][ring_], ind[1][ring_]]
        except Exception:
            pass
        # pale specks left in and around the patch (slivers too thin to own a texel): the hair around them
        zone = ndimage.binary_dilation(m, iterations=3)
        med = np.stack([ndimage.median_filter(T2[..., c_], 7) for c_ in range(3)], -1)
        spots = zone & (_gray(T2) - _gray(med) > 0.1)
        spots = ndimage.binary_dilation(spots, iterations=1) & zone
        T2[spots] = med[spots]
        # soften the border of each patch into the hair around it
        mm = ndimage.binary_dilation(m, iterations=3) & ~m
        inner_ = m & ~ndimage.binary_erosion(m, iterations=2)
        if mm.any():
            bl = np.stack([ndimage.uniform_filter(T2[..., c_], 5) for c_ in range(3)], -1)
            T2[mm] = 0.5 * T2[mm] + 0.5 * bl[mm]; T2[inner_] = 0.5 * T2[inner_] + 0.5 * bl[inner_]
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        changed += int(m.sum())
    # long hair down the back that came out as feather scales: smoothed into a mass of hair, slice by slice
    model._hair_long = []
    if long_pts:
        Lp = np.concatenate(long_pts)
        if len(Lp) > 800:
            for y0 in np.arange(Lp[:, 1].min(), Lp[:, 1].max(), 0.4 * radius):
                sl = Lp[(Lp[:, 1] >= y0) & (Lp[:, 1] < y0 + 0.4 * radius)]
                if len(sl) > 200:
                    model._hair_long.append((np.median(sl, 0).tolist(), float(0.6 * radius)))
    model._hair_lump = None
    if back_pts:
        B = np.concatenate(back_pts)
        if len(B) > 1500:       # a big patch on the back of the head: also the lumpy shape under it
            cen = np.median(B, 0)
            model._hair_lump = (cen.tolist(), float(np.clip(np.percentile(np.linalg.norm(B - cen, axis=1), 80), 0.3 * radius, 0.9 * radius)))
    if changed:
        log(f"頭の髪で、絵では髪なのに違う色になっていた所を周りの髪に合わせて直しました({changed} 画素)")
    return changed


def ear_fix(model, views, centre, radius, skin_srgb, hair_srgb, log=print):
    """Ears that came out partly (or, at the back, wholly) in the hair's colour: where the side and back
    drawings show skin at the ear, the ear becomes skin. The ears are found as the skin-coloured parts sticking
    out at either side of the head; only texels near them are touched."""
    from scipy.spatial import cKDTree
    centre = np.asarray(centre, float)
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    hair = _srgb2lab(np.clip(np.asarray(hair_srgb, float)[None], 0, 1))[0]
    Ps, Ns, Cs = sample_colours(model, 400000)
    Ls = _srgb2lab(np.clip(Cs, 0, 1))
    d = Ps - centre
    zone = (np.abs(d[:, 0]) > 0.6 * radius) & (np.abs(d[:, 0]) < 1.6 * radius) & (np.abs(d[:, 1]) < 0.7 * radius) & \
        (np.abs(d[:, 2]) < 1.0 * radius)
    sk_s = (np.linalg.norm(Ls[:, 1:] - skin[1:], axis=1) < 12) & (np.abs(Ls[:, 0] - skin[0]) < 18)
    ears = []
    for sg in (1, -1):
        e = zone & sk_s & (np.sign(d[:, 0]) == sg)
        if e.sum() > 40:
            # the ear sticks out: the outermost skin there
            pts = Ps[e]; far = pts[np.abs(pts[:, 0] - centre[0]) >= np.percentile(np.abs(pts[:, 0] - centre[0]), 50)]
            ears.append(np.median(far, 0))
    if not ears:
        return 0
    plans = []
    for path, ks in views:
        best = None
        for k in ks:
            try:
                _, R = _yaw(Ps, k)
                pl = _make_plan(Ps, Cs, path, R, 1.0)
                if pl["iou"] >= 0.75 and (best is None or pl["iou"] > best["iou"]):
                    best = pl
            except Exception:
                pass
        if best is not None:
            plans.append(best)
    if not plans:
        return 0
    E = np.array(ears)
    skin_pts = Ps[zone & sk_s]
    stree = cKDTree(skin_pts) if len(skin_pts) else None
    changed = 0
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") not in ("mf_face",) and
                 not (model.materials[p.material].get("name") or "").startswith("tmpl_")]
        if not prims:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        acc = np.zeros((th, tw, 3), np.float32); wsum = np.zeros((th, tw), np.float32)
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            dE = np.min(np.linalg.norm(X[:, None, :] - E[None], axis=2), axis=1)
            near = dE < 0.6 * radius
            if not near.any():
                continue
            ni = np.where(near)[0]
            lab = _srgb2lab(T[ty[ni], tx[ni]])
            not_skin = (np.linalg.norm(lab[:, 1:] - skin[1:], axis=1) > 12) | (np.abs(lab[:, 0] - skin[0]) > 20)
            ni = ni[not_skin]
            if not len(ni):
                continue
            fn = np.cross(p.pos[F[tri[ni], 1]] - p.pos[F[tri[ni], 0]], p.pos[F[tri[ni], 2]] - p.pos[F[tri[ni], 0]])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            # hair-coloured strokes ON the ear: texels lying right next to the ear's own skin (closer than the
            # ear is thick), out at the side where only the ear is. Hair beside the ear is further away.
            if stree is None:
                continue
            ds_, _ = stree.query(X[ni])
            on_ear = (ds_ < 0.07 * radius) & (np.abs(X[ni, 0] - centre[0]) > 0.8 * radius)
            # at the ear's root the strokes sit a little further in: there only pinkish-pale ones (not the
            # darker hair lying over the root)
            lab_n = lab[not_skin]
            pale_ = lab_n[:, 0] > hair[0] + 12
            on_ear |= (ds_ < 0.12 * radius) & (np.abs(X[ni, 0] - centre[0]) > 0.65 * radius) & pale_
            ri = ni[on_ear]
            if len(ri):
                np.add.at(acc, (ty[ri], tx[ri]), np.tile(np.asarray(skin_srgb, float) * 0.95, (len(ri), 1)))
                np.add.at(wsum, (ty[ri], tx[ri]), 1.0)
        m = wsum > 0
        if m.sum() < 10:
            continue
        T2 = T.copy(); T2[m] = acc[m] / wsum[m][:, None]
        mm = ndimage.binary_dilation(m, iterations=2) & ~m
        if mm.any():
            bl = np.stack([ndimage.uniform_filter(T2[..., c_], 3) for c_ in range(3)], -1); T2[mm] = bl[mm]
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        changed += int(m.sum())
    if changed:
        log(f"耳を肌の色にしました(髪の色が付いていた {changed} 画素)")
    return changed


def soften_edges(model, centre, radius, log=print):
    """Hard colour steps in the texture around the head (the hair / skin border, patch edges) were made texel
    by texel and show as staircases: along those steps only, the colour is blended over about one texel."""
    centre = np.asarray(centre, float)
    done = 0
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") != "mf_face"]
        if not prims:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        head = np.zeros((th, tw), bool)
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            near = np.linalg.norm((X - centre) * [1, 0.8, 1], axis=1) < 1.6 * radius
            head[ty[near], tx[near]] = True
        if not head.any():
            continue
        lab = _srgb2lab(T.reshape(-1, 3)).reshape(th, tw, 3)
        gx = np.abs(np.diff(lab, axis=1, append=lab[:, -1:])).sum(2)
        gy = np.abs(np.diff(lab, axis=0, append=lab[-1:])).sum(2)
        step = ndimage.binary_dilation((np.maximum(gx, gy) > 25), iterations=2) & head
        if not step.any():
            continue
        bl = np.stack([ndimage.gaussian_filter(T[..., c_], 1.4) for c_ in range(3)], -1)
        T2 = T.copy(); T2[step] = bl[step]
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        done += int(step.sum())
    if done:
        log(f"頭まわりの色の境目のギザギザをなめらかにしました({done} 画素)")
    return done


def side_cleanup(model, centre, radius, skin_srgb, hair_srgb, log=print, front_keep=None):
    """The sides of the head (temples, round the ears, under the jaw): patches of skin colour inside the hair,
    hair-coloured or dark specks on the skin. Each texel there takes the colour class (hair / skin / dark) most of
    the surface round it in 3-D has, so small islands go and big regions (the ears, the hair) stay. The front of
    the face is left as it is (front_keep: (x middle, half width, z) - points ahead of z within that width)."""
    centre = np.asarray(centre, float)
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    hair = _srgb2lab(np.clip(np.asarray(hair_srgb, float)[None], 0, 1))[0]
    from scipy.spatial import cKDTree
    done = 0
    for s in {(_image_of(model, p)) for p in model.prims} - {None}:
        prims = [p for p in model.prims if _image_of(model, p) == s and p.uv is not None
                 and (model.materials[p.material].get("name") or "") != "mf_face"]
        if not prims:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        YS, XS, PS, NS = [], [], [], []
        for p in prims:
            t = _texels(p, tw, th)
            if t is None:
                continue
            ty, tx, tri, bary = t
            F = p.idx.reshape(-1, 3)
            X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
            near = np.linalg.norm((X - centre) * [1, 0.8, 1], axis=1) < 2.2 * radius
            near &= X[:, 1] > centre[1] - 2.0 * radius
            if front_keep is not None:
                xm, hw, zf = front_keep
                near &= ~((np.abs(X[:, 0] - xm) < hw) & (X[:, 2] > zf))
            YS.append(ty[near]); XS.append(tx[near]); PS.append(X[near])
        if not YS:
            continue
        ty = np.concatenate(YS); tx = np.concatenate(XS); P = np.concatenate(PS)
        if len(P) < 200:
            continue
        key = ty * tw + tx
        _, first = np.unique(key, return_index=True)
        ty, tx, P = ty[first], tx[first], P[first]
        C = T[ty, tx]
        lab = _srgb2lab(C)
        dS = np.linalg.norm(lab - skin, axis=1); dH = np.linalg.norm(lab - hair, axis=1)
        cls = np.where(lab[:, 0] < 28, 2, np.where(dS < dH, 0, 1))
        other = (np.minimum(dS, dH) > 28) & (lab[:, 0] >= 28)      # gold, gems, white...: left alone
        cls = np.where(other, 3, cls)
        tr = cKDTree(P)
        r = 0.14 * radius
        sub = np.random.default_rng(0).choice(len(P), min(len(P), 60000), replace=False)
        trs = cKDTree(P[sub]); nb = [sub[np.asarray(x, int)] for x in trs.query_ball_point(P, r)]
        cnt = np.zeros((len(P), 4))
        for i, ii in enumerate(nb):
            cnt[i] = np.bincount(cls[ii], minlength=4)
        cnt = cnt[:, :3]
        tot = cnt.sum(1)
        maj = np.argmax(cnt, 1)
        own = cnt[np.arange(len(P)), np.minimum(cls, 2)] * (cls < 3)
        if os.environ.get('MF_DEBUG'):
            log(f'DBG side_cleanup centre {np.round(centre,3)} r {radius:.3f} texels {len(P)}')
        # (dark lines between hair locks are part of the hair look: dark only goes where it is an island in skin)
        change = (own < 0.3 * tot) & (maj != cls) & (tot >= 6) & ~((cls == 2) & (maj == 1))
        # (under the jaw, on the neck: dark patches are the generator's shadow smudges, not drawn lines; they
        #  become skin where the skin round them outweighs the hair)
        neck = (P[:, 1] < centre[1] - 0.6 * radius) & (np.abs(P[:, 0] - centre[0]) < 0.75 * radius)
        dk = neck & (cls == 2) & (cnt[:, 0] > cnt[:, 1]) & (cnt[:, 0] > 0)
        maj = np.where(dk, 0, maj); change |= dk
        # skin lying ON the skull at the sides above the jaw (bare patches at the temples round the ear root):
        # on a game model that is under the hair. The ear sticks out of the hair shell and stays skin.
        try:
            side = (np.abs(P[:, 0] - centre[0]) > 0.45 * radius) & (P[:, 1] > centre[1] - 0.8 * radius) & \
                (P[:, 2] < centre[2] + 0.1 * radius)          # (behind the cheeks: toward the ear)
            hs = side & (cls == 1) & ~other; sk_ = side & (cls == 0) & ~other
            if hs.sum() > 200 and sk_.any():
                D = P - centre; R = np.linalg.norm(D, axis=1); U = D / (R[:, None] + 1e-12)
                th_ = cKDTree(U[hs]); Rh = R[hs]
                nbh = th_.query_ball_point(U[sk_], 0.12)
                idx_s = np.where(sk_)[0]
                bald = np.zeros(len(P), bool)
                for i, ii in zip(idx_s, nbh):
                    if len(ii) >= 15 and R[i] <= 1.03 * np.percentile(Rh[ii], 60):
                        bald[i] = True
                if bald.any():
                    maj = np.where(bald, 1, maj); change |= bald
        except Exception:
            pass
        change &= ~other
        if not change.any():
            continue
        newc = np.zeros((len(P), 3), np.float32)
        idx = np.where(change)[0]
        for i in idx:
            ii = np.asarray(nb[i]); ii = ii[cls[ii] == maj[i]]
            newc[i] = np.median(C[ii], 0)
        T2 = T.copy(); T2[ty[idx], tx[idx]] = newc[idx]
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        done += len(idx)
    if done:
        log(f"頭の横(こめかみ・耳まわり・あご下)の色のまだらを整えました({done} 画素)")
    return done


def decal_side_fix(model, centre, radius, log=print):
    """After the face is reshaped some faces of the face decal end up turned sideways or down (under the chin,
    beside the jaw). Painted from the front drawing they carry its jaw outline stretched into black smears that
    show from the side. Those texels take the skin colour of the decal around them; the front is untouched."""
    from scipy.spatial import cKDTree
    centre = np.asarray(centre, float)
    done = 0
    for p in model.prims:
        if p.material is None or (model.materials[p.material].get("name") or "") != "mf_face" or p.uv is None:
            continue
        s = _image_of(model, p)
        if s is None:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        th, tw = T.shape[:2]
        F = p.idx.reshape(-1, 3)
        fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        if p.nrm is not None:
            vn = p.nrm[F].mean(1)
            fn *= np.where(np.einsum("ij,ij->i", fn, vn) < 0, -1, 1)[:, None]
        c = p.pos[F].mean(1)
        low = c[:, 1] < centre[1] - 0.25 * radius          # below the eyes: jaw, chin, cheeks
        bad = low & (fn[:, 2] < 0.3)
        # (faces turned well to the side - the jaw's flank - keep their colour but lose the drawn black outline,
        #  which seen from the side is a dark streak; from the front they are only the silhouette's edge)
        flank = low & ~bad & (np.abs(fn[:, 0]) > 0.75)
        if not (bad.any() or flank.any() or ((c[:, 1] < centre[1] - 0.55 * radius) & ((fn[:, 2] < 0.6) | (fn[:, 1] < -0.35))).any()):
            continue
        t = _texels(p, tw, th)
        if t is None:
            continue
        ty, tx, tri, bary = t
        X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
        lab = _srgb2lab(T[ty, tx])
        isbad = bad[tri] | (flank[tri] & (lab[:, 0] < 45))
        # (on the jaw below the mouth, turned away from the front: dark marks are the drawing's jaw shadow)
        jaw = (c[:, 1] < centre[1] - 0.55 * radius) & ((fn[:, 2] < 0.6) | (fn[:, 1] < -0.35))   # (sides, and the chin's underside)
        lowf = low[tri] & (fn[tri, 2] > 0.6)
        if lowf.sum() > 20:
            refL = np.median(lab[lowf, 0])
            isbad |= jaw[tri] & (lab[:, 0] < refL - 25)
        # (small dark marks left on the cheeks beside the mouth and on the jaw - bits of the drawn jaw line
        #  and shadow - show as thin cracks on the 3-D face; the mouth, nose and eyes are elsewhere)
        if os.environ.get("MF_SPECKS", "1") == "1":
            ey_ = centre[1] - 0.5 * radius
            mx_ = float(np.median(p.pos[:, 0]))
            side_ = (np.abs(X[:, 0] - mx_) > 0.38 * radius) & (X[:, 1] < ey_ - 0.25 * radius)
            under_ = X[:, 1] < ey_ - 0.62 * radius
            isbad |= (side_ | under_) & (lab[:, 0] < 55)
        good = ~isbad & low[tri] & (fn[tri, 2] > 0.6)
        skinish = good & (lab[:, 0] > 55)
        if skinish.sum() < 20:
            continue
        tr = cKDTree(X[skinish])
        _, nn = tr.query(X[isbad], k=8)
        T[ty[isbad], tx[isbad]] = np.median(T[ty[skinish], tx[skinish]][nn], 1)
        b = io.BytesIO(); Image.fromarray((np.clip(T, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        done += int(isbad.sum())
    if done:
        log(f"あご下・あごの横に伸びていた顔の線を肌の色にしました({done} 画素)")
    return done


def smooth_decal_skin(model, skin_srgb, log=print):
    """The drawn face's skin is painted in flat tone steps (anime cel shading) whose edges come out ragged on
    the 3-D face - around the cheeks and the jaw they look jagged. Skin-coloured texels of the face decal are
    blurred among themselves (lines, eyes, mouth and hair are not touched), so the steps become soft gradients
    with smooth edges."""
    import cv2
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    done = 0
    for p in model.prims:
        if p.material is None or (model.materials[p.material].get("name") or "") != "mf_face":
            continue
        s = _image_of(model, p)
        if s is None:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        lab = _srgb2lab(T.reshape(-1, 3)).reshape(T.shape)
        d = np.linalg.norm(lab[..., 1:] - skin[1:], axis=-1)
        m = (d < float(os.environ.get('MF_SKD', '32'))) & (lab[..., 0] > skin[0] - 38) & (lab[..., 0] < skin[0] + 15) & (lab[..., 1] > 5) & (lab[..., 1] < skin[1] + 15)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        sig = max(3.0, float(os.environ.get('MF_SKS', '0.014')) * T.shape[1])
        mf = m.astype(np.float32)
        num = cv2.GaussianBlur(T * mf[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(mf, (0, 0), sig)[..., None]
        B = num / np.maximum(den, 1e-4)
        # (fade the effect out near features so lines keep their crisp edge)
        w = cv2.GaussianBlur(mf, (0, 0), 1.0)[..., None]
        T2 = np.where(m[..., None], T * (1 - w) + B * w, T)
        if os.environ.get("MF_HAIRSHADOW", "1") == "1":
            # the drawing's shadow strokes along the hair (darker, redder skin where the hair falls over the
            # face): on the 3-D face, round the cheek and the jaw, they are the ragged darker patches. Near the
            # hair they take the plain skin colour (the lips' shadow, away from the hair, stays).
            hair = (lab[..., 1] > skin[1] + 18) & (lab[..., 0] < skin[0] - 15)
            k_ = max(5, int(0.008 * T.shape[1]) | 1)
            hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k_, k_), np.uint8))
            hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, np.ones((k_ * 2 + 1, k_ * 2 + 1), np.uint8)).astype(bool)
            r_ = int(float(os.environ.get("MF_HSR", "0.035")) * T.shape[1])
            zone = cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))).astype(bool)
            hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
            shue = float(np.degrees(np.arctan2(skin[2], skin[1])))
            shade = (np.abs(hue - shue) < 22) & (lab[..., 0] > skin[0] - 35) & (lab[..., 0] < skin[0] - 3) & \
                    (np.linalg.norm(lab[..., 1:], axis=-1) < np.linalg.norm(skin[1:]) + 30) & ~hair & zone
            shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & ~hair
            if shade.any():
                base = np.median(T2[m & ~shade], axis=0) if (m & ~shade).sum() > 100 else T2[shade].mean(0)
                sw = cv2.GaussianBlur(shade.astype(np.float32), (0, 0), 1.2)[..., None]
                T2 = T2 * (1 - sw) + base[None, None, :] * sw
                done += int(shade.sum())
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        done += int(m.sum())
    if done:
        log(f"顔の肌の色の段差(輪郭まわりのガビガビ)をなめらかにしました({done} 画素)")
    return done


def smooth_face_skin_3d(model, centre, radius, front_z, skin_srgb, log=print):
    """Around the face's outline (cheeks, jaw, chin) the skin is pieced together from the drawn face and the
    generated head, each with its own flat tone steps, so the edges between them come out jagged. Skin-coloured
    texels of both there take a colour smoothed over the 3-D surface (a few mm round each point), so tones flow
    across the seams; lines, eyes, mouth, lips and hair keep their own colours."""
    from scipy import ndimage as nd
    centre = np.asarray(centre, float)
    skin = _srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    h = float(os.environ.get("MF_FS_H", "0.03")) * radius
    lo = centre - np.array([1.2, 1.6, 0.2]) * radius
    lo[2] = front_z - 0.9 * radius
    hi = centre + np.array([1.2, 0.3, 0.0]) * radius
    hi[2] = front_z + 0.1 * radius
    dims = np.ceil((hi - lo) / h).astype(int) + 1
    S = np.zeros(tuple(dims) + (3,), np.float32); Cn = np.zeros(tuple(dims), np.float32)
    jobs = []
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm.startswith(("orb", "tmpl_", "legs_")) or p.uv is None:
            continue
        s = _image_of(model, p)
        if s is None:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        t = _texels(p, T.shape[1], T.shape[0])
        if t is None:
            continue
        ty, tx, tri, bary = t
        F = p.idx.reshape(-1, 3)
        X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
        inb = np.all((X > lo) & (X < hi), 1)
        if not inb.any():
            continue
        ty, tx, X = ty[inb], tx[inb], X[inb]
        C = T[ty, tx]; lab = _srgb2lab(C)
        d = np.linalg.norm(lab[:, 1:] - skin[1:], axis=1)
        sk = (d < 32) & (lab[:, 0] > skin[0] - 38) & (lab[:, 0] < skin[0] + 15) & (lab[:, 1] > 5) & (lab[:, 1] < skin[1] + 15)
        # the drawn jaw outline and its shadow strokes below the mouth (a 3-D jaw shows its edge by itself)
        jaw = (X[:, 1] < centre[1] - 0.48 * radius) & (X[:, 1] > centre[1] - 1.0 * radius) & \
              (np.abs(X[:, 0] - centre[0]) < 0.75 * radius) & (lab[:, 0] > 35) & (d < 48) & ~sk & \
              (lab[:, 2] < lab[:, 1] + 10)          # (not gold: a choker or a necklace)
        if not (sk.any() or jaw.any()):
            continue
        g = np.clip(((X - lo) / h).astype(int), 0, dims - 1)
        # (each surface counts the same per voxel, however finely its texture is sampled: the fine drawn face
        #  would otherwise outweigh the coarse head and the seam would stay)
        Sj = np.zeros_like(S); Cj = np.zeros_like(Cn)
        np.add.at(Sj, (g[sk, 0], g[sk, 1], g[sk, 2]), C[sk]); np.add.at(Cj, (g[sk, 0], g[sk, 1], g[sk, 2]), 1)
        pres = (Cj > 0).astype(np.float32)
        S += Sj / np.maximum(Cj, 1)[..., None] * pres[..., None]; Cn += pres
        rep = sk | jaw
        jobs.append((s, T, ty[rep], tx[rep], X[rep]))
    if not jobs:
        return 0
    sig = float(os.environ.get("MF_FS_S", "4.0"))
    Sb = np.stack([nd.gaussian_filter(S[..., k], sig) for k in range(3)], -1)
    Cb = nd.gaussian_filter(Cn, sig)
    A = Sb / np.maximum(Cb, 1e-6)[..., None]
    done = 0
    by_img = {}
    for s, T, ty, tx, X in jobs:
        f = (X - lo) / h
        col = np.stack([nd.map_coordinates(A[..., k], f.T, order=1, mode="nearest") for k in range(3)], 1)
        w = np.clip(nd.map_coordinates(Cb, f.T, order=1, mode="nearest") * 4, 0, 1)[:, None]
        T2 = by_img.get(s, T)
        T2[ty, tx] = T2[ty, tx] * (1 - w) + col * w
        by_img[s] = T2
        done += len(ty)
    for s, T2 in by_img.items():
        b = io.BytesIO(); Image.fromarray((np.clip(T2, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
    log(f"顔の輪郭まわりの肌の色を立体の面に沿ってなめらかにつなぎました({done} 画素)")
    return done


def smooth_face_normals(model, centre, radius, front_z, log=print):
    """The generated head's cheeks and jaw are coarse flat facets: their light and dark planes meet in hard,
    jagged edges round the face's outline. Normals there are averaged over the surface nearby (the shape stays),
    so the shading turns smoothly like a game model's face."""
    from scipy.spatial import cKDTree
    centre = np.asarray(centre, float)
    sel = []
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm.startswith(("orb", "tmpl_", "legs_")) or p.nrm is None or nm == "mf_face":
            continue
        Q = p.pos.astype(float)
        m = (np.abs(Q[:, 0] - centre[0]) < 1.1 * radius) & (Q[:, 1] < centre[1] + 0.2 * radius) & \
            (Q[:, 1] > centre[1] - 1.3 * radius) & (Q[:, 2] > front_z - 0.8 * radius)
        if m.any():
            sel.append((p, np.where(m)[0]))
    if not sel:
        return 0
    P = np.concatenate([p.pos[i] for p, i in sel]).astype(float)
    N = np.concatenate([p.nrm[i] for p, i in sel]).astype(float)
    # (consistent orientation: outward from the head's middle)
    out = P - (centre - np.array([0, 0, 0.6 * radius]))
    N *= np.where(np.einsum("ij,ij->i", N, out) < 0, -1, 1)[:, None]
    t = cKDTree(P)
    r = float(os.environ.get("MF_NS", "0.25")) * radius
    nb = t.query_ball_point(P, r)
    Ns = np.array([N[ii].mean(0) for ii in nb])
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True) + 1e-12
    k = 0
    for p, i in sel:
        n_old = p.nrm[i].astype(float)
        new = Ns[k:k + len(i)]
        # (outward, whatever the old normal said: some of the generated faces there had them turned inward,
        #  which shades them dark next to the drawn face)
        p.nrm[i] = new.astype(np.float32)
        k += len(i)
    # the drawn face is a separate, much coarser sheet: averaged with the head's dense points beside and behind
    # it (and hair hanging by), its normals came out patchy. Its own are worked out from its own shape and
    # smoothed among its own points only.
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm != "mf_face" or p.nrm is None or len(p.pos) < 10:
            continue
        Q = p.pos.astype(float); F = p.idx.reshape(-1, 3)
        fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
        o_ = Q[F].mean(1) - (centre - np.array([0, 0, 0.6 * radius]))
        fn *= np.where(np.einsum("ij,ij->i", fn, o_) < 0, -1, 1)[:, None]
        Nv = np.zeros_like(Q)
        for kk in range(3):
            np.add.at(Nv, F[:, kk], fn)
        # (points not on any triangle keep theirs)
        has = np.linalg.norm(Nv, axis=1) > 0
        Nv[has] /= np.linalg.norm(Nv[has], axis=1, keepdims=True)
        Nv[~has] = p.nrm[~has]
        td = cKDTree(Q)
        nbd = td.query_ball_point(Q, float(os.environ.get("MF_NSD", "0.16")) * radius)
        Nd = np.array([Nv[ii].mean(0) for ii in nbd])
        Nd /= np.linalg.norm(Nd, axis=1, keepdims=True) + 1e-12
        p.nrm = Nd.astype(np.float32)
        # (the head's own skin right beside and under the drawn face's edge is shaded as the drawn face
        #  there: lit differently, its pieces between the edge's points are the light and dark patches)
        if os.environ.get("MF_NBLEND", "1") == "1":
            Fd = p.idx.reshape(-1, 3)
            Cd = Q[Fd].mean(1); Ncd = Nd[Fd].mean(1); Ncd /= np.linalg.norm(Ncd, axis=1, keepdims=True) + 1e-12
            tdc = cKDTree(Cd)
            rr = float(os.environ.get("MF_NBR", "0.3")) * radius
            for q, i in sel:
                X = q.pos[i].astype(float)
                dd, jj = tdc.query(X, k=4)
                wv = 1.0 / (dd + 1e-6); Nb = (Ncd[jj] * wv[..., None]).sum(1); Nb /= np.linalg.norm(Nb, axis=1, keepdims=True) + 1e-12
                a = np.clip(1 - dd[:, 0] / rr, 0, 1)[:, None]
                n0 = q.nrm[i].astype(float)
                nn = n0 * (1 - a) + Nb * a; nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
                q.nrm[i] = nn.astype(np.float32)
    log(f"顔まわりの陰影をなめらかにしました(角ばった面の境目をなくす、{len(P)} 点)")
    return len(P)


def match_head_skin(model, centre, radius, log=print):
    """The generated head's skin is a slightly different tone from the drawn face's (a little darker and redder),
    so where the two meet round the cheeks and the jaw - pieces of each lying side by side - the outline looks
    ragged. The head's skin round the face takes on the drawn face's tone (a shift in colour, its own shading
    kept), fading out down the neck."""
    centre = np.asarray(centre, float)
    fp = [p for p in model.prims if p.material is not None and (model.materials[p.material].get("name") or "") == "mf_face"]
    if not fp:
        return 0
    q = fp[0]; s0 = _image_of(model, q)
    if s0 is None:
        return 0
    T0 = np.asarray(Image.open(io.BytesIO(model.image_bytes[s0])).convert("RGB")).astype(np.float32) / 255
    Q = q.pos.astype(float)
    k = (np.abs(Q[:, 0] - centre[0]) < 0.45 * radius) & (Q[:, 1] < centre[1] - 0.2 * radius) & (Q[:, 1] > centre[1] - 0.7 * radius)
    if k.sum() < 5:
        return 0
    uv = q.uv[k].astype(float)
    cc = T0[np.clip((uv[:, 1] * T0.shape[0]).astype(int), 0, T0.shape[0] - 1), np.clip((uv[:, 0] * T0.shape[1]).astype(int), 0, T0.shape[1] - 1)]
    fskin = np.median(_srgb2lab(cc), axis=0)
    done = 0
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm == "mf_face" or nm.startswith(("orb", "tmpl_", "legs_")) or p.uv is None:
            continue
        s = _image_of(model, p)
        if s is None:
            continue
        T = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        t = _texels(p, T.shape[1], T.shape[0])
        if t is None:
            continue
        ty, tx, tri, bary = t
        F = p.idx.reshape(-1, 3)
        X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
        dist = np.linalg.norm(X - centre, axis=1)
        wv = np.clip((2.4 * radius - dist) / (0.8 * radius), 0, 1)
        m = wv > 0
        if not m.any():
            continue
        ty, tx, wv = ty[m], tx[m], wv[m]
        C = T[ty, tx]; lab = _srgb2lab(C)
        sk = (np.linalg.norm(lab[:, 1:] - fskin[1:], axis=1) < 16) & (np.abs(lab[:, 0] - fskin[0]) < 22)
        if sk.sum() < 50:
            continue
        hsk = np.median(lab[sk], axis=0)
        delta = fskin - hsk
        # (the closer a texel is to the head's own skin tone the more it moves; a step to its neighbours avoided)
        a_ = np.clip(1 - np.linalg.norm(lab[:, 1:] - hsk[1:], axis=1) / 18, 0, 1) * np.clip(1 - np.abs(lab[:, 0] - hsk[0]) / 26, 0, 1)
        wgt = (a_ * wv)[:, None]
        lab2 = lab + delta[None] * wgt
        # (on the cheeks and the jaw right beside the drawn face - below the eyes, at the front - the head's
        #  skin takes the drawn face's flat tone outright: its own light and dark strokes there are the ragged
        #  patches next to the flat drawn skin. Strictly skin-toned texels only: hair keeps its colour.)
        Xm = X[m]
        near = (Xm[:, 1] < centre[1] + 0.05 * radius) & (Xm[:, 1] > centre[1] - 1.1 * radius) & \
               (np.abs(Xm[:, 0] - centre[0]) < 1.05 * radius) & (Xm[:, 2] > centre[2] - 0.1 * radius)
        strict = (np.linalg.norm(lab[:, 1:] - hsk[1:], axis=1) < float(os.environ.get("MF_FLAB", "20"))) & (np.abs(lab[:, 0] - hsk[0]) < float(os.environ.get("MF_FLL", "40")))
        fl = (near & strict).astype(np.float32)[:, None]
        lab2 = lab2 * (1 - fl) + fskin[None] * fl
        C2 = _lab2srgb(lab2)
        T[ty, tx] = np.clip(C2, 0, 1)
        b = io.BytesIO(); Image.fromarray((np.clip(T, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        done += int((wgt[:, 0] > 0.05).sum())
    if done:
        log(f"頭の肌の色を顔の絵の肌の色にそろえました(輪郭の境目をなくす、{done} 画素)")
    return done

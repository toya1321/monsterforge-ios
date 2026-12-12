"""Replace the generated head's skin by a whole anime 3-D game head (face, skull, ears, neck).

3-D game characters are built as a smooth skin head with the hair as a separate part on top. The generator
gives one lumpy surface where face, skull and hair are merged; grafting only a new face on it leaves steps
at the cheeks and the jaw and a patchwork of skin colours. Here the whole skin of the head is the template
head (assets/head_mesh.npz), fitted to the drawing:
  - the face part is placed, turned and bent so its eyes, nose tip, mouth and chin sit under the drawn ones,
    and it is painted with the drawing through the same pairs of points (only eyes, brows, nose, mouth);
  - the skull is fitted just inside the generated hair, so the hair sits on it without gaps;
  - the neck is fitted to the generated neck where it goes on into the body;
  - the generated head's skin is removed (its hair, ears that stick out, jewellery stay).
"""
import io
import os

import numpy as np
from PIL import Image

from . import glb, texproj
from . import face as F_

_H = {}
HEADS = os.path.join(os.path.dirname(__file__), "assets", "heads")


def _loop(V, F, flags):
    """one step of Loop subdivision: 4 triangles for each, every point moved by Loop's rules (a smooth, round
    surface instead of the flat facets of a low polygon head). Edges on the mesh border stay put."""
    V = V.astype(float); F = F.astype(int); nv = len(V)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    Es = np.sort(E, 1)
    key = Es[:, 0] * nv + Es[:, 1]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ne = len(uk)
    ea, eb = uk // nv, uk % nv
    # edge points
    osum = np.zeros((ne, 3)); np.add.at(osum, inv, V[opp])
    inner = cnt[np.arange(ne)] == 2
    EP = np.where(inner[:, None], 0.375 * (V[ea] + V[eb]) + 0.125 * osum, 0.5 * (V[ea] + V[eb]))
    # vertex points
    border = np.zeros(nv, bool); border[ea[~inner]] = True; border[eb[~inner]] = True
    nsum = np.zeros((nv, 3)); deg = np.zeros(nv)
    np.add.at(nsum, ea, V[eb]); np.add.at(nsum, eb, V[ea]); np.add.at(deg, ea, 1); np.add.at(deg, eb, 1)
    beta = np.where(deg > 3, 3.0 / (8.0 * np.maximum(deg, 1)), 3.0 / 16.0)
    VP = np.where(border[:, None], V, (1 - deg * beta)[:, None] * V + beta[:, None] * nsum)
    NV = np.concatenate([VP, EP])
    ei = inv.reshape(3, -1).T + nv          # edge point of (0-1), (1-2), (2-0) per face
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    m01, m12, m20 = ei[:, 0], ei[:, 1], ei[:, 2]
    NF = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1),
                         np.stack([m01, m12, m20], 1)])
    nfl = {k: np.concatenate([v, v[ea] & v[eb]]) for k, v in flags.items()}
    return NV, NF, nfl


def _weld(V, F, flags):
    """one point per position (the sample's parts and UV seams are split into separate copies)"""
    key = np.round(V / 1e-4).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    F2 = inv[F]
    F2 = F2[(F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])]
    return V[first], F2, {k: v[first] for k, v in flags.items()}


def _fill_eyes(V, F, flags, eye_box):
    """The sample's eyes are a separate eyeball behind an opening in the skin with lid edges. A drawn eye is bigger
    and shaped differently: painted over that, the lid edge cuts through the iris as a fold. Here the eyeballs are
    taken out and each opening is closed with a smooth patch, so the drawn eye lies on one smooth surface (it is
    then set back into the face following the drawn eye's own outline)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = V.astype(float); F = F.astype(int)
    boxes = []
    for row in eye_box:
        ox, ix, ty, by, cxe, cye = row
        boxes.append((min(ox, ix) - 0.12, max(ox, ix) + 0.12, by - 0.12, ty + 0.12))

    def in_box(P):
        m = np.zeros(len(P), bool)
        for x0, x1, y0, y1 in boxes:
            m |= (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
        return m
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    nc, lab = connected_components(A, directed=False)
    used = np.zeros(len(V), bool); used[F.ravel()] = True
    drop = np.zeros(len(V), bool)
    for c in range(nc):
        mem = (lab == c) & used
        if 0 < mem.sum() < 0.08 * used.sum() and in_box(V[mem]).mean() > 0.9 and (V[mem, 2] > -0.6).all():
            drop |= mem
    F = F[~drop[F].any(1)]
    # openings left in the skin inside the eye boxes
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = ue[cnt == 1]
    bnd = bnd[in_box(0.5 * (V[bnd[:, 0]] + V[bnd[:, 1]]))]
    nb = {}
    for a, b in bnd:
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    seen = set(); loops = []
    for st in list(nb):
        if st in seen or len(nb[st]) != 2:
            continue
        loop = [st]; seen.add(st); prev = None; cur = st
        while True:
            nxt = [x for x in nb[cur] if x != prev and len(nb.get(x, [])) == 2]
            if not nxt:
                break
            n_ = nxt[0]
            if n_ == st:
                break
            if n_ in seen:
                loop = None; break
            loop.append(n_); seen.add(n_); prev, cur = cur, n_
        if loop and len(loop) >= 5:
            loops.append(loop)
    newV = [V]; newF = [F]; nfl = {k: [v] for k, v in flags.items()}; off = len(V)
    filled = 0
    for loop in loops:
        L = np.array(loop); P = V[L]
        cen = P.mean(0)
        if not in_box(cen[None])[0]:
            continue
        # orientation: the new faces must face the same way as the skin around (judged by +z, the front)
        rings = [L]
        for t in (0.7, 0.42, 0.18):
            R = cen + (P - cen) * t
            newV.append(R); rings.append(np.arange(off, off + len(L))); off += len(L)
            for k_, v in flags.items():
                nfl[k_].append(np.zeros(len(L), v.dtype))
        newV.append(cen[None]); ci = off; off += 1
        for k_, v in flags.items():
            nfl[k_].append(np.zeros(1, v.dtype))
        fs = []
        n = len(L)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for i in range(n):
                j = (i + 1) % n
                fs += [[r0[i], r0[j], r1[i]], [r1[i], r0[j], r1[j]]]
        r = rings[-1]
        for i in range(n):
            fs.append([r[i], r[(i + 1) % n], ci])
        fs = np.array(fs)
        allV = np.concatenate(newV)
        fn = np.cross(allV[fs[:, 1]] - allV[fs[:, 0]], allV[fs[:, 2]] - allV[fs[:, 0]])
        if fn[:, 2].sum() < 0:
            fs = fs[:, ::-1]
        newF.append(fs); filled += 1
    V2 = np.concatenate(newV); F2 = np.concatenate(newF)
    # relax the whole eye area (the lid rims and the patch) into one smooth surface; the box's border stays
    import scipy.sparse as sp
    e = np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V2), len(V2))).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    w = np.zeros(len(V2))
    for x0, x1, y0, y1 in boxes:
        cxb, cyb = 0.5 * (x0 + x1), 0.5 * (y0 + y1); hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        r = np.maximum(np.abs(V2[:, 0] - cxb) / hx, np.abs(V2[:, 1] - cyb) / hy)
        w = np.maximum(w, np.clip((1.15 - r) / 0.35, 0, 1))
    w[V2[:, 2] < -0.6] = 0
    for _ in range(60):
        avg = (A @ V2) / np.maximum(deg, 1)[:, None]
        V2 = V2 + (avg - V2) * (0.6 * w)[:, None]
    return V2, F2, {k: np.concatenate(v) for k, v in nfl.items()}


def _template(name):
    if name not in _H:
        d = dict(np.load(os.path.join(HEADS, name + ".npz")))
        Vw, Fw, flw = _weld(d["V"].astype(float), d["F"].astype(int), {"ear": d["ear"].astype(bool)})
        if "eye_box" in d and np.isfinite(d["eye_box"]).all():
            Vw, Fw, flw = _fill_eyes(Vw, Fw, flw, np.asarray(d["eye_box"], float))
        Vs, Fs, fl = _loop(Vw, Fw, flw)
        Vs, Fs, fl = _loop(Vs, Fs, fl)
        d["V"], d["F"], d["ear"] = Vs.astype(np.float32), Fs.astype(np.int32), fl["ear"]
        V = d["V"]
        # where the neck ends and the shoulders begin: below the chin the width is smallest, then it widens
        ys = np.arange(-1.05, -2.3, -0.05)
        w = []
        for y in ys:
            b = np.abs(V[:, 1] - y) < 0.04
            w.append(np.ptp(V[b, 0]) if b.sum() > 3 else np.nan)
        w = np.array(w)
        band = (ys < -1.05) & (ys > -1.6) & np.isfinite(w)
        wn = np.nanmedian(w[band]) if band.any() else 0.8
        lo = -1.45
        for y, ww in zip(ys, w):
            if y < -1.2 and np.isfinite(ww) and ww > 1.4 * wn:
                lo = float(y) + 0.05; break
        d["neck_lo"] = lo
        _H[name] = d
    return _H[name]


def template_names():
    return sorted(f[:-4] for f in os.listdir(HEADS) if f.endswith(".npz"))


def drawn_measures(pts):
    """the drawn face's proportions, in eye-to-chin spans: nose and mouth heights, half the eye distance and the
    face's width (skin from outline to outline) at a few heights"""
    pose, path = pts.get("_pose"), pts.get("_path")
    if pose is None or path is None:
        return None
    rgb, _ = texproj.picture(path, 2048)
    k = rgb.shape[1] / pose["shape"][1]
    kp = F_.refined_kp(pose, path) * k
    eR, eL = kp[36:42].mean(0), kp[42:48].mean(0)
    em = 0.5 * (eL + eR); sp = kp[8, 1] - em[1]
    if sp <= 5:
        return None
    mo = 0.5 * (kp[[62, 66]].mean(0) + kp[[48, 54]].mean(0))
    out = {"nose": (kp[30, 1] - em[1]) / sp, "mouth": (mo[1] - em[1]) / sp, "eye_half": abs(eL[0] - eR[0]) / 2 / sp}
    lab = texproj._srgb2lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    sy, sx_ = int(em[1] + 0.35 * sp), int(em[0])
    skin = np.median(lab[max(sy - 6, 0):sy + 7, max(sx_ - 6, 0):sx_ + 7].reshape(-1, 3), 0)
    widths = {}
    for f in (0.4, 0.55, 0.7, 0.85):
        y = int(round(em[1] + f * sp))
        if not (0 <= y < rgb.shape[0]):
            continue
        row = (np.linalg.norm(lab[y, :, 1:] - skin[1:], axis=1) < 22) & (np.abs(lab[y, :, 0] - skin[0]) < 40)
        x0 = int(round(kp[30, 0] if f < 0.6 else mo[0]))
        if not (0 <= x0 < rgb.shape[1]) or not row[x0]:
            continue
        l = x0; g = 0
        while l > 0 and g < 6:
            l -= 1; g = g + 1 if not row[l] else 0
        r = x0; g = 0
        while r < rgb.shape[1] - 1 and g < 6:
            r += 1; g = g + 1 if not row[r] else 0
        widths[f] = max(r - l - 12, 1) / sp
    out["widths"] = widths
    return out


def choose_template(pts, log, sex="f"):
    """the sample head whose proportions are closest to the drawn face's (among the heads of that sex)"""
    names = [n for n in template_names() if str(_template(n).get("sex", "f")) == sex] or template_names()
    m = None
    try:
        m = drawn_measures(pts)
    except Exception as ex:
        _dbg(log, f"drawn measures failed: {ex}")
    if not m:
        return ("VRM1_Constraint_Twist_Sample" if "VRM1_Constraint_Twist_Sample" in names else names[0]), None
    fs = (0.4, 0.55, 0.7, 0.85)
    best = None
    for n in names:
        T = _template(n)
        e = 6.0 * ((float(T["nose_y"]) + m["nose"]) ** 2 + (float(T["mouth_y"]) + m["mouth"]) ** 2)
        wt = np.asarray(T["widths"], float)
        pairs = [(m["widths"][f], wt[i]) for i, f in enumerate(fs) if f in m["widths"] and np.isfinite(wt[i])]
        if len(pairs) >= 2:
            lr = np.log([a / b for a, b in pairs])
            e += float(((lr - lr.mean()) ** 2).sum())          # the outline's shape (round or pointed), not its size
        if best is None or e < best[0]:
            best = (e, n)
    _dbg(log, f"drawn face nose {m['nose']:.2f} mouth {m['mouth']:.2f} widths " +
         " ".join(f"{f}:{w:.2f}" for f, w in m["widths"].items()) + f" -> template {best[1]} ({best[0]:.3f})")
    return best[1], m


def _dbg(log, t):
    if os.environ.get("MF_DEBUG"):
        log("DBG " + t)


def put_head(model, pts, head_c, head_r, skin_srgb, log=print):
    tname, meas = choose_template(pts, log)
    if os.environ.get("MF_HEAD") in template_names():
        tname = os.environ["MF_HEAD"]
    T = _template(tname)
    V0 = T["V"].astype(float).copy(); F0 = T["F"].astype(int); te = T["eyes"].astype(float)
    ear = T["ear"].astype(bool)
    NOSE_Y, MOUTH_Y, NLO = float(T["nose_y"]), float(T["mouth_y"]), float(T["neck_lo"])
    # (the template goes on into the shoulders: only the neck is wanted, it ends inside the generated neck)
    F0 = F0[(V0[F0][:, :, 1] > NLO - 0.08).all(1)]
    # the template's human ears are flattened onto the skull: the character's own ears (elf ears...) are kept
    if ear.any():
        e0 = float(np.abs(V0[ear, 0]).min())
        sg = np.sign(V0[ear, 0])
        V0[ear, 0] = sg * (e0 + (np.abs(V0[ear, 0]) - e0) * 0.15)
    eL, eR, ch = pts["eye_L"], pts["eye_R"], pts["chin"]
    ey = 0.5 * (eL[1] + eR[1])
    span = ey - ch[1]
    if not (0.35 * head_r < span < 1.6 * head_r):
        return False
    P = model.all_pos
    cx = 0.5 * (eL[0] + eR[0])
    if abs(cx - head_c[0]) > 0.12 * head_r:
        cx = head_c[0]
    half = abs(eL[0] - eR[0]) * 0.5
    sx = float(np.clip(half / (abs(te[0, 0]) * span), 0.7, 1.2))
    # the face's width from the drawn outline (the eyes are then moved onto the drawn ones by the bend below)
    if meas and meas.get("widths"):
        fs = (0.4, 0.55, 0.7, 0.85); wt = np.asarray(T["widths"], float)
        rs = [meas["widths"][f] / wt[i] for i, f in enumerate(fs) if f in meas["widths"] and np.isfinite(wt[i]) and wt[i] > 0]
        if rs:
            sx = float(np.clip(np.median(rs), 0.7, 1.25))
    _dbg(log, f"head template {tname} x-scale {sx:.2f}")

    def _front(y):
        b = (np.abs(V0[:, 0]) < 0.05) & (np.abs(V0[:, 1] - y) < 0.03) & (V0[:, 2] > -0.6)
        return np.array([0.0, y, float(V0[b, 2].max()) if b.any() else 0.0])
    lm3 = {"nose": _front(NOSE_Y), "mouth": _front(MOUTH_Y), "chin": _front(-1.0)}
    mh = float(T.get("mouth_half", 0.25))
    for k_, sx_ in (("mouth_l", -1.0), ("mouth_r", 1.0)):
        q = np.array([sx_ * mh, MOUTH_Y])
        j_ = np.argmin(np.where(V0[:, 2] > -0.6, np.hypot(V0[:, 0] - q[0], V0[:, 1] - q[1]), 1e9))
        lm3[k_] = np.array([q[0], q[1], V0[j_, 2]])
    # turn the template like the drawn face (judged by the nose tip), at most 12 deg
    ez_ = float(te[:, 2].mean())
    th = 0.0
    key = "nose" if "nose" in pts else ("mouth" if "mouth" in pts else None)
    if key:
        dep = lm3[key][2] - ez_
        if dep > 0.15:
            th = float(np.clip(np.arcsin(np.clip((pts[key][0] - cx) / (span * sx) / dep, -0.45, 0.45)), -0.21, 0.21))

    def _rot(Q):
        Q = np.array(Q, float).reshape(-1, 3).copy()
        x, z = Q[:, 0].copy(), Q[:, 2] - ez_
        Q[:, 0] = x * np.cos(th) + z * np.sin(th)
        Q[:, 2] = ez_ - x * np.sin(th) + z * np.cos(th)
        return Q
    # (only the face turns: the skull and the neck stay with the body - blend by how far forward a point is)
    wf = np.clip((V0[:, 2] + 1.1) / 0.7, 0, 1) * np.clip((V0[:, 1] - NLO) / 0.4, 0, 1)
    if abs(th) > 1e-3:
        Vr = _rot(V0)
        V0 = V0 + (Vr - V0) * wf[:, None]
        te = _rot(te)
        lm3 = {k: _rot(v)[0] for k, v in lm3.items()}
    lm2 = {k: (float(v[0]), float(v[1])) for k, v in lm3.items()}
    if "eye_box" in T and np.isfinite(T["eye_box"]).all():
        eb = np.asarray(T["eye_box"], float).copy()
        if abs(th) > 1e-3:
            # (turned with the face: x of each point moves by its depth; the eyes sit near the turning depth)
            pass
        lm2["eye_box"] = eb
    band = (np.abs(P[:, 0] - cx) < 0.6 * half) & (P[:, 1] < ey + 0.05 * span) & (P[:, 1] > ey - 0.3 * span)
    if band.sum() < 10:
        return False
    z_face = float(np.percentile(P[band, 2], 90))
    zt_mid = float(np.max(V0[(np.abs(V0[:, 0]) < 0.3) & (V0[:, 1] < 0.05) & (V0[:, 1] > -0.3) & (V0[:, 2] > -0.6), 2]))
    sz = 0.5 * (1.0 + sx)
    W = np.stack([cx + V0[:, 0] * span * sx, ey + V0[:, 1] * span, z_face + (V0[:, 2] - zt_mid) * span * sz], 1)
    # the outline: at each height the face is as wide as the drawn face there (round cheeks stay round, a soft
    # chin stays soft); only the face part, the skull is fitted to the hair below
    if meas and meas.get("widths"):
        fs = [f for f in (0.4, 0.55, 0.7, 0.85) if f in meas["widths"]]
        wt = dict(zip((0.4, 0.55, 0.7, 0.85), np.asarray(T["widths"], float)))
        rf = [(f, meas["widths"][f] / (wt[f] * sx)) for f in fs if np.isfinite(wt[f]) and wt[f] > 0]
        if len(rf) >= 2:
            fy = np.array([-f for f, _ in rf])[::-1]; rv = np.clip(np.array([r for _, r in rf]), 0.85, 1.15)[::-1]
            rr0 = np.interp(V0[:, 1], fy, rv)
            g = wf * np.clip((0.1 - V0[:, 1]) / 0.3, 0, 1)
            W[:, 0] = cx + (W[:, 0] - cx) * (1 + (rr0 - 1) * g)
            _dbg(log, "outline fit " + " ".join(f"{f}:{r:.2f}" for f, r in rf))
    # bend the face part onto the drawn eyes, nose, mouth and chin (the skull and neck do not bend)
    src, dst = [], []
    for k_, tp in (("eye_L", (te[0, 0], te[0, 1])), ("eye_R", (te[1, 0], te[1, 1])), ("nose", lm2["nose"]),
                   ("mouth", lm2["mouth"]), ("chin", lm2["chin"]), ("mouth_l", lm2["mouth_l"]), ("mouth_r", lm2["mouth_r"])):
        if k_ not in pts:
            continue
        if k_.startswith("eye") and (te[0, 0] > 0) != (eL[0] > eR[0]):
            tp = (-tp[0], tp[1])
        b = np.array([cx + tp[0] * span * sx, ey + tp[1] * span])
        src.append(b); dst.append(np.clip(np.asarray(pts[k_][:2], float) - b, -0.22 * span, 0.22 * span))
    # the eye openings: the template's eye white outline onto the drawn one (so the drawn eye fills the 3-D opening
    # instead of running over onto the lids)
    if False and "eye_open" in pts and "eye_box" in lm2:
        for o, row in zip(pts["eye_open"], (lm2["eye_box"][1], lm2["eye_box"][0])):
            ox, ix, ty, by, cxe, cye = row
            l_t, r_t = min(ox, ix), max(ox, ix)
            for tp, dp in (((l_t, cye), o[0]), ((r_t, cye), o[1]), ((cxe, ty), o[2]), ((cxe, by), o[3])):
                b = np.array([cx + tp[0] * span * sx, ey + tp[1] * span])
                src.append(b); dst.append(np.clip(np.asarray(dp[:2], float) - b, -0.22 * span, 0.22 * span))
    if len(src) >= 3:
        from scipy.interpolate import RBFInterpolator
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.stack([cx + 1.25 * span * np.cos(ang), ey - 0.45 * span + 0.95 * span * np.sin(ang)], 1)
        A = np.concatenate([np.array(src), ring]); D = np.concatenate([np.array(dst), np.zeros((len(ring), 2))])
        f_ = RBFInterpolator(A / span, D / span, kernel="thin_plate_spline", smoothing=1e-4)
        dd = f_(W[:, :2] / span) * span
        rr = np.hypot((W[:, 0] - cx) / span, (W[:, 1] - (ey - 0.45 * span)) / span)
        W[:, :2] += dd * (wf * np.clip((1.4 - rr) / 0.3, 0, 1))[:, None]

    # ---- the generated head around it: colours, hair colour, its surface seen from the head's middle
    from scipy.spatial import cKDTree
    Ps, _, Cs = texproj.sample_colours(model, 300000)
    Ls = texproj._srgb2lab(np.clip(Cs, 0, 1))
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    top = (np.linalg.norm((Ps - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps[:, 1] > head_c[1] + 0.6 * head_r)
    hl = np.median(Ls[top], 0) if top.sum() > 30 else None
    tree = cKDTree(Ps)
    hc = np.array([cx, ey + 0.1 * span, z_face + (-0.9 - zt_mid) * span * sz])     # the skull's middle
    # the template's skull (back and top) is set just inside the generated head's surface in the same direction
    # (that surface is the hair there), so the hair sits on the skull with nothing showing through
    wsk = np.clip(np.maximum((-V0[:, 2] - 0.7) / 0.6, (V0[:, 1] - 0.45) / 0.3), 0, 1) * np.clip((V0[:, 1] + 0.9) / 0.3, 0, 1)
    D0 = Ps - hc; R0 = np.linalg.norm(D0, axis=1); U0 = D0 / (R0[:, None] + 1e-12)
    near_head = R0 < 2.6 * span
    ut = cKDTree(U0[near_head]); R0h = R0[near_head]
    Dw = W - hc; Rw = np.linalg.norm(Dw, axis=1); Uw = Dw / (Rw[:, None] + 1e-12)
    idxs = ut.query_ball_point(Uw, 0.1)
    r_old = np.array([np.percentile(R0h[i], 25) if len(i) >= 3 else np.nan for i in idxs])
    ok = np.isfinite(r_old) & (wsk > 0)
    target = np.where(ok, 0.96 * np.nan_to_num(r_old), Rw)
    Rn = Rw + (target - Rw) * wsk
    # (and never out of the generated surface anywhere behind the face: a skull bulging through the hair)
    cap = np.isfinite(r_old) & (V0[:, 2] < -0.5) & (V0[:, 1] > -0.2) & (Rn > 0.97 * np.nan_to_num(r_old, nan=1e9))   # (the skull only, not the jaw)
    Rn[cap] = 0.97 * r_old[cap]
    # (the generated surface is lumpy and the hair layered: the radii are smoothed over the template's surface,
    #  or the skull would come out as spikes between the locks)
    try:
        import scipy.sparse as _sp
        ee = np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]])
        A_ = _sp.coo_matrix((np.ones(len(ee) * 2), (np.r_[ee[:, 0], ee[:, 1]], np.r_[ee[:, 1], ee[:, 0]])),
                            shape=(len(W), len(W))).tocsr()
        A_.data[:] = 1.0
        deg = np.asarray(A_.sum(1)).ravel()
        movable = wsk > 0
        for _ in range(40):
            avg = (A_ @ Rn) / np.maximum(deg, 1)
            Rn = np.where(movable & (deg > 0), 0.5 * Rn + 0.5 * avg, Rn)
        cap2 = np.isfinite(r_old) & (V0[:, 2] < -0.5) & (V0[:, 1] > -0.2)
        Rn = np.where(cap2, np.minimum(Rn, 0.99 * np.nan_to_num(r_old, nan=1e9)), Rn)
    except Exception as ex:
        _dbg(log, f"skull smoothing failed: {ex}")
    W = hc + Uw * Rn[:, None]
    # ---- the neck: fitted to the generated neck where it goes on into the body
    neck = (V0[:, 1] < NLO + 0.2) & (V0[:, 1] > NLO + 0.03)
    y_bot = W[neck, 1].min() if neck.any() else W[np.unique(F0), 1].min()
    if neck.any():
        nc = W[neck][:, [0, 2]].mean(0)
        sl = (np.abs(Ps[:, 1] - (y_bot + 0.15 * span)) < 0.08 * span) & (np.linalg.norm(Ps[:, [0, 2]] - nc, axis=1) < 1.2 * span)
        _dbg(log, f"neck slab {int(sl.sum())} y_bot {(y_bot - ey) / span:.2f}")
        if sl.sum() > 20:
            ab = np.linalg.norm(Ls[sl][:, 1:] - sk[1:], axis=1) < 25
            q = Ps[sl][ab] if ab.sum() > 12 else Ps[sl]
            # (the neck's middle: halfway between its sides, not the mean of what was found - hair or a hand on one
            #  side would pull it over)
            nh = Ps[sl]
            if hl is not None:
                nh = nh[np.linalg.norm(Ls[sl][:, 1:] - hl[1:], axis=1) > 18]
            nh = nh[np.abs(nh[:, 0] - nc[0]) < 0.9 * span] if len(nh) else nh
            r_side = None
            if len(nh) > 12:
                x3, x97 = np.percentile(nh[:, 0], 3), np.percentile(nh[:, 0], 97)
                r_side = 0.5 * (x97 - x3)
                zf_ = np.percentile(nh[np.abs(nh[:, 0] - 0.5 * (x3 + x97)) < 0.3 * r_side, 2], 95) if (np.abs(nh[:, 0] - 0.5 * (x3 + x97)) < 0.3 * r_side).sum() > 3 else np.median(nh[:, 2])
                onc = np.array([0.5 * (x3 + x97), zf_ - r_side])
            else:
                onc = q[:, [0, 2]].mean(0)
            r_neck = float(np.percentile(np.linalg.norm(q[:, [0, 2]] - onc, axis=1), 35))
            tn = W[neck][np.abs(W[neck, 1] - (y_bot + 0.15 * span)) < 0.1 * span]
            if len(tn) > 5:
                r_t = float(np.median(np.linalg.norm(tn[:, [0, 2]] - nc, axis=1)))
                k = np.clip((NLO + 0.38 - V0[:, 1]) / 0.2, 0, 1)    # (fully on the old neck below the jaw)
                # (the generated "neck" there may include a choker or the hair: only a moderate change)
                s_ = float(np.clip(0.97 * r_neck / max(r_t, 1e-6), 0.85, 1.25))
                if r_side is not None:
                    # (inside what is round the neck there - a choker, a collar - with a little room)
                    s_ = float(np.clip(min(s_, 0.85 * r_side / max(r_t, 1e-6)), 0.6, 1.25))
                rel = W[:, [0, 2]] - nc
                newxz = onc + rel * s_
                W[:, [0, 2]] += (newxz - W[:, [0, 2]]) * k[:, None]
                _dbg(log, f"neck r_old {r_neck / span:.3f} r_tmpl {r_t / span:.3f}")
    # below that the template widens into the shoulders: there it is kept a plain tube going on down into the
    # body (no ragged end showing above a choker or the collar)
    if neck.any():
        nc2 = W[neck][:, [0, 2]].mean(0)
        rn = np.linalg.norm(W[neck][:, [0, 2]] - nc2, axis=1)
        dirs = W[neck][:, [0, 2]] - nc2
        low = V0[:, 1] < NLO + 0.03
        if low.any():
            rel = W[low][:, [0, 2]] - nc2
            rl = np.linalg.norm(rel, axis=1, keepdims=True) + 1e-12
            # the neck's radius in that direction
            ang_n = np.arctan2(dirs[:, 1], dirs[:, 0]); ang_l = np.arctan2(rel[:, 1], rel[:, 0])
            j = np.argmin(np.abs(np.angle(np.exp(1j * (ang_l[:, None] - ang_n[None, :])))), 1)
            rmax = 0.92 * rn[j][:, None]          # (its end a little inside: it disappears into the old neck)
            W[np.where(low)[0][:, None], [0, 2]] = nc2 + rel / rl * np.minimum(rl, rmax)
        y_bot = W[np.unique(F0), 1].min()
    y_cut = y_bot + 0.2 * span      # (the old neck overlaps the new one's lower end and hides it)
    # ---- normals of the whole head (so the painted face and the rest meet without a shading seam)
    fn = np.cross(W[F0[:, 1]] - W[F0[:, 0]], W[F0[:, 2]] - W[F0[:, 0]])
    N = np.zeros_like(W)
    for k in range(3):
        np.add.at(N, F0[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if (np.einsum("ij,ij->i", N, W - hc) > 0).mean() < 0.5:
        F0 = F0[:, ::-1]; N = -N
    # round the lips' shading: the small lip shapes catch the light as a pale band over the drawn mouth; their
    # normals follow the face around them instead
    mz = (np.abs(V0[:, 0]) < mh + 0.12) & (np.abs(V0[:, 1] - MOUTH_Y) < 0.12) & (V0[:, 2] > -0.6)
    if mz.any():
        from scipy.spatial import cKDTree as _KDm
        tm = _KDm(W)
        for i_ in np.where(mz)[0]:
            nb = tm.query_ball_point(W[i_], 0.18 * span)
            n_ = N[nb].mean(0)
            N[i_] = n_ / (np.linalg.norm(n_) + 1e-12)
    # ---- remove the generated head's skin: skin coloured surface of the head that does not stick out of the new
    # head (ears, horns stick out and stay), and the generated face's own eyes, nose, mouth near the new face
    used = np.unique(F0)
    ht = cKDTree(W[used])
    removed = 0
    for p in model.prims:
        if p.material is not None:
            nm = model.materials[p.material].get("name", "")
            if nm.startswith("tmpl_") or nm == "orb":
                continue
        Fp = p.idx.reshape(-1, 3)
        if not len(Fp):
            continue
        c = p.pos[Fp].mean(1)
        inh = (c[:, 1] > y_cut) & (np.linalg.norm(c - hc, axis=1) < 2.4 * span)
        cand = np.where(inh)[0]
        if not len(cand):
            continue
        dist, nn = ht.query(c[cand]); nn = used[nn]
        sd = np.einsum("ij,ij->i", c[cand] - W[nn], N[nn])            # + outside the new head
        _, sn = tree.query(c[cand]); lab = Ls[sn]
        skinish = (np.linalg.norm(lab[:, 1:] - sk[1:], axis=1) < 22) & (np.abs(lab[:, 0] - sk[0]) < 35)
        hairish = (np.linalg.norm(lab[:, 1:] - hl[1:], axis=1) < 18) if hl is not None else np.zeros(len(cand), bool)
        sticks_out = sd > 0.18 * span
        # (the character's own ears: skin standing out sideways beside the head at eye height)
        sticks_out |= (np.abs(c[cand, 0] - cx) > 0.95 * span * sx) & (c[cand, 1] < ey + 0.8 * span) & (c[cand, 1] > ey - 0.75 * span) & (wf[nn] < 0.9)
        front = (wf[nn] > 0.5) & (c[cand, 1] > ey - 1.05 * span)
        kill = (skinish & ~sticks_out) | (front & ~hairish & (sd > -0.15 * span) & (sd < 0.12 * span))
        # (in front of the lower face - the old chin and jaw where the new face is smaller - nothing but hair stays:
        #  left there they float as loose bits beside the new chin)
        lowf = (c[cand, 1] < ey - 0.3 * span) & (c[cand, 1] > ey - 1.0 * span) & (np.abs(c[cand, 0] - cx) < 0.95 * span * sx) & \
               (c[cand, 2] > hc[2])
        kill |= lowf & ~hairish & (sd > -0.1 * span)
        # (the generator's own lashes and eye corners just outside the new face: dark specks beside the eyes)
        de = np.minimum(np.hypot(c[cand, 0] - eL[0], c[cand, 1] - eL[1]), np.hypot(c[cand, 0] - eR[0], c[cand, 1] - eR[1]))
        kill |= (de < 0.55 * span) & (lab[:, 0] < sk[0] - 40) & ~hairish & (c[cand, 2] > hc[2])
        # (under the chin only skin-like bits: a choker or a collar there stays)
        under = (c[cand, 1] <= ey - 1.0 * span) & (c[cand, 1] > ey - 1.25 * span) & (np.abs(c[cand, 0] - cx) < 0.75 * span * sx) & \
                (c[cand, 2] > hc[2]) & (np.linalg.norm(lab[:, 1:] - sk[1:], axis=1) < 35)
        kill |= under & ~hairish & (sd > -0.1 * span)
        # (inside the new head nothing can be seen; it goes too unless it is hair, which may come through it)
        kill |= (sd < -0.02 * span) & ~hairish & (c[cand, 1] > ey - 1.05 * span)   # (not round the neck: a choker stays)
        if kill.any():
            k_ = np.zeros(len(Fp), bool); k_[cand[kill]] = True
            p.idx = Fp[~k_].reshape(-1).astype(np.uint32); removed += int(kill.sum())
    # ---- the fringe: where the drawing shows the eyes but the generated hair hangs over them, the strands are
    # lifted (their tips most, nothing at the forehead) until the eyes are free as in the drawing
    try:
        _lift_fringe(model, pts, Ps, Ls, hl, tree, W, wf, te, span, log)
    except Exception as ex:
        _dbg(log, f"fringe lift failed: {ex}")
    # ---- check from the front: what covers the new face? Bits of the old face left in front of it are removed;
    # hair over the eyes is measured and reported
    rr_ = np.hypot((V0[:, 0]) / 1.0, (V0[:, 1] + 0.45) / 1.05)
    probe = np.where((wf > 0.5) & (rr_ < 1.3) & (V0[:, 2] > -0.6))[0]
    eyez = np.where((wf > 0.95) & (np.min(np.hypot(V0[:, None, 0] - te[None, :, 0], V0[:, None, 1] - te[None, :, 1]), 1) < 0.25))[0]
    stats = {}
    from scipy.spatial import cKDTree as _KDp
    ptree = _KDp(W[probe][:, :2])
    for p in model.prims:
        if p.material is not None:
            nm = model.materials[p.material].get("name", "")
            if nm.startswith("tmpl_") or nm == "orb":
                continue
        Fp = p.idx.reshape(-1, 3)
        if not len(Fp):
            continue
        A_, B_, C_ = p.pos[Fp[:, 0]], p.pos[Fp[:, 1]], p.pos[Fp[:, 2]]
        lo_ = np.minimum(np.minimum(A_, B_), C_); hi_ = np.maximum(np.maximum(A_, B_), C_)
        box = (hi_[:, 0] > W[probe, 0].min()) & (lo_[:, 0] < W[probe, 0].max()) & (hi_[:, 1] > W[probe, 1].min()) & \
              (lo_[:, 1] < W[probe, 1].max()) & (hi_[:, 2] > W[probe, 2].min())
        fi = np.where(box)[0]
        if not len(fi):
            continue
        _, sn = tree.query(((A_ + B_ + C_) / 3)[fi]); labf = Ls[sn]
        hairf = (np.linalg.norm(labf[:, 1:] - hl[1:], axis=1) < 18) if hl is not None else np.zeros(len(fi), bool)
        # in front of the new face: the nearest point of the face (seen from the front) lies behind the bit
        cc_ = ((A_ + B_ + C_) / 3)[fi]
        dxy, ji = ptree.query(cc_[:, :2])
        cover = (dxy < 0.04 * span) & (cc_[:, 2] > W[probe[ji], 2] + 0.003 * span)
        # (skin-like or dark bits only: an earring or a choker in front of the cheek stays)
        loose = (np.linalg.norm(labf[:, 1:] - sk[1:], axis=1) < 40) | (labf[:, 0] < sk[0] - 40)
        # (below the nose, in the middle of the face, no hair hangs in front of it: there a "hair" coloured bit is the
        #  generator's own shaded chin or lips)
        lowmid = (V0[probe[ji], 1] < NOSE_Y - 0.05) & (V0[probe[ji], 1] > -1.02) & (np.abs(V0[probe[ji], 0]) < 0.9)
        kill = cover & ((~hairf & loose) | lowmid)
        if os.environ.get("MF_DEBUG_PT"):
            q = np.array([float(x) for x in os.environ["MF_DEBUG_PT"].split(",")])
            h_ = np.where(np.linalg.norm(cc_[:, :2] - q[:2], axis=1) < 0.006)[0]
            for i_ in h_[:4]:
                _dbg(log, f"chk z {cc_[i_, 2]:.4f} probe z {W[probe[ji[i_]], 2]:.4f} dxy {dxy[i_] / span:.3f} hair {hairf[i_]} loose {loose[i_]} lab {np.round(labf[i_], 1).tolist()} sk {np.round(sk, 1).tolist()}")
        if kill.any():
            k_ = np.zeros(len(Fp), bool); k_[fi[kill]] = True
            p.idx = Fp[~k_].reshape(-1).astype(np.uint32)
            stats["bits"] = stats.get("bits", 0) + int(kill.sum())
    if os.environ.get("MF_DEBUG_PT"):
        q = np.array([float(x) for x in os.environ["MF_DEBUG_PT"].split(",")])
        for pi_, p in enumerate(model.prims):
            Fp = p.idx.reshape(-1, 3)
            if not len(Fp):
                continue
            c = p.pos[Fp].mean(1)
            hit = np.where(np.linalg.norm(c[:, :2] - q[:2], axis=1) < 0.006)[0]
            if len(hit):
                _dbg(log, f"pt prim {pi_} faces {len(hit)} z {np.round(c[hit, 2], 4).tolist()[:6]}")
    # hair over the eyes, seen from the front
    covered = 0
    if len(eyez):
        from scipy.spatial import cKDTree as _KD
        allp = []
        for p in model.prims:
            if p.material is not None and model.materials[p.material].get("name", "").startswith("tmpl_"):
                continue
            Fp = p.idx.reshape(-1, 3)
            if len(Fp):
                allp.append(p.pos[Fp].mean(1))
        if allp:
            cc = np.concatenate(allp)
            t2 = _KD(cc[:, :2])
            for v in eyez:
                ii = t2.query_ball_point(W[v, :2], 0.03 * span)
                if ii and (cc[ii, 2] > W[v, 2] + 0.01 * span).any():
                    covered += 1
    model._face_check = {"old_bits_removed": stats.get("bits", 0), "eye_hidden": covered / max(len(eyez), 1)}
    log(f"顔チェック: 顔の前に残っていた元の顔の破片 {stats.get('bits', 0)} 面を除去 / 目が髪で隠れている割合 {100 * covered / max(len(eyez), 1):.0f}%")
    # ---- materials: the face part painted with the drawing, the rest plain skin
    front_v = V0[:, 2] > -0.75
    ff = front_v[F0].all(1)
    uv, img = None, None
    try:
        pts = dict(pts); pts["_hair_lab"] = hl
        uv, img = F_._landmark_texture(V0, te, pts, skin_srgb, log, lm2)
    except Exception as ex:
        _dbg(log, f"head texture failed: {ex}")
    skin_rgb = tuple(int(round(c * 255)) for c in np.clip(skin_srgb, 0, 1))

    def _mat(name, im):
        b = io.BytesIO(); im.save(b, "PNG")
        model.image_bytes.append(b.getvalue()); model.images.append({"mimeType": "image/png"})
        tex = {"source": len(model.images) - 1}
        if model.samplers:
            tex["sampler"] = 0
        model.textures.append(tex)
        model.materials.append({"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": len(model.textures) - 1},
                                                                       "metallicFactor": 0.0, "roughnessFactor": 0.8}})
        return len(model.materials) - 1

    def _prim(Fsel, mat, uvs):
        u_ = np.unique(Fsel); re = -np.ones(len(W), int); re[u_] = np.arange(len(u_))
        pr = glb.Prim(); pr.pos = W[u_].astype(np.float32); pr.nrm = N[u_].astype(np.float32)
        pr.uv = uvs[u_].astype(np.float32); pr.idx = re[Fsel].reshape(-1).astype(np.uint32); pr.material = mat
        model.prims.append(pr)
    if uv is not None and img is not None and ff.any():
        Ff = F0[ff]
        try:
            Ff = _eyes_3d(model, W, N, Ff, uv, img, pts.get("_kpc"), span, skin_srgb, _mat, log)
        except Exception as ex:
            import traceback; traceback.print_exc()
            _dbg(log, f"3d eyes failed: {ex}")
        # smooth shading over the face (game faces are shaded like one soft surface; small dents of the sample,
        # its nostrils and the bending show up as spots and smudges otherwise)
        try:
            from scipy.spatial import cKDTree as _KDs
            fv = np.unique(Ff); fv = fv[wf[fv] > 0.3]
            tks = _KDs(W[fv])
            nbrs = tks.query_ball_point(W[fv], 0.1 * span)
            Ns = np.array([N[fv[nb]].mean(0) for nb in nbrs])
            Ns /= np.linalg.norm(Ns, axis=1, keepdims=True) + 1e-12
            N[fv] = 0.15 * N[fv] + 0.85 * Ns
            N[fv] /= np.linalg.norm(N[fv], axis=1, keepdims=True) + 1e-12
        except Exception as ex:
            _dbg(log, f"normal smoothing failed: {ex}")
        _prim(Ff, _mat("tmpl_face", img), uv)
        rest = F0[~ff]
    else:
        rest = F0
    if len(rest):
        _prim(rest, _mat("tmpl_head", Image.new("RGB", (4, 4), skin_rgb)), np.full((len(W), 2), 0.5))
    model._face_marks = {"eye_L": np.array([eL[0], eL[1], z_face]), "eye_R": np.array([eR[0], eR[1], z_face]),
                         "chin_y": float(ch[1])}
    model._head_fit = {"W": W, "V0": V0, "span": span, "lm2": lm2, "te": te, "cx": cx, "ey": ey, "sx": sx}
    _dbg(log, f"head turned {np.degrees(th):.1f} deg, cut at {(y_cut - ey) / span:.2f}")
    log(f"頭の肌をアニメ調3Dモデルの頭で作り直しました(元の頭の肌 {removed} 面を置き換え、髪はそのまま)")
    return True


def _lift_fringe(model, pts, Ps, Ls, hl, tree, W, wf, te, span, log):
    if hl is None or "eye_boxes" not in pts:
        return
    pose, path = pts.get("_pose"), pts.get("_path")
    rgb, _ = texproj.picture(path, max(pose["shape"][:2]))
    lab_pic = texproj._srgb2lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    p0 = model.prims[0]
    for p in model.prims:
        if p.material is None or not model.materials[p.material].get("name", "").startswith(("tmpl_", "orb")):
            if len(p.pos) > len(p0.pos):
                p0 = p
    if p0.material is not None and model.materials[p0.material].get("name", "").startswith(("tmpl_", "orb")):
        return
    P = p0.pos
    _, nn = tree.query(P)
    vhair = np.linalg.norm(Ls[nn][:, 1:] - hl[1:], axis=1) < 20
    face_front = W[wf > 0.9]
    total_moved = 0
    for lo, hi, (plo, phi) in pts["eye_boxes"]:
        # grid over the eye: is it hair in the drawing? is it covered by hair in 3-D?
        gx = np.linspace(lo[0], hi[0], 14); gy = np.linspace(lo[1], hi[1], 10)
        GX, GY = np.meshgrid(gx, gy)
        px = np.linspace(plo[0], phi[0], 14); py = np.linspace(phi[1], plo[1], 10)   # (picture y goes down)
        PX, PY = np.meshgrid(px, py)
        ix = np.clip(PY.round().astype(int), 0, rgb.shape[0] - 1); jx = np.clip(PX.round().astype(int), 0, rgb.shape[1] - 1)
        pic_hair = np.linalg.norm(lab_pic[ix, jx][..., 1:] - hl[1:], axis=-1) < 25
        # the eye surface's depth there (the new face)
        from scipy.spatial import cKDTree as _KD
        ft = _KD(face_front[:, :2]); _, fi = ft.query(np.stack([GX.ravel(), GY.ravel()], 1))
        zf = face_front[fi, 2].reshape(GX.shape)
        # hair vertices hanging in front of the eye where the drawing shows the eye
        inbox = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]) & vhair
        if not inbox.any():
            continue
        cand = np.where(inbox)[0]
        ci = np.clip(((P[cand, 0] - lo[0]) / (hi[0] - lo[0]) * 13).round().astype(int), 0, 13)
        cj = np.clip(((P[cand, 1] - lo[1]) / (hi[1] - lo[1]) * 9).round().astype(int), 0, 9)
        infront = P[cand, 2] > zf[cj, ci] - 0.02 * span
        bad = infront & ~pic_hair[cj, ci]
        if bad.sum() < 3:
            continue
        lift = float(hi[1] + 0.03 * span - P[cand[bad], 1].min())
        x0, x1 = P[cand[bad], 0].min(), P[cand[bad], 0].max()
        top = hi[1] + 0.9 * span
        # smooth field: full lift for strands over the eye, fading out sideways and towards the forehead
        wx = np.clip(1 - np.maximum(np.maximum(x0 - P[:, 0], P[:, 0] - x1), 0) / (0.25 * span), 0, 1)
        wy = np.clip((top - P[:, 1]) / (top - (hi[1] - 0.0 * span)), 0, 1)
        wz = (P[:, 2] > zf.min() - 0.05 * span) & (P[:, 1] > lo[1] - 0.2 * span) & (P[:, 1] < top)
        w = wx * np.minimum(wy, 1.0) * wz * vhair
        # the tips (lowest points) rise by the whole lift, points higher up less, so the strand gets shorter
        dy = lift * w * np.clip((top - P[:, 1]) / max(top - P[cand[bad], 1].min(), 1e-6), 0, 1)
        P[:, 1] += dy
        # (and a little back, so a lifted tip lies on the forehead rather than standing in the air)
        P[:, 2] -= 0.25 * dy
        total_moved += int((dy > 1e-6).sum())
    p0.pos = P
    if total_moved:
        log(f"目にかかっていた前髪を、絵と同じく目が見えるように持ち上げました({total_moved} 点)")


def _eyes_3d(model, W, N, Ff, uv, img, kpc, span, skin_srgb, make_mat, log):
    """Eyes with depth, as on a game model: inside the drawn lash line the face is set back into a socket (smoothly,
    deepest at the iris), so the eye lies inside the lids instead of being painted flat on the cheek's surface;
    from the front it is the drawing unchanged."""
    if kpc is None:
        return Ff
    from scipy import ndimage as nd
    im = np.asarray(img).astype(float) / 255
    h, w_ = im.shape[:2]
    lab = texproj._srgb2lab(im.reshape(-1, 3)).reshape(im.shape)
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    yy, xx = np.mgrid[0:h, 0:w_]
    depth_map = np.zeros((h, w_))
    for ids in (range(36, 42), range(42, 48)):
        q = kpc[list(ids)]
        cx_, cy_ = q.mean(0); rx = (q[:, 0].max() - q[:, 0].min()) * 0.75 + 2; ry = max(q[:, 1].max() - q[:, 1].min(), 0.4 * rx) * 1.3 + 2
        ell = ((xx - cx_) / rx) ** 2 + ((yy - cy_) / ry) ** 2 < 1
        notskin = np.linalg.norm(lab - sk, axis=-1) > 12
        lash = lab[..., 0] < 30
        inside = nd.binary_fill_holes(nd.binary_closing(ell & notskin & ~lash, iterations=2))
        lbl, n = nd.label(inside)
        if n == 0:
            continue
        big = np.argmax(nd.sum(inside, lbl, range(1, n + 1))) + 1
        m = nd.binary_fill_holes(lbl == big)
        if m.sum() < 30:
            continue
        # depth: 0 at the lash line, most in the middle (a bowl the shape of the opening)
        dt = nd.distance_transform_edt(m)
        depth_map = np.maximum(depth_map, np.sqrt(dt / max(dt.max(), 1e-6)))
    if depth_map.max() <= 0:
        return Ff
    depth_map = nd.gaussian_filter(depth_map, 5.0)
    vs = np.unique(Ff)
    pix = np.clip((uv[vs] * [w_, h]).astype(int), 0, [w_ - 1, h - 1])
    d = depth_map[pix[:, 1], pix[:, 0]]
    n_ = np.array([0, 0, 1.0])
    W[vs] -= (0.07 * span * d)[:, None] * n_
    # normals again where the face moved
    fn = np.cross(W[Ff[:, 1]] - W[Ff[:, 0]], W[Ff[:, 2]] - W[Ff[:, 0]])
    Nn = np.zeros_like(W)
    for k in range(3):
        np.add.at(Nn, Ff[:, k], fn)
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
    if (np.einsum("ij,ij->i", Nn[vs], N[vs]) < 0).mean() > 0.5:
        Nn = -Nn
    mv = vs[d > 1e-3]
    N[mv] = Nn[mv]
    log("目を立体にしました(まぶたの内側にくぼませた目)")
    return Ff

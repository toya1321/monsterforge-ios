"""Mesh -> normalised mesh -> joints -> skinned + animated GLB."""
import math, time
import numpy as np
from . import glb, rig, anims


def orient_matrix(yaw_steps=0, up="y"):
    R = np.eye(3)
    if up == "z":      # Z-up file -> Y-up
        R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    elif up == "-z":
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    elif up == "-y":
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    a = math.radians(90 * (yaw_steps % 4))
    Y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return Y @ R


def load_normalised(path, yaw_steps=0, up="y", height=1.0, mirror=False):
    m = glb.read_glb(path)
    R = orient_matrix(yaw_steps, up)
    if mirror:          # some generators hand back a left-right mirrored model
        R = np.diag([-1.0, 1, 1]) @ R
    m.transform(R)
    P = m.all_pos
    lo, hi = P.min(0), P.max(0)
    s = height / max(hi[1] - lo[1], 1e-9)
    t = -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * s
    m.transform(np.eye(3), t, s)
    return m


def tris(m):
    return [(p.pos, p.idx.reshape(-1, 3).astype(np.int64)) for p in m.prims]


def guess(m, kind, wings, tail):
    prims = tris(m)
    P = np.concatenate([p for p, _ in prims]); offs = np.cumsum([0] + [len(p) for p, _ in prims])
    F = np.concatenate([f + offs[i] for i, (_, f) in enumerate(prims)])
    mk = rig.symmetrize(rig.guess_markers(P, F, kind, wings, tail))
    if kind == "humanoid":
        # a ball held in a hand looks like the end of the arm: guess again without it
        try:
            from . import orb
            balls = orb.detect_in_mesh(P, F, mk)
            if balls:
                fc = P[F].mean(1); keep = np.ones(len(F), bool); H = P[:, 1].max() - P[:, 1].min()
                for c, r in balls:
                    keep &= np.linalg.norm(fc - c, axis=1) > r + 0.008 * H
                mk2 = rig.symmetrize(rig.guess_markers(P, F[keep], kind, wings, tail))
                for k in mk2:
                    if k.startswith(("shoulder_", "elbow_", "wrist_", "hand_")):
                        mk[k] = mk2[k]
        except Exception:
            pass
    return mk


def _hold_balls(m, markers, skel, names, W, log):
    """a ball held in a hand moves rigidly with that hand, and so do the fingers around it"""
    from . import orb
    Tr = tris(m)
    P = np.concatenate([t[0] for t in Tr]); offs = np.cumsum([0] + [len(t[0]) for t in Tr])
    F = np.concatenate([t[1].astype(np.int64) + offs[i] for i, t in enumerate(Tr)])
    H = P[:, 1].max() - P[:, 1].min()
    body = [names.index(n) for n in ("Chest", "Spine", "Neck", "Hips", "Head") if n in names]
    for c, r in orb.detect_in_mesh(P, F, markers):
        side = "Left" if c[0] > 0 else "Right"
        if side + "Hand" not in names:
            continue
        hb = names.index(side + "Hand"); n = 0
        for k, p in enumerate(m.prims):
            d = p.pos - c; dl = np.linalg.norm(d, axis=1)
            Jk, Wk = W[k]
            dom = Jk[np.arange(len(Jk)), Wk.argmax(1)]
            ball = dl < r + 0.01 * H
            fingers = (dl < r + 0.035 * H) & (d[:, 2] / np.maximum(dl, 1e-9) > -0.35) & np.isin(dom, body)
            fix = ball | fingers
            if fix.any():
                Jk = Jk.copy(); Wk = Wk.copy()
                Jk[fix] = 0; Wk[fix] = 0; Jk[fix, 0] = hb; Wk[fix, 0] = 1
                W[k] = (Jk, Wk); n += int(fix.sum())
        log(f"手に持った玉を{'左' if side == 'Left' else '右'}手と一緒に動くようにしました({n} 点)")


def skirt_masks(m, skel, n_orig):
    """skirt cloth follows the hips (thighs a little), never the shins/feet; generated legs follow only their own leg"""
    names = [b["name"] for b in skel]; masks = []
    for i, p in enumerate(m.prims):
        mk = np.ones(len(skel))
        mname = m.materials[p.material].get("name") if p.material is not None and p.material < len(m.materials) else None
        if mname == "mf_orb":
            pass
        elif mname == "legs_pelvis":
            for j, n in enumerate(names):
                mk[j] = 1.0 if n in ("Hips", "LeftUpperLeg", "RightUpperLeg") else 0.0
        elif mname == "legs_under":
            for j, n in enumerate(names):
                mk[j] = 1.0 if n in ("Hips", "Spine") else (0.3 if n.endswith("UpperLeg") else 0.0)
        elif mname != "legs_skin":
            for j, n in enumerate(names):
                if n.endswith(("LowerLeg", "Foot")):
                    mk[j] = 0.0
                elif n.endswith("UpperLeg"):
                    mk[j] = 0.35
        else:
            both = p.pos[:, 0].min() < -0.02 and p.pos[:, 0].max() > 0.02      # one mesh for both legs + crotch
            side = "Left" if p.pos[:, 0].mean() > 0 else "Right"
            for j, n in enumerate(names):
                leg = n.endswith(("UpperLeg", "LowerLeg", "Foot", "Toes"))
                mk[j] = 1.0 if (n == "Hips" or (leg and (both or n.startswith(side)))) else 0.0
        masks.append(mk)
    return masks


def build(m, markers, kind, wings, tail, out_path, height, log=print, res=96, skirt=False, n_orig=None):
    t0 = time.time()
    skel = rig.build_skeleton(markers, kind, wings, tail)
    log(f"骨 {len(skel)} 本")
    masks = skirt_masks(m, skel, n_orig if n_orig is not None else len(m.prims)) if (skirt and kind == "humanoid") else None
    T = tris(m)
    W = rig.skin_weights(T, skel, res=res, log=log, prim_masks=masks)
    names = [b["name"] for b in skel]
    if kind == "humanoid":
        try:
            _hold_balls(m, markers, skel, names, W, log)
        except Exception as ex:
            log(f"(玉の重み付けはスキップ: {ex})")
    log(f"ウェイト計算 {time.time() - t0:.1f} 秒")
    clips = anims.make_clips(skel, kind, wings, tail, height, skirt)
    glb.write_glb(out_path, m, skel, W, clips)
    log(f"書き出し完了: モーション {len(clips)} 種類 ({', '.join(c['name'] for c in clips)})")
    return skel, clips


def smooth(m, level=1):
    """Taubin smoothing (no shrinking) of the generator's voxel-step surface. UV seams stay welded by position."""
    it = {0: 0, 1: 4, 2: 10, 3: 20}.get(int(level), 0)
    if not it:
        return m
    from scipy import sparse
    P = np.concatenate([p.pos for p in m.prims]); offs = np.cumsum([0] + [len(p.pos) for p in m.prims])
    F = np.concatenate([p.idx.reshape(-1, 3).astype(np.int64) + offs[i] for i, p in enumerate(m.prims)])
    ext = (P.max(0) - P.min(0)).max()
    key = np.round(P / (ext * 1e-5)).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.reshape(-1)
    n = wid.max() + 1
    W = np.zeros((n, 3)); np.add.at(W, wid, P); W /= np.bincount(wid, minlength=n)[:, None]
    e = np.concatenate([wid[F[:, [0, 1]]], wid[F[:, [1, 2]]], wid[F[:, [2, 0]]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    # open borders (thin cloth edges, feather tips) stay where they are
    Ac = sparse.coo_matrix((np.ones(len(e)), (np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1]))), shape=(n, n)).tocsr()
    bnd = np.zeros(n, bool)
    Ac.sum_duplicates(); r, c = Ac.nonzero(); once = np.asarray(Ac[r, c]).ravel() == 1
    bnd[r[once]] = True; bnd[c[once]] = True
    for _ in range(it):
        for lam in (0.5, -0.53):
            L = (A @ W) / deg[:, None] - W
            L[bnd] = 0
            W = W + lam * L
    newP = W[wid]
    for i, p in enumerate(m.prims):
        p.pos = newP[offs[i]:offs[i + 1]]
    recompute_normals(m)
    return m


def recompute_normals(m):
    """smooth vertex normals shared across UV seams (toon shading shows every normal kink)"""
    P = np.concatenate([p.pos for p in m.prims]); offs = np.cumsum([0] + [len(p.pos) for p in m.prims])
    F = np.concatenate([p.idx.reshape(-1, 3).astype(np.int64) + offs[i] for i, p in enumerate(m.prims)])
    ext = (P.max(0) - P.min(0)).max()
    _, wid = np.unique(np.round(P / (ext * 1e-5)).astype(np.int64), axis=0, return_inverse=True); wid = wid.reshape(-1)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros((wid.max() + 1, 3))
    for c in range(3):
        np.add.at(N, wid[F[:, c]], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    out = N[wid]
    for i, p in enumerate(m.prims):
        p.nrm = out[offs[i]:offs[i + 1]]
    return m


def flatten_nose(m, head_centre, head_r, strength=40):
    """The generator gives the face its own nose bump, which never sits exactly under the nose of the drawing
    painted over it (the drawn nose ends up beside the bump). Anime faces carry the nose in the drawing, so
    the bump is pressed down to a gentle rise."""
    P = np.concatenate([p.pos for p in m.prims])
    c = np.asarray(head_centre, float); r = head_r
    # below the eyes and above the mouth, near the middle (the fringe above must not be taken for it)
    box = (np.abs(P[:, 0] - c[0]) < 0.15 * r) & (P[:, 1] < c[1] - 0.4 * r) & (P[:, 1] > c[1] - 0.8 * r) \
        & (P[:, 2] > c[2])
    if box.sum() < 20:
        return None
    tip = P[box][np.argmax(P[box][:, 2])]
    # the cheeks around the nose: the face surface the bump stands on (a smooth quadratic fit)
    dx = P[:, 0] - tip[0]; dy = P[:, 1] - tip[1]
    zone = (np.abs(P[:, 0] - c[0]) < 0.5 * r) & (P[:, 1] < c[1] - 0.2 * r) & (P[:, 1] > c[1] - 1.0 * r) & (P[:, 2] > c[2] + 0.1 * r)
    # front-most surface only (not hair behind, not the inside of the mouth)
    # (the nose ends just under its tip: the mouth and chin below are not part of it)
    syl = np.where(dy > 0, 0.45, 0.16)
    ring = zone & (np.hypot(dx / 0.34, dy / syl) > r) & (np.hypot(dx / 0.5, dy / (syl + 0.15)) < r)
    if ring.sum() > 30:
        X = P[ring]
        # keep the front-most point in each little column (the skin, not hair strands behind)
        key = np.round((X[:, :2] - c[:2]) / (0.03 * r)).astype(int)
        order = np.lexsort((-X[:, 2], key[:, 1], key[:, 0]))
        ks = key[order]; first = np.ones(len(ks), bool); first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        X = X[order][first]
        u = (X[:, 0] - c[0]) / r; v = (X[:, 1] - c[1]) / r
        A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)
        coef, *_ = np.linalg.lstsq(A, X[:, 2], rcond=None)
        uu = (P[:, 0] - c[0]) / r; vv = (P[:, 1] - c[1]) / r
        fitz = np.stack([np.ones_like(uu), uu, vv, uu * uu, uu * vv, vv * vv], 1) @ coef
        d = np.hypot(dx / 0.34, dy / syl) / r          # 0 at the tip, 1 at the ring
        w = np.clip((1.0 - d) / 0.35, 0, 1)              # full inside, fading out towards the ring
        # (a lock of the fringe hanging in front of the face is far above the cheeks: left alone)
        above = zone & (P[:, 2] > fitz) & ((P[:, 2] < fitz + 0.22 * r) | (dy < 0.2 * r)) & (w > 0)
        newz = P[:, 2].copy()
        newz[above] = fitz[above] + (P[above, 2] - fitz[above]) * (1 - 0.92 * w[above])
        k = 0
        for p in m.prims:
            n = len(p.pos); p.pos = p.pos.copy(); p.pos[:, 2] = newz[k:k + n]; k += n
        recompute_normals(m)
    smooth_region(m, tip, 0.22 * r, 10, shrink=False)
    return tip


def add_nose(m, tip, head_r, height=0.06):
    """a small anime nose exactly where the drawing has its nose: a soft ridge from between the eyes down to
    the tip, and a short drop below it (moved by position, so the face piece and the head stay joined)"""
    tip = np.asarray(tip, float); r = head_r
    for p in m.prims:
        P = p.pos
        dx = (P[:, 0] - tip[0]) / r; dy = (P[:, 1] - tip[1]) / r
        near = (np.abs(dx) < 0.3) & (dy > -0.25) & (dy < 0.55) & (P[:, 2] > tip[2] - 0.35 * r)
        if not near.any():
            continue
        sy = np.where(dy > 0, 0.26, 0.06)             # long bridge above, short drop below
        sx = np.where(dy > 0, 0.05 + 0.03 * np.clip(dy / 0.26, 0, 1), 0.065)
        h = height * np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
        h *= np.where(dy > 0, 1 - 0.6 * np.clip(dy / 0.4, 0, 1), 1.0)   # the bridge fades towards the eyes
        P = P.copy(); P[near, 2] += h[near] * r
        p.pos = P
    recompute_normals(m)
    return m


def smooth_region(m, centre, radius, iters=15, shrink=False, regions=None):
    """extra smoothing that fades out at the radius (a clean face surface for toon shading).
    regions: several (centre, radius) smoothed together in one pass"""
    from scipy import sparse
    P = np.concatenate([p.pos for p in m.prims]); offs = np.cumsum([0] + [len(p.pos) for p in m.prims])
    F = np.concatenate([p.idx.reshape(-1, 3).astype(np.int64) + offs[i] for i, p in enumerate(m.prims)])
    ext = (P.max(0) - P.min(0)).max()
    _, wid = np.unique(np.round(P / (ext * 1e-5)).astype(np.int64), axis=0, return_inverse=True); wid = wid.reshape(-1)
    n = wid.max() + 1
    W = np.zeros((n, 3)); np.add.at(W, wid, P); W /= np.bincount(wid, minlength=n)[:, None]
    e = np.concatenate([wid[F[:, [0, 1]]], wid[F[:, [1, 2]]], wid[F[:, [2, 0]]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    if regions:
        wgt = np.zeros((n, 1))
        for c_, r_ in regions:
            wgt = np.maximum(wgt, np.clip(1.5 - np.linalg.norm(W - np.asarray(c_), axis=1) / r_, 0, 1)[:, None])
    else:
        wgt = np.clip(1.5 - np.linalg.norm(W - np.asarray(centre), axis=1) / radius, 0, 1)[:, None]
    for _ in range(iters):
        for lam in ((0.5,) if shrink else (0.5, -0.53)):     # shrink: plain Laplacian, flattens bumps
            W = W + lam * wgt * ((A @ W) / deg[:, None] - W)
    newP = W[wid]
    for i, p in enumerate(m.prims):
        p.pos = newP[offs[i]:offs[i + 1]]
    recompute_normals(m)
    return m


def face_shape(m, marks, head_r, nose_x=None, log=print):
    """The whole face given the 3-D shape of anime characters: the median face of five anime 3-D models
    (VRoid samples A/B/C and the VRM 1.0 sample by pixiv, Alicia Solid by Dwango), stored as its distance from
    a point inside the head in every direction (so the sides of the face, round the eyes and the cheeks, are
    part of it - not only the front). Fitted to the drawn eyes and chin; every point of the face's surface moves
    along that direction onto the template, fading out toward the ears, the forehead under the fringe and the
    neck. Hair in front of the face is left where it is; the drawn face moves with the surface."""
    import os
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator
    d = np.load(os.path.join(os.path.dirname(__file__), "assets", "face_radial.npz"))
    AZ, EL, R, PIV = d["AZ"], d["EL"], d["R"].copy(), d["PIV"]
    have = ~np.isnan(R)
    if have.sum() < 100:
        return False
    idx = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    Rf = R[tuple(idx)]
    # weight inside the template: 1 well inside its coverage, fading over the last few cells
    din = ndimage.distance_transform_edt(have)
    Wmap = np.clip((din - 1) / 6.0, 0, 1)
    fR = RegularGridInterpolator((EL, AZ), Rf, bounds_error=False, fill_value=None)
    fW = RegularGridInterpolator((EL, AZ), Wmap, bounds_error=False, fill_value=0.0)
    eL, eR = np.asarray(marks["eye_L"], float), np.asarray(marks["eye_R"], float)
    eye = 0.5 * (eL + eR); chin_y = float(marks["chin_y"])
    span = eye[1] - chin_y
    r = head_r
    if not (0.35 * r < span < 1.6 * r):
        return False
    P = np.concatenate([p.pos for p in m.prims])
    # the face's middle: where the face is furthest forward between the eyes and the chin (the eye points read
    # from the drawing may sit off to one side; a face is symmetric)
    band = (P[:, 1] < eye[1] - 0.2 * span) & (P[:, 1] > chin_y + 0.2 * span) & (np.abs(P[:, 0] - eye[0]) < 0.5 * r)
    cx = eye[0]
    if band.sum() > 50:
        B_ = P[band]; fr = B_[B_[:, 2] > np.percentile(B_[:, 2], 90)]
        cx = float(np.median(fr[:, 0]))
    zs = []
    for e_ in (eL, eR):
        near_ = P[(np.abs(P[:, 0] - e_[0]) < 0.08 * r) & (np.abs(P[:, 1] - e_[1]) < 0.12 * span)]
        if len(near_) > 5:
            zs.append(np.percentile(near_[:, 2], 95))
    z_eye = float(np.median(zs)) if zs else 0.5 * (eL[2] + eR[2])
    N = np.stack([(P[:, 0] - cx) / span, (P[:, 1] - eye[1]) / span, (P[:, 2] - z_eye) / span], 1) - PIV
    rho = np.linalg.norm(N, axis=1) + 1e-12
    az = np.arctan2(N[:, 0], N[:, 2]); el = np.arcsin(np.clip(N[:, 1] / rho, -1, 1))
    q = np.stack([np.clip(el, EL[0], EL[-1]), np.clip(az, AZ[0], AZ[-1])], 1)
    Rt = fR(q); wt = fW(q)
    inside = (az > AZ[0]) & (az < AZ[-1]) & (el > EL[0]) & (el < EL[-1]) & (N[:, 2] > -0.2)
    wt = np.where(inside, wt, 0.0)
    # the model's own face surface in each direction: the outermost point not far in front of the template
    # (a lock of hair well in front of the face is not the face)
    cand = inside & (wt > 0) & (rho < Rt + 0.18) & (rho > Rt - 0.6)
    if cand.sum() < 200:
        return False
    ia = np.clip(np.round((az - AZ[0]) / (AZ[1] - AZ[0])).astype(int), 0, len(AZ) - 1)
    ie = np.clip(np.round((el - EL[0]) / (EL[1] - EL[0])).astype(int), 0, len(EL) - 1)
    cell = ie * len(AZ) + ia
    top = np.full(len(AZ) * len(EL), -1.0)
    np.maximum.at(top, cell[cand], rho[cand])
    top = top.reshape(len(EL), len(AZ))
    got = top > 0
    if got.sum() < 50:
        return False
    off = np.where(got, Rf - top, 0.0)
    # (smoothed over neighbouring directions: one surface, no steps)
    wsm = ndimage.gaussian_filter(got.astype(float), 1.5)
    off = ndimage.gaussian_filter(off, 1.5) / np.maximum(wsm, 1e-6)
    off = np.clip(off, -0.35, 0.35)
    fO = RegularGridInterpolator((EL, AZ), off, bounds_error=False, fill_value=0.0)
    surf = cand & (rho > top[ie, ia] - 0.12)
    w = np.where(surf, wt, 0.0); w = w * w * (3 - 2 * w)
    drho = fO(q) * w
    newN = N / rho[:, None] * (rho + drho)[:, None]
    newP = (newN + PIV) * span + np.array([cx, eye[1], z_eye])
    dP = newP - P
    dP[w == 0] = 0
    k = 0
    for p in m.prims:
        n = len(p.pos); p.pos = (p.pos + dP[k:k + n]).astype(p.pos.dtype); k += n
    recompute_normals(m)
    smooth_region(m, np.array([cx, eye[1] - 0.4 * span, z_eye - 0.3 * span]), 0.9 * span, 3)
    import os as _os
    if _os.environ.get("MF_DEBUG"):
        log(f"DBG face span={span:.3f} z_eye={z_eye:.3f} moved={int((w > 0).sum())}")
    log(f"顔の立体をアニメ調3Dモデル5体の平均の顔に作り替えました(目のまわり・頬・鼻・口・あご、最大 {np.abs(dP).max() * 100:.1f}cm)")
    return True

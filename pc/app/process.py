"""Mesh -> normalised mesh -> joints -> skinned + animated GLB."""
import math, os, time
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


def build(m, markers, kind, wings, tail, out_path, height, log=print, res=96, skirt=False, n_orig=None, game=None):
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
    if os.environ.get("MF_GAMEDUMP"):
        import pickle
        pickle.dump((m, skel, W, clips), open(os.environ["MF_GAMEDUMP"], "wb"))
    if game:
        try:
            from . import gamemodel
            gamemodel.make(m, skel, W, clips, os.path.join(os.path.dirname(out_path), "game"),
                           target=int(game.get("tris", 10000)), tex_size=int(game.get("tex", 1024)), log=log)
        except Exception as ex:
            import traceback; traceback.print_exc()
            log(f"(ゲーム用モデルの書き出しはスキップ: {ex})")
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
    """The face (from just above the eyes to the chin) given the shape of anime 3-D characters: the median face
    of five game/VRM models (VRoid samples A/B/C and the VRM 1.0 sample by pixiv, Alicia Solid by Dwango),
    measured in the same units on each - across in eye distances, down from the eyes to the chin, depth in
    eye-to-chin spans from the front of the eyes. Laid over this character's drawn eyes and chin, so the eyes
    sit in the face (no bulge in front of the nose bridge), the nose stands out, the mouth and chin fall back."""
    import os
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator
    d = np.load(os.path.join(os.path.dirname(__file__), "assets", "face_profile.npz"))
    U, T, D = d["U"], d["T"], d["D"].copy()
    have = ~np.isnan(D)
    idx = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    Df = D[tuple(idx)]
    f_ = RegularGridInterpolator((T, U), Df, bounds_error=False, fill_value=None)
    eL, eR = np.asarray(marks["eye_L"], float), np.asarray(marks["eye_R"], float)
    eye = 0.5 * (eL + eR); chin_y = float(marks["chin_y"])
    span = eye[1] - chin_y
    r = head_r
    if not (0.35 * r < span < 1.6 * r):
        return False
    edx = abs(eL[0] - eR[0]) * 0.5
    edx = float(np.clip(edx, 0.15 * span, 0.4 * span))
    cx = eye[0] if nose_x is None or abs(nose_x - eye[0]) > 0.15 * r else 0.5 * (eye[0] + nose_x)
    P = np.concatenate([p.pos for p in m.prims])
    # the eye points found on the decal can lie anywhere in the eye's depth: the face's front surface at the
    # eyes is what counts (the front-most surface around each eye)
    zs = []
    for e_ in (eL, eR):
        near_ = P[(np.abs(P[:, 0] - e_[0]) < 0.25 * edx) & (np.abs(P[:, 1] - e_[1]) < 0.12 * span)]
        if len(near_) > 5:
            zs.append(np.percentile(near_[:, 2], 95))
    z_eye = float(np.median(zs)) if zs else 0.5 * (eL[2] + eR[2])
    d_eye = float(f_([[0.0, 1.0]])[0])                    # the map's depth at the eyes' front
    u = (P[:, 0] - cx) / edx; t = (eye[1] - P[:, 1]) / span
    target = z_eye + (f_(np.stack([np.clip(t, T[0], T[-1]), np.clip(u, U[0], U[-1])], 1)) - d_eye) * span
    covered = have[np.clip(np.round((np.clip(t, T[0], T[-1]) - T[0]) / (T[1] - T[0])).astype(int), 0, len(T) - 1),
                   np.clip(np.round((np.clip(u, U[0], U[-1]) - U[0]) / (U[1] - U[0])).astype(int), 0, len(U) - 1)]
    region = (t > -0.35) & (t < 1.08) & (np.abs(u) < 2.4) & (P[:, 2] > z_eye - 0.5 * r)
    if region.sum() < 50:
        return False
    key = np.round((P[:, :2] - P[region, :2].min(0)) / (0.02 * r)).astype(int)
    ri = np.where(region)[0]
    order = ri[np.lexsort((-P[ri, 2], key[ri, 1], key[ri, 0]))]
    ks = key[order]; firsts = np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)]
    grp = np.cumsum(firsts) - 1; top_z = np.full(len(P), -1e9)
    top_z[order] = P[order[firsts], 2][grp]
    surf = region & (P[:, 2] > top_z - 0.08 * r) & covered
    surf &= P[:, 2] < target + 0.15 * span             # (hair hanging well in front of the face is not the face)
    wu = np.clip((2.4 - np.abs(u)) / 0.8, 0, 1)
    wt = np.clip((t + 0.35) / 0.25, 0, 1) * np.clip((1.08 - t) / 0.12, 0, 1)
    w = np.where(surf, wu * wt, 0.0); w = w * w * (3 - 2 * w)
    dz = np.clip(target - P[:, 2], -0.35 * span, 0.35 * span) * w
    k = 0
    for p in m.prims:
        n = len(p.pos); p.pos = p.pos.copy(); p.pos[:, 2] += dz[k:k + n]; k += n
    recompute_normals(m)
    import os as _os
    if _os.environ.get("MF_DEBUG"):
        log(f"DBG face eyeL={np.round(eL,3)} eyeR={np.round(eR,3)} chin={chin_y:.3f} span={span:.3f} edx={edx:.3f}")
    log(f"顔の立体をアニメ調3Dモデル5体の平均の形に合わせました(最大 {np.abs(dz).max() * 100:.1f}cm)")
    return True


def symmetrize_face(model, head_c, head_r, mid_x, eye_y, log=print):
    if os.environ.get("MF_NOSYM"):
        return 0
    """One cheek of the generated face often stands out further than the other in front (a lump beside the eye
    seen from that side). The skin there is set back to the depth the other side's skin has at the mirrored
    place (never brought forward); hair is not touched. Only depth changes, so the front view stays."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    from . import texproj
    head_c = np.asarray(head_c, float)
    prims = [p for p in model.prims if p.material is None or not
             (model.materials[p.material].get("name") or "").startswith(("orb", "tmpl_", "legs_"))]
    if not prims:
        return 0
    Ps_, _, Cs_ = texproj.sample_colours(model, 300000)
    Ls_ = texproj._srgb2lab(np.clip(Cs_, 0, 1)); tr_ = cKDTree(Ps_)
    topm = (np.linalg.norm((Ps_ - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps_[:, 1] > head_c[1] + 0.6 * head_r)
    if topm.sum() < 30:
        return 0
    hl_ = np.median(Ls_[topm], 0)
    hw = 0.8 * head_r
    y0, y1 = eye_y - 1.05 * head_r, eye_y + 0.1 * head_r

    def skin_of(Q):
        _, nn_ = tr_.query(Q)
        lab = Ls_[nn_]
        return (np.linalg.norm(lab[:, 1:] - hl_[1:], axis=1) > 22) & (lab[:, 0] > 50)
    P = np.concatenate([p.pos for p in prims]).astype(float)
    reg = (np.abs(P[:, 0] - mid_x) < hw) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > head_c[2])
    reg[np.where(reg)[0][~skin_of(P[reg])]] = False
    if reg.sum() < 200:
        return 0
    n = 64
    gx = np.linspace(mid_x - hw, mid_x + hw, n); gy = np.linspace(y0, y1, n)
    ix = np.clip(np.round((P[reg, 0] - gx[0]) / (gx[1] - gx[0])).astype(int), 0, n - 1)
    iy = np.clip(np.round((P[reg, 1] - gy[0]) / (gy[1] - gy[0])).astype(int), 0, n - 1)
    Z = np.full((n, n), -np.inf)
    np.maximum.at(Z, (iy, ix), P[reg, 2])
    ok = np.isfinite(Z)
    if ok.sum() < 100:
        return 0
    idx = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    Zf = nd.median_filter(Z[tuple(idx)], 3)
    near_ok = nd.binary_dilation(ok, iterations=2)
    Zm = Zf[:, ::-1]; okm = near_ok[:, ::-1]
    dz = np.where(near_ok & okm, np.clip(Zm - Zf, -0.35 * head_r, 0), 0)
    # (only the side that stands out: the other one is the shape to match and stays as it is)
    right = (gx > mid_x)[None, :].repeat(n, 0)
    if (-dz[right]).sum() >= (-dz[~right]).sum():
        dz[~right] = 0; side_ = "+x"
    else:
        dz[right] = 0; side_ = "-x"
    if os.environ.get("MF_DEBUG"):
        log(f"DBG symmetrize side {side_} mid_x {mid_x:.3f} sums {(-dz[right]).sum():.3f}/{(-dz[~right]).sum():.3f}")
    xx = np.abs(gx - mid_x)[None, :] / hw; yy = (gy[:, None] - y0) / (y1 - y0)
    w = np.clip((xx - 0.1) / 0.15, 0, 1) * np.clip((1 - xx) / 0.15, 0, 1) * np.clip(yy / 0.12, 0, 1) * np.clip((1 - yy) / 0.12, 0, 1)
    dz = nd.gaussian_filter(dz * w, 1.5)
    if np.abs(dz).max() < 0.01 * head_r:
        return 0
    moved = 0
    for p in prims:
        Q = p.pos.astype(float)
        r_ = (np.abs(Q[:, 0] - mid_x) < hw) & (Q[:, 1] > y0) & (Q[:, 1] < y1) & (Q[:, 2] > head_c[2])
        if not r_.any():
            continue
        r_[np.where(r_)[0][~skin_of(Q[r_])]] = False
        ii = np.where(r_)[0]
        if not len(ii):
            continue
        jx = np.clip(np.round((Q[ii, 0] - gx[0]) / (gx[1] - gx[0])).astype(int), 0, n - 1)
        jy = np.clip(np.round((Q[ii, 1] - gy[0]) / (gy[1] - gy[0])).astype(int), 0, n - 1)
        zf = Zf[jy, jx]; d = dz[jy, jx] * (Q[ii, 2] > zf - 0.25 * head_r)
        Q[ii, 2] += d
        mv = np.abs(d) > 1e-4
        moved += int(mv.sum())
        p.pos = Q.astype(np.float32)
        if p.nrm is not None and mv.any():
            F = p.idx.reshape(-1, 3)
            fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
            N = np.zeros_like(Q)
            for k in range(3):
                np.add.at(N, F[:, k], fn)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            sg = np.sign(np.einsum("ij,ij->i", N, p.nrm)); sg[sg == 0] = 1
            ch = np.zeros(len(Q), bool); ch[ii[mv]] = True
            p.nrm[ch] = (N * sg[:, None])[ch].astype(np.float32)
    if moved:
        log(f"片側だけ前に盛り上がっていた頬を、反対側の形に合わせて下げました(最大 {np.abs(dz).max() / head_r * 100:.0f}% 、{moved} 点)")
    return moved

def symmetrize_side_locks(model, head_c, head_r, mid_x, eye_y, log=print):
    """The hair hanging at the sides of the face: if on one side it comes further forward than on the other (over
    the eye's side and the cheek), that side's locks are moved back to where the other side's are. Only depth
    changes, so the front view stays as it is."""
    from scipy.spatial import cKDTree
    from scipy import ndimage as nd
    from . import texproj
    head_c = np.asarray(head_c, float)
    Ps, _, Cs = texproj.sample_colours(model, 300000)
    L = texproj._srgb2lab(np.clip(Cs, 0, 1))
    top = (np.linalg.norm((Ps - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps[:, 1] > head_c[1] + 0.6 * head_r)
    if top.sum() < 30:
        return 0
    hl = np.median(L[top], 0)
    tree = cKDTree(Ps)
    prims = [p for p in model.prims if p.material is None or not
             (model.materials[p.material].get("name") or "").startswith(("orb", "tmpl_", "legs_", "mf_face"))]
    hw = 0.8 * head_r
    y0, y1 = eye_y - 0.9 * head_r, eye_y - 0.05 * head_r     # (below the eyes: the fringe is not a side lock)
    nb = 24
    ys = np.linspace(y0, y1, nb)
    zmax = {1: np.full(nb, np.nan), -1: np.full(nb, np.nan)}
    allv = []
    for p in prims:
        Q = p.pos.astype(float)
        _, nn = tree.query(Q)
        hair = np.linalg.norm(L[nn][:, 1:] - hl[1:], axis=1) < 20
        dx = Q[:, 0] - mid_x
        band = hair & (Q[:, 1] > y0) & (Q[:, 1] < y1) & (np.abs(dx) > 0.55 * hw) & (np.abs(dx) < 1.3 * hw) & (Q[:, 2] > head_c[2])
        allv.append((p, band))
        for sg in (1, -1):
            b = band & (np.sign(dx) == sg)
            if b.any():
                k = np.clip(np.round((Q[b, 1] - y0) / (y1 - y0) * (nb - 1)).astype(int), 0, nb - 1)
                z = zmax[sg]
                for kk, zz in zip(k, Q[b, 2]):
                    if not (zz <= z[kk]):
                        z[kk] = zz
    zp, zn = zmax[1], zmax[-1]
    ok = np.isfinite(zp) & np.isfinite(zn)
    if ok.sum() < 6:
        return 0
    diff = np.where(ok, zp - zn, 0.0)
    diff = nd.gaussian_filter1d(diff, 1.5)
    moved = 0
    for sg in (1, -1):
        dz = np.clip(sg * diff, 0, 0.5 * head_r)            # how much further forward this side is
        if dz.max() < 0.05 * head_r:
            continue
        for p, band in allv:
            Q = p.pos.astype(float)
            dx = Q[:, 0] - mid_x
            sel = (np.sign(dx) == sg) & (Q[:, 1] > y0 - 0.2 * head_r) & (Q[:, 1] < y1 + 0.2 * head_r) & (np.abs(dx) > 0.3 * hw)
            _, nn = tree.query(Q[sel])
            hair = np.linalg.norm(L[nn][:, 1:] - hl[1:], axis=1) < 20
            ii = np.where(sel)[0][hair]
            if not len(ii):
                continue
            d = np.interp(Q[ii, 1], ys, dz)
            wx = np.clip((np.abs(dx[ii]) - 0.3 * hw) / (0.2 * hw), 0, 1)
            wy = np.clip((Q[ii, 1] - (y0 - 0.2 * head_r)) / (0.2 * head_r), 0, 1) * np.clip(((y1 + 0.2 * head_r) - Q[ii, 1]) / (0.2 * head_r), 0, 1)
            wz = np.clip((Q[ii, 2] - head_c[2]) / (0.3 * head_r), 0, 1)        # front part of the lock only
            Q[ii, 2] -= d * wx * wy * wz
            p.pos = Q.astype(np.float32)
            moved += int((d * wx * wy * wz > 1e-4).sum())
        log(f"顔の横の髪が片側だけ前に出ていたので、反対側と同じ位置まで下げました(最大 {dz.max() / head_r * 100:.0f}%)")
    return moved


def even_face_sides(model, head_c, head_r, mid_x, eye_y, log=print):
    """Seen from one side the generated face can have a lump between the eye and the cheek: there the head is
    wider than on the other side (a lock of hair merged into the cheek). For each height and depth near the
    front of the face, the side reaching further out is pulled in to the other side's width, the outer part most
    and nothing at the middle of the face."""
    from scipy import ndimage as nd
    head_c = np.asarray(head_c, float)
    prims = [p for p in model.prims if p.material is None or not
             (model.materials[p.material].get("name") or "").startswith(("orb", "tmpl_", "legs_"))]
    P = np.concatenate([p.pos for p in prims]).astype(float)
    zf = float(np.percentile(P[(np.abs(P[:, 0] - mid_x) < 0.3 * head_r) & (np.abs(P[:, 1] - eye_y) < 0.3 * head_r), 2], 98))
    y0, y1 = eye_y - 0.7 * head_r, eye_y + 0.2 * head_r
    z0, z1 = zf - 0.55 * head_r, zf + 0.05 * head_r
    ny, nz = 18, 12
    gy = np.linspace(y0, y1, ny); gz = np.linspace(z0, z1, nz)
    band = (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1) & (np.abs(P[:, 0] - mid_x) < 1.3 * head_r)
    iy = np.clip(np.round((P[band, 1] - y0) / (y1 - y0) * (ny - 1)).astype(int), 0, ny - 1)
    iz = np.clip(np.round((P[band, 2] - z0) / (z1 - z0) * (nz - 1)).astype(int), 0, nz - 1)
    dx = P[band, 0] - mid_x
    ext = {}
    for sg in (1, -1):
        E = np.full((ny, nz), np.nan)
        m = np.sign(dx) == sg
        for a in range(ny):
            for b in range(nz):
                q = np.abs(dx[m & (iy == a) & (iz == b)])
                if len(q) >= 3:
                    E[a, b] = np.percentile(q, 97)
        ext[sg] = E
    both = np.isfinite(ext[1]) & np.isfinite(ext[-1])
    if both.sum() < 20:
        return 0
    moved = 0
    tot = {sg: np.clip(np.where(both, ext[sg] - ext[-sg], 0.0), 0, None).sum() for sg in (1, -1)}
    for sg in ((1,) if tot[1] >= tot[-1] else (-1,)):          # (the side that sticks out; the other is the shape)
        over = np.where(both, ext[sg] - ext[-sg], 0.0)
        over = np.clip(over, 0, 0.35 * head_r)
        over[over < 0.04 * head_r] = 0           # (small differences are the drawing's own asymmetry)
        over = nd.gaussian_filter(over, 1.0)
        if over.max() < 0.03 * head_r:
            continue
        tgt = np.where(both, ext[-sg], np.nan)
        for p in prims:
            Q = p.pos.astype(float)
            d = Q[:, 0] - mid_x
            sel = (np.sign(d) == sg) & (Q[:, 1] > y0) & (Q[:, 1] < y1) & (Q[:, 2] > z0) & (Q[:, 2] < z1)
            if not sel.any():
                continue
            ii = np.where(sel)[0]
            fy = (Q[ii, 1] - y0) / (y1 - y0) * (ny - 1); fz = (Q[ii, 2] - z0) / (z1 - z0) * (nz - 1)
            ov = nd.map_coordinates(over, [fy, fz], order=1)
            tg = nd.map_coordinates(np.nan_to_num(tgt, nan=1.0), [fy, fz], order=1)
            ad = np.abs(d[ii])
            # (outer part pulled in most: from 0 at 40% of the target width to the full amount at the target)
            w = np.clip((ad - 0.4 * tg) / (0.6 * tg + 1e-9), 0, 1)
            # (fade out at the ends of the band)
            w *= np.clip((Q[ii, 1] - y0) / (0.15 * head_r), 0, 1) * np.clip((y1 - Q[ii, 1]) / (0.15 * head_r), 0, 1)
            w *= np.clip((Q[ii, 2] - z0) / (0.15 * head_r), 0, 1)
            # (only surface turned to the side: the eye and the front of the cheek face forward and stay)
            if p.nrm is not None:
                w *= np.clip((np.abs(p.nrm[ii, 0]) - 0.45) / 0.3, 0, 1)
            new_ad = ad - ov * w
            Q[ii, 0] = mid_x + sg * np.maximum(new_ad, 0.3 * ad)
            mv = np.abs(Q[ii, 0] - p.pos[ii, 0]) > 1e-4
            moved += int(mv.sum())
            p.pos = Q.astype(np.float32)
        log(f"顔の横の盛り上がり(片側だけ外に張り出していた目の横から頬)を、反対側の幅に合わせました(最大 {over.max() / head_r * 100:.0f}%)")
    if moved and True:
        for p in prims:
            if p.nrm is None:
                continue
            Q = p.pos.astype(float); F = p.idx.reshape(-1, 3)
            fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
            N = np.zeros_like(Q)
            for k in range(3):
                np.add.at(N, F[:, k], fn)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            near = (Q[:, 1] > y0) & (Q[:, 1] < y1) & (Q[:, 2] > z0)
            sg_ = np.sign(np.einsum("ij,ij->i", N, p.nrm)); sg_[sg_ == 0] = 1
            p.nrm[near] = (N * sg_[:, None])[near].astype(np.float32)
    return moved


def mirror_cheek(model, head_c, head_r, mid_x, eye_y, log=print):
    """Face and hair apart, as on a game model. On the side where a lock of hair has grown into the cheek (a
    lump beside the eye seen from that side), the parts standing in front of where the other side's surface is
    are cut away, and the other side's cheek and side surface - shape and colours, mirrored - are put in their
    place, so that side looks like the mirror image of the natural side. The drawn face (eyes, nose, mouth)
    is not touched."""
    from scipy import ndimage as nd
    from . import glb
    head_c = np.asarray(head_c, float)

    def usable(p):
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        return not nm.startswith(("orb", "tmpl_", "legs_"))
    prims = [p for p in model.prims if usable(p)]
    allP = np.concatenate([p.pos for p in prims]).astype(float)
    y0, y1 = eye_y - 0.75 * head_r, eye_y + 0.3 * head_r
    a0, a1 = 0.3 * head_r, 1.15 * head_r                # |x| range: beside the eyes out to the side of the head
    zc = head_c[2]
    # which side reaches out further in front (the lump)
    band = (allP[:, 1] > y0) & (allP[:, 1] < y1) & (allP[:, 2] > zc)
    ny, na = 40, 34
    def zmap(sg):
        Z = np.full((ny, na), -np.inf)
        m = band & (np.sign(allP[:, 0] - mid_x) == sg)
        ad = np.abs(allP[m, 0] - mid_x)
        k = (ad > a0) & (ad < a1)
        iy = np.clip(((allP[m, 1][k] - y0) / (y1 - y0) * (ny - 1)).round().astype(int), 0, ny - 1)
        ia = np.clip(((ad[k] - a0) / (a1 - a0) * (na - 1)).round().astype(int), 0, na - 1)
        np.maximum.at(Z, (iy, ia), allP[m, 2][k])
        return Z
    Zp, Zn = zmap(1), zmap(-1)
    both = np.isfinite(Zp) & np.isfinite(Zn)
    if both.sum() < 50:
        return 0
    # (the lump side reaches out further sideways near the front: compare the widths at each height and depth)
    zf = float(np.percentile(allP[(np.abs(allP[:, 0] - mid_x) < 0.3 * head_r) & (np.abs(allP[:, 1] - eye_y) < 0.3 * head_r), 2], 98))
    wb = band & (allP[:, 2] > zf - 0.55 * head_r) & (allP[:, 2] < zf + 0.05 * head_r) & (allP[:, 1] < eye_y + 0.2 * head_r)
    iyw = np.clip(((allP[:, 1] - y0) / (y1 - y0) * 17).round().astype(int), 0, 17)
    izw = np.clip(((allP[:, 2] - (zf - 0.55 * head_r)) / (0.6 * head_r) * 11).round().astype(int), 0, 11)
    W = {}
    for sg in (1, -1):
        A = np.full((18, 12), np.nan); m = wb & (np.sign(allP[:, 0] - mid_x) == sg)
        for a in range(18):
            for b in range(12):
                q = np.abs(allP[m & (iyw == a) & (izw == b), 0] - mid_x)
                if len(q) >= 3:
                    A[a, b] = np.percentile(q, 97)
        W[sg] = A
    bw = np.isfinite(W[1]) & np.isfinite(W[-1])
    bad = 1 if np.clip(W[1] - W[-1], 0, None)[bw].sum() >= np.clip(W[-1] - W[1], 0, None)[bw].sum() else -1
    if os.environ.get("MF_DEBUG"):
        log(f"DBG mirror_cheek bad side {bad}")
    # the natural side's width at each height and depth (filled where empty, a little smoothed)
    Wg = W[-bad].copy()
    okg = np.isfinite(Wg)
    if okg.sum() < 20:
        return 0
    idx = nd.distance_transform_edt(~okg, return_distances=False, return_indices=True)
    Wg = nd.gaussian_filter(Wg[tuple(idx)], 0.7)
    from scipy.spatial import cKDTree as _KDc
    from . import texproj as _tp
    Ps_, _, Cs_ = _tp.sample_colours(model, 250000)
    Ls_ = _tp._srgb2lab(np.clip(Cs_, 0, 1)); trc = _KDc(Ps_)
    topm = (np.linalg.norm((Ps_ - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps_[:, 1] > head_c[1] + 0.6 * head_r)
    hl_ = np.median(Ls_[topm], 0) if topm.sum() > 30 else None

    def jewel(Q):        # gold, gems: not hair, not skin, coloured or bright
        if hl_ is None:
            return np.zeros(len(Q), bool)
        _, nn = trc.query(Q); lab = Ls_[nn]
        hair = np.linalg.norm(lab[:, 1:] - hl_[1:], axis=1) < 25
        hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
        return ~hair & (np.linalg.norm(lab[:, 1:], axis=1) > 25) & ((hue > 60) & (hue < 300))
    zlo = zf - 0.55 * head_r
    yb0, yb1 = eye_y - 0.45 * head_r, eye_y + 0.2 * head_r       # (above the earrings, up to the eyes top)
    margin = 0.03 * head_r
    cut = copied = 0
    for p in prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        F = p.idx.reshape(-1, 3)
        if not len(F) or nm == "mf_face":
            continue
        c = p.pos[F].mean(1).astype(float)
        dx = c[:, 0] - mid_x; ad = np.abs(dx)
        reg = (c[:, 1] > yb0) & (c[:, 1] < yb1) & (c[:, 2] > zlo) & (c[:, 2] < zf + 0.05 * head_r) & (ad < 1.3 * head_r)
        fy = np.clip((c[:, 1] - y0) / (y1 - y0) * 17, 0, 17); fz = np.clip((c[:, 2] - zlo) / (0.6 * head_r) * 11, 0, 11)
        wg = nd.map_coordinates(Wg, [fy, fz], order=1)
        # fade at the band's ends: inside them nothing is cut or copied
        # (the whole outer layer of that side goes, the mirrored outer layer replaces it: no remnants in between)
        kill = reg & (np.sign(dx) == bad) & (ad > wg - 0.18 * head_r)
        if kill.any():
            jk = np.where(kill)[0]; kill[jk[jewel(c[jk])]] = False
        src = reg & (np.sign(dx) == -bad) & (ad > wg - 0.18 * head_r)
        if src.any():
            js = np.where(src)[0]; src[js[jewel(c[js])]] = False
        if src.any():
            Fs = F[src]
            u = np.unique(Fs); re = -np.ones(len(p.pos), int); re[u] = np.arange(len(u))
            V = p.pos[u].astype(float).copy(); V[:, 0] = 2 * mid_x - V[:, 0]
            off = len(p.pos)
            p.pos = np.concatenate([p.pos, V.astype(np.float32)])
            if p.nrm is not None:
                Nn = p.nrm[u].copy(); Nn[:, 0] *= -1; p.nrm = np.concatenate([p.nrm, Nn])
            if p.uv is not None:
                p.uv = np.concatenate([p.uv, p.uv[u]])
            for attr in ("uv1", "tan", "col"):
                a_ = getattr(p, attr, None)
                if a_ is not None:
                    setattr(p, attr, np.concatenate([a_, a_[u]]))
            # (copies only where the bad side has been cut or has nothing as far out: no double layers)
            NF = (re[Fs] + off)[:, ::-1]
            F = np.concatenate([F[~kill], NF])
            copied += len(NF)
        else:
            F = F[~kill]
        cut += int(kill.sum())
        # tidy that side: the cut leaves loose shreds of hair and skin (small pieces no longer joined to anything
        # bigger); they go. Then the edges along the cut are smoothed a little.
        if len(F):
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            nv = len(p.pos)
            rows = np.repeat(np.arange(len(F)), 3)
            VF = coo_matrix((np.ones(len(rows)), (F.reshape(-1), rows)), shape=(nv, len(F))).tocsr()
            A = (VF.T @ VF).tocsr()
            ncomp, lab = connected_components(A, directed=False)
            sizes = np.bincount(lab, minlength=ncomp)
            c2 = p.pos[F].mean(1).astype(float); d2 = c2[:, 0] - mid_x
            near = (c2[:, 1] > yb0 - 0.1 * head_r) & (c2[:, 1] < yb1 + 0.1 * head_r) & (c2[:, 2] > zlo - 0.1 * head_r) & \
                   (np.sign(d2) == bad) & (np.abs(d2) > 0.3 * head_r)
            # (a piece is dropped only if it lies wholly in that area: earrings and locks reaching out of it stay)
            out_cnt = np.bincount(lab, weights=(~near).astype(float), minlength=ncomp)
            drop = near & (sizes[lab] < 40) & (out_cnt[lab] == 0)
            cut += int(drop.sum())
            F = F[~drop]
            # smooth the vertices on open edges in that area (ragged cut edges become smooth curves)
            e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
            ue, cnt = np.unique(e, axis=0, return_counts=True)
            be = ue[cnt == 1]
            if len(be):
                Q = p.pos.astype(float)
                bv = np.unique(be)
                bvn = bv[(Q[bv, 1] > yb0 - 0.1 * head_r) & (Q[bv, 1] < yb1 + 0.1 * head_r) & (np.sign(Q[bv, 0] - mid_x) == bad) &
                         (np.abs(Q[bv, 0] - mid_x) > 0.3 * head_r) & (Q[bv, 2] > zlo - 0.1 * head_r)]
                if len(bvn):
                    isb = np.zeros(nv, bool); isb[bvn] = True
                    keep_e = be[isb[be[:, 0]] & isb[be[:, 1]]]
                    for _ in range(6):
                        acc = np.zeros((nv, 3)); deg = np.zeros(nv)
                        np.add.at(acc, keep_e[:, 0], Q[keep_e[:, 1]]); np.add.at(acc, keep_e[:, 1], Q[keep_e[:, 0]])
                        np.add.at(deg, keep_e[:, 0], 1); np.add.at(deg, keep_e[:, 1], 1)
                        m_ = isb & (deg > 0)
                        Q[m_] = 0.5 * Q[m_] + 0.5 * acc[m_] / deg[m_][:, None]
                    p.pos = Q.astype(np.float32)
        # smooth the rebuilt area as a whole (spiky slivers along the cut lie down), jewellery kept as it is
        if len(F):
            Q = p.pos.astype(float)
            vb = np.unique(F)
            inb_ = (Q[vb, 1] > yb0 - 0.05 * head_r) & (Q[vb, 1] < yb1 + 0.05 * head_r) & (np.sign(Q[vb, 0] - mid_x) == bad) & \
                   (np.abs(Q[vb, 0] - mid_x) > 0.35 * head_r) & (Q[vb, 2] > zlo - 0.05 * head_r)
            mv = vb[inb_]
            if len(mv):
                mv = mv[~jewel(Q[mv])]
                movable = np.zeros(len(Q), bool); movable[mv] = True
                e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
                for it in range(16):
                    for f_ in (0.5, -0.52):
                        acc = np.zeros_like(Q); deg = np.zeros(len(Q))
                        np.add.at(acc, e[:, 0], Q[e[:, 1]]); np.add.at(acc, e[:, 1], Q[e[:, 0]])
                        np.add.at(deg, e[:, 0], 1); np.add.at(deg, e[:, 1], 1)
                        m_ = movable & (deg > 0)
                        Q[m_] += f_ * (acc[m_] / deg[m_][:, None] - Q[m_])
                p.pos = Q.astype(np.float32)
                if p.nrm is not None:
                    fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
                    Nn = np.zeros_like(Q)
                    for kk in range(3):
                        np.add.at(Nn, F[:, kk], fn)
                    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
                    sg_ = np.sign(np.einsum("ij,ij->i", Nn, p.nrm)); sg_[sg_ == 0] = 1
                    p.nrm[movable] = (Nn * sg_[:, None])[movable].astype(np.float32)
        p.idx = F.reshape(-1).astype(np.uint32)
    if cut or copied:
        log(f"髪と顔を分けて、盛り上がっていた側の頬を反対側の頬の左右反転で作り直しました(削除 {cut} 面・反転コピー {copied} 面)")
    return cut


def mirror_side_view(model, head_c, head_r, mid_x, eye_y, log=print):
    """Seen from the side, one side of the face looks clean and the other broken. Everything on the broken side
    that faces sideways (what is seen from that side, little of it from the front) - the side of the eye, the
    cheek, the jaw, the temple and the hair over them - is replaced by the clean side's, mirrored, with its own
    colours. What faces the front (the drawn eyes, nose and mouth, the fringe as seen from the front) stays."""
    from scipy.spatial import cKDTree
    from scipy import ndimage as nd
    from . import texproj as _tp
    head_c = np.asarray(head_c, float)

    def usable(p):
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        return not nm.startswith(("orb", "tmpl_", "legs_"))
    prims = [p for p in model.prims if usable(p)]
    allP = np.concatenate([p.pos for p in prims]).astype(float)
    zf = float(np.percentile(allP[(np.abs(allP[:, 0] - mid_x) < 0.3 * head_r) & (np.abs(allP[:, 1] - eye_y) < 0.3 * head_r), 2], 98))
    # which side is broken: the one reaching further out sideways near the front (as in mirror_cheek)
    y0, y1 = eye_y - 0.75 * head_r, eye_y + 0.3 * head_r
    wb = (allP[:, 1] > y0) & (allP[:, 1] < eye_y + 0.2 * head_r) & (allP[:, 2] > zf - 0.55 * head_r) & (allP[:, 2] < zf + 0.05 * head_r)
    iyw = np.clip(((allP[:, 1] - y0) / (y1 - y0) * 17).round().astype(int), 0, 17)
    izw = np.clip(((allP[:, 2] - (zf - 0.55 * head_r)) / (0.6 * head_r) * 11).round().astype(int), 0, 11)
    W = {}
    for sg in (1, -1):
        A = np.full((18, 12), np.nan); m = wb & (np.sign(allP[:, 0] - mid_x) == sg)
        for a in range(18):
            for b in range(12):
                q = np.abs(allP[m & (iyw == a) & (izw == b), 0] - mid_x)
                if len(q) >= 3:
                    A[a, b] = np.percentile(q, 97)
        W[sg] = A
    bw = np.isfinite(W[1]) & np.isfinite(W[-1])
    if bw.sum() < 20:
        return 0
    bad_w = 1 if np.clip(W[1] - W[-1], 0, None)[bw].sum() >= np.clip(W[-1] - W[1], 0, None)[bw].sum() else -1
    # the broken side is the ragged one: more thin shards and folds in the face's side area
    rough = {1: 0.0, -1: 0.0}
    for p in prims:
        F = p.idx.reshape(-1, 3)
        if not len(F):
            continue
        P3 = p.pos[F].astype(float); cc = P3.mean(1); dd = cc[:, 0] - mid_x
        k = (np.abs(dd) > 0.15 * head_r) & (np.abs(dd) < 1.0 * head_r) & (cc[:, 1] > eye_y - 0.8 * head_r) & \
            (cc[:, 1] < eye_y + 0.5 * head_r) & (cc[:, 2] > zf - 0.6 * head_r)
        if not k.any():
            continue
        PJ = P3[k]; el = np.linalg.norm(PJ - PJ[:, [1, 2, 0]], axis=2)
        ar = np.linalg.norm(np.cross(PJ[:, 1] - PJ[:, 0], PJ[:, 2] - PJ[:, 0]), axis=1)
        thin = ar / (el.max(1) ** 2 + 1e-12) < 0.1
        for sg in (1, -1):
            rough[sg] += float((thin & (np.sign(dd[k]) == sg)).sum())
    bad = 1 if rough[1] >= rough[-1] else -1
    if os.environ.get("MF_DEBUG"):
        log(f"DBG side choice width {bad_w} rough +{rough[1]:.0f}/-{rough[-1]:.0f} -> {bad} (mid {mid_x:.4f})")
    Ps_, _, Cs_ = _tp.sample_colours(model, 250000)
    Ls_ = _tp._srgb2lab(np.clip(Cs_, 0, 1)); trc = cKDTree(Ps_)

    def jewel(Q):
        _, nn = trc.query(Q); lab = Ls_[nn]
        hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
        return (np.linalg.norm(lab[:, 1:], axis=1) > 20) & (hue > 60) & (hue < 300)
    # the region: from the jaw to above the eyes, from beside the eye to the ear's front, the front part of the head
    ya, yb = eye_y - 1.0 * head_r, eye_y + 0.8 * head_r
    za = zf - 0.85 * head_r
    # where the drawn face lies on the broken side (its depth over x, y): nothing copied over goes under or
    # into it - the other side's cheek copied there would cut through the drawn face as a hard-edged plane
    from scipy import ndimage as _nd
    dz_map = None
    fpr = [q for q in prims if q.material is not None and (model.materials[q.material].get("name") or "") == "mf_face"]
    if fpr:
        # (only what stays of it there: its parts turned to the side are replaced by the other side's below)
        FPs = []
        for q in fpr:
            T3 = q.pos[q.idx.reshape(-1, 3)].astype(float); cq = T3.mean(1)
            nq = np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]); nq /= np.linalg.norm(nq, axis=1, keepdims=True) + 1e-12
            adq = np.abs(cq[:, 0] - mid_x)
            frq = (nq[:, 2] > 0.45) & (adq < 0.8 * head_r) & (cq[:, 1] > eye_y - 0.55 * head_r) & (cq[:, 2] > zf - 0.35 * head_r)
            FPs.append(cq[frq | (np.abs(nq[:, 0]) <= 0.6)])
        FP = np.concatenate(FPs)
        FP = FP[np.sign(FP[:, 0] - mid_x) == bad]
        if len(FP) > 30:
            ng = 64
            gx0, gx1 = mid_x - 1.2 * head_r, mid_x + 1.2 * head_r; gy0, gy1 = eye_y - 1.2 * head_r, eye_y + 0.8 * head_r
            ix = np.clip(((FP[:, 0] - gx0) / (gx1 - gx0) * (ng - 1)).round().astype(int), 0, ng - 1)
            iy = np.clip(((FP[:, 1] - gy0) / (gy1 - gy0) * (ng - 1)).round().astype(int), 0, ng - 1)
            Zd = np.full((ng, ng), -np.inf); np.maximum.at(Zd, (iy, ix), FP[:, 2])
            has = np.isfinite(Zd)
            has = _nd.binary_closing(has, iterations=1)
            idx_ = _nd.distance_transform_edt(~np.isfinite(Zd), return_distances=False, return_indices=True)
            dz_map = (Zd[tuple(idx_)], has, gx0, gx1, gy0, gy1, ng)
    # what the drawn face covers on the broken side, seen from the front (what stays of it there), as a fine grid
    cov_map = None
    if fpr:
        cs = 0.01 * head_r; cx0 = mid_x - 1.3 * head_r; cy0 = eye_y - 1.3 * head_r
        nW = int(2.6 * head_r / cs) + 1; nH = int(2.3 * head_r / cs) + 1
        Cv = np.zeros((nH, nW), bool)
        for q in fpr:
            T3 = q.pos[q.idx.reshape(-1, 3)].astype(float); cq = T3.mean(1)
            nq = np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]); nq /= np.linalg.norm(nq, axis=1, keepdims=True) + 1e-12
            adq = np.abs(cq[:, 0] - mid_x)
            frq = (nq[:, 2] > 0.45) & (adq < 0.8 * head_r) & (cq[:, 1] > eye_y - 0.55 * head_r) & (cq[:, 2] > zf - 0.35 * head_r)
            st = (frq | (np.abs(nq[:, 0]) <= 0.6)) & (np.sign(cq[:, 0] - mid_x) == bad)
            for t in T3[st]:
                xs = (t[:, 0] - cx0) / cs; ys = (t[:, 1] - cy0) / cs
                x0_, x1_ = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), nW - 1))
                y0_, y1_ = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), nH - 1))
                if x1_ < x0_ or y1_ < y0_:
                    continue
                gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1) + 0.5, np.arange(y0_, y1_ + 1) + 0.5)
                dd_ = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                if abs(dd_) < 1e-9:
                    continue
                A_ = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd_
                B_ = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd_
                Cv[y0_:y1_ + 1, x0_:x1_ + 1] |= (A_ >= -0.02) & (B_ >= -0.02) & (1 - A_ - B_ >= -0.02)
        cov_map = (Cv, cx0, cy0, cs)
    cut = copied = 0
    decal_z = os.environ.get("MF_DECALZ", "0") == "1"
    # The drawn face is laid on from the front: its picture coordinates are a straight projection of x and y.
    # Its broken half is then rebuilt as the clean half's surface, mirrored, with the picture projected onto it
    # anew - the drawing (eye, cheek, outline) is exactly where it was seen from the front, and the shape
    # round the cheek is the clean side's. Only a strip down the middle as far as just past the nose stays as
    # it is (the nose can sit off the middle); its depth there is eased into the mirrored side's.
    proj_done = set()
    if fpr and os.environ.get("MF_DECALMODE", "proj") == "proj":
        tip_ = getattr(model, "_nose_tip", None)
        noff = 0.0 if tip_ is None else max(0.0, bad * (float(tip_[0]) - mid_x))
        if noff > 0.35 * head_r:
            noff = 0.0
        b0 = max(0.25 * head_r, noff + 0.2 * head_r)
        ov = 0.1 * head_r                                       # (overlap: both there)
        from scipy.interpolate import LinearNDInterpolator
        for q in fpr:
            Q = q.pos.astype(float); F = q.idx.reshape(-1, 3)
            if q.uv is None or len(Q) < 30:
                continue
            A_ = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
            cu, *_ = np.linalg.lstsq(A_, q.uv[:, 0].astype(float), rcond=None)
            cv, *_ = np.linalg.lstsq(A_, q.uv[:, 1].astype(float), rcond=None)
            err = max(np.abs(A_ @ cu - q.uv[:, 0]).max(), np.abs(A_ @ cv - q.uv[:, 1]).max())
            if err > 2e-3:
                if os.environ.get("MF_DEBUG"):
                    log(f"DBG decal not a front projection (err {err:.4f}) - old way")
                continue
            d = Q[:, 0] - mid_x
            g = np.sign(d) == -bad
            # (the middle strip's depth eased into the clean side's mirrored, so it meets the rebuilt half)
            Gm = Q[g].copy(); Gm[:, 0] = 2 * mid_x - Gm[:, 0]
            key = np.round(Gm[:, :2] / (0.004 * head_r)).astype(int)
            order = np.lexsort((-Gm[:, 2], key[:, 1], key[:, 0]))
            ks = key[order]; first = np.ones(len(order), bool); first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
            Gm = Gm[order[first]]
            f_ = LinearNDInterpolator(Gm[:, :2], Gm[:, 2])
            bi = np.where(bad * d > 0)[0]
            zt = f_(Q[bi, :2]); okz = np.isfinite(zt)
            w0 = noff + 0.03 * head_r
            w = np.clip((bad * d[bi] - w0) / max(b0 - ov - w0, 1e-6), 0, 1)
            Q[bi[okz], 2] += w[okz] * (zt[okz] - Q[bi[okz], 2])
            cF = Q[F].mean(1); dF = bad * (cF[:, 0] - mid_x)
            # (where both lie - a narrow band, so no gap opens at the seam - the rebuilt half lies a hair
            #  behind: two sheets at the same depth would flicker into each other as ragged triangles)
            kill_ = dF > b0
            src_ = (-dF) > b0 - ov
            Fs = F[src_]
            u = np.unique(Fs); re = -np.ones(len(Q), int); re[u] = np.arange(len(u))
            V = Q[u].copy(); V[:, 0] = 2 * mid_x - V[:, 0]
            inband = bad * (V[:, 0] - mid_x) < b0 + 0.02 * head_r
            V[inband, 2] -= 0.006 * head_r * np.clip((b0 + 0.02 * head_r - bad * (V[inband, 0] - mid_x)) / (0.02 * head_r), 0, 1)
            off = len(Q)
            UVn = np.c_[np.c_[V[:, 0], V[:, 1], np.ones(len(V))] @ cu, np.c_[V[:, 0], V[:, 1], np.ones(len(V))] @ cv]
            # (beyond where the broken half's drawing reached - the clean half's cheek reaches further round -
            #  the drawing there is hair or background: those points show the clean half's own picture,
            #  mirrored, which is skin)
            if os.environ.get("MF_PROJOUT", "1") == "1":
                cs_ = 0.01 * head_r; cx0_ = mid_x - 1.4 * head_r; cy0_ = eye_y - 1.4 * head_r
                nW_ = int(2.8 * head_r / cs_) + 1; nH_ = int(2.4 * head_r / cs_) + 1
                Cv_ = np.zeros((nH_, nW_), bool)
                for t in Q[F[bad * (cF[:, 0] - mid_x) > 0]]:
                    xs = (t[:, 0] - cx0_) / cs_; ys = (t[:, 1] - cy0_) / cs_
                    x0_, x1_ = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), nW_ - 1))
                    y0_, y1_ = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), nH_ - 1))
                    if x1_ < x0_ or y1_ < y0_:
                        continue
                    gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1) + 0.5, np.arange(y0_, y1_ + 1) + 0.5)
                    dd_ = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                    if abs(dd_) < 1e-9:
                        continue
                    A2 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd_
                    B2 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd_
                    Cv_[y0_:y1_ + 1, x0_:x1_ + 1] |= (A2 >= 0) & (B2 >= 0) & (1 - A2 - B2 >= 0)
                from scipy import ndimage as _nd2
                Cv_ = _nd2.binary_erosion(Cv_, iterations=1)
                ix_ = np.clip(((V[:, 0] - cx0_) / cs_).astype(int), 0, nW_ - 1); iy_ = np.clip(((V[:, 1] - cy0_) / cs_).astype(int), 0, nH_ - 1)
                # (the picture there: what lies beyond the broken half's reach - hair or background in the
                #  drawing - is painted the face's skin; only the rebuilt half's points beyond it show it)
                try:
                    import io as _io
                    from PIL import Image as _Im
                    from . import texproj as _tp2
                    si_ = _tp2._image_of(model, q)
                    TT = np.asarray(_Im.open(_io.BytesIO(model.image_bytes[si_])).convert("RGB")).astype(np.float32) / 255
                    th_, tw_ = TT.shape[:2]
                    vv, uu = np.mgrid[0:th_, 0:tw_]
                    U_ = (uu + 0.5) / tw_; Vv_ = (vv + 0.5) / th_
                    Xp = (U_ - cu[2] - cu[1] * 0) / cu[0] if abs(cu[1]) < 1e-6 else None
                    Yp = (Vv_ - cv[2]) / cv[1] if abs(cv[0]) < 1e-6 else None
                    if Xp is not None and Yp is not None:
                        gxi = np.clip(((Xp - cx0_) / cs_).astype(int), 0, nW_ - 1); gyi = np.clip(((Yp - cy0_) / cs_).astype(int), 0, nH_ - 1)
                        reach = Cv_[gyi, gxi] | (bad * (Xp - mid_x) <= b0 - ov)
                        labT = _tp2._srgb2lab(TT.reshape(-1, 3)).reshape(TT.shape)
                        Qk = Q[(np.abs(Q[:, 0] - mid_x) < 0.4 * head_r) & (Q[:, 1] < eye_y - 0.25 * head_r) & (Q[:, 1] > eye_y - 0.6 * head_r)]
                        if len(Qk) > 3:
                            uvk = np.c_[np.c_[Qk[:, 0], Qk[:, 1], np.ones(len(Qk))] @ cu, np.c_[Qk[:, 0], Qk[:, 1], np.ones(len(Qk))] @ cv]
                            sk_ = TT[np.clip((uvk[:, 1] * th_).astype(int), 0, th_ - 1), np.clip((uvk[:, 0] * tw_).astype(int), 0, tw_ - 1)]
                            skc = np.median(sk_, axis=0); skl = _tp2._srgb2lab(skc[None])[0]
                            notskin = np.linalg.norm(labT - skl[None, None], axis=-1) > 12
                            fix = ~reach & notskin & (bad * (Xp - mid_x) > 0) & (Yp < eye_y - 0.3 * head_r) & (Yp > eye_y - 1.3 * head_r)
                            if fix.any():
                                TT[fix] = skc
                                b_ = _io.BytesIO(); _Im.fromarray((np.clip(TT, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b_, "PNG")
                                model.image_bytes[si_] = b_.getvalue(); model.images[si_]["mimeType"] = "image/png"
                                if os.environ.get("MF_DEBUG"):
                                    log(f"DBG beyond the drawn half painted skin: {int(fix.sum())} texels")
                except Exception as ex_:
                    if os.environ.get("MF_DEBUG"):
                        log(f"DBG beyond-paint failed: {ex_}")
            q.pos = np.concatenate([Q, V]).astype(np.float32)
            q.uv = np.concatenate([q.uv, UVn.astype(q.uv.dtype)])
            if q.nrm is not None:
                Nn = q.nrm[u].copy(); Nn[:, 0] *= -1; q.nrm = np.concatenate([q.nrm, Nn])
            for attr in ("uv1", "tan", "col"):
                a_ = getattr(q, attr, None)
                if a_ is not None:
                    setattr(q, attr, np.concatenate([a_, a_[u]]))
            q.idx = np.concatenate([F[~kill_], (re[Fs] + off)[:, ::-1]]).reshape(-1).astype(np.uint32)
            # (normals of the eased strip from its new shape)
            if q.nrm is not None:
                Qn = q.pos.astype(float); Fn = q.idx.reshape(-1, 3)
                fn_ = np.cross(Qn[Fn[:, 1]] - Qn[Fn[:, 0]], Qn[Fn[:, 2]] - Qn[Fn[:, 0]])
                Nn = np.zeros_like(Qn)
                for kk in range(3):
                    np.add.at(Nn, Fn[:, kk], fn_)
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
                mv = np.zeros(len(Qn), bool); mv[bi[okz & (w > 0)]] = True
                sg_ = np.sign(np.einsum("ij,ij->i", Nn, q.nrm.astype(float))); sg_[sg_ == 0] = 1
                q.nrm[mv] = (Nn * sg_[:, None])[mv].astype(np.float32)
            proj_done.add(id(q)); cut += int(kill_.sum()); copied += int(src_.sum())
            if os.environ.get("MF_DEBUG"):
                log(f"DBG decal rebuilt by projection: strip {b0 / head_r:.2f}r (nose {noff / head_r:.2f}r), cut {int(kill_.sum())} copied {int(src_.sum())}")
    if decal_z and fpr:
        # the drawn face keeps its triangles and its picture; on the broken side only its depth is set to the
        # clean side's, mirrored (x and y stay, so the front view is the same). Its outline then wraps round the
        # cheek as on the clean side, over the mirrored head, instead of stopping short of it or being cut.
        from scipy.interpolate import LinearNDInterpolator
        for q in fpr:
            Q = q.pos.astype(float); d = Q[:, 0] - mid_x
            g = np.sign(d) == -bad
            if g.sum() < 30:
                continue
            Gm = Q[g].copy(); Gm[:, 0] = 2 * mid_x - Gm[:, 0]
            # (the front surface: where the sheet doubles back, the nearest layer)
            key = np.round(Gm[:, :2] / (0.004 * head_r)).astype(int)
            order = np.lexsort((-Gm[:, 2], key[:, 1], key[:, 0]))
            ks = key[order]; first = np.ones(len(order), bool); first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
            Gm = Gm[order[first]]
            f = LinearNDInterpolator(Gm[:, :2], Gm[:, 2])
            b = np.where(np.sign(d) == bad)[0]
            zt = f(Q[b, :2])
            okz = np.isfinite(zt)
            w = np.clip((np.abs(d[b]) - float(os.environ.get('MF_DZ0', '0.08')) * head_r) / (float(os.environ.get('MF_DZW', '0.15')) * head_r), 0, 1)
            Q[b[okz], 2] = Q[b[okz], 2] + w[okz] * (zt[okz] - Q[b[okz], 2])
            q.pos = Q.astype(np.float32)
            F = q.idx.reshape(-1, 3)
            if q.nrm is not None:
                fn_ = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
                Nn = np.zeros_like(Q)
                for kk in range(3):
                    np.add.at(Nn, F[:, kk], fn_)
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
                sg_ = np.sign(np.einsum("ij,ij->i", Nn, q.nrm)); sg_[sg_ == 0] = 1
                mv = np.zeros(len(Q), bool); mv[b[okz]] = True
                q.nrm[mv] = (Nn * sg_[:, None])[mv].astype(np.float32)
            if os.environ.get("MF_DEBUG"):
                log(f"DBG decal depth mirrored on {int(okz.sum())}/{len(b)} points")
    for p in prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        F = p.idx.reshape(-1, 3)
        if not len(F) or id(p) in proj_done:
            continue
        P3 = p.pos[F].astype(float)
        c = P3.mean(1); dx = c[:, 0] - mid_x; ad = np.abs(dx)
        fn = np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        sideways = np.abs(fn[:, 0]) > 0.5
        # (low down only the front part: the earrings hang further back)
        zlim = np.where(c[:, 1] < eye_y - 0.5 * head_r, zf - 0.3 * head_r, za)
        if os.environ.get("MF_SIDEMODE", "all") == "all":
            # (everything of that side of the head except the drawn face, so no two layers lie over each other)
            # (the whole half of the head: the clean half's mirror image, so a side view from either side is the same)
            reg = (c[:, 1] > eye_y - 1.05 * head_r) & (np.linalg.norm((c - head_c)[:, [0, 2]], axis=1) < 1.45 * head_r) & (c[:, 1] < head_c[1] + 2.0 * head_r) & (ad > 0.1 * head_r)
            # what the front view shows stays the drawing's own: the drawn face, and the fringe facing the front
            # over the face (copied over, the other side's fringe would hang across this side's eye)
            frontish = (fn[:, 2] > 0.45) & (ad < 0.8 * head_r) & (c[:, 1] > eye_y - 0.55 * head_r) & (c[:, 2] > zf - 0.35 * head_r)
            ir_k = getattr(model, "_irises", None)
            if nm == "mf_face" and ir_k is not None and os.environ.get("MF_DECALSPLIT", "1") == "1":
                # the drawn face on the broken side keeps only its own eye and the middle (nose, mouth); all the
                # rest of that half - the cheek round to the outline, the jaw - is the clean half's, mirrored. The
                # broken half's cheek stops short of the outline or lies off the head, and from an angle shows
                # the head's own skin beyond a hard edge.
                eb_ = np.asarray(ir_k[1] if ir_k[1][0] > ir_k[0][0] else ir_k[0], float)
                if bad == -1:
                    eb_ = np.asarray(ir_k[0] if ir_k[1][0] > ir_k[0][0] else ir_k[1], float)
                ew_ = 0.5 * abs(ir_k[1][0] - ir_k[0][0])
                def keep_zone(X, Y):
                    eyez = ((X - eb_[0]) / (0.85 * ew_)) ** 2 + ((Y - (eb_[1] + 0.15 * ew_)) / (0.8 * ew_)) ** 2 < 1
                    midz = np.abs(X - mid_x) < 0.22 * head_r
                    return eyez | midz
                mxk = 2 * mid_x - c[:, 0]
                kept_b = (np.sign(dx) == bad) & keep_zone(c[:, 0], c[:, 1])
                if os.environ.get("MF_DECALKEEP", "1") == "1":
                    kept_b = np.sign(dx) == bad
                # (where the kept part does not reach - the broken half is narrower - the clean half's fills in)
                cs_ = 0.01 * head_r; cx0_ = mid_x - 1.3 * head_r; cy0_ = eye_y - 1.3 * head_r
                nW_ = int(2.6 * head_r / cs_) + 1; nH_ = int(2.3 * head_r / cs_) + 1
                Cv_ = np.zeros((nH_, nW_), bool)
                for t in P3[kept_b]:
                    xs = (t[:, 0] - cx0_) / cs_; ys = (t[:, 1] - cy0_) / cs_
                    x0_, x1_ = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), nW_ - 1))
                    y0_, y1_ = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), nH_ - 1))
                    if x1_ < x0_ or y1_ < y0_:
                        continue
                    gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1) + 0.5, np.arange(y0_, y1_ + 1) + 0.5)
                    dd_ = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                    if abs(dd_) < 1e-9:
                        continue
                    A_ = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd_
                    B_ = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd_
                    Cv_[y0_:y1_ + 1, x0_:x1_ + 1] |= (A_ >= -0.02) & (B_ >= -0.02) & (1 - A_ - B_ >= -0.02)
                hit_ = np.zeros(len(F))
                for P_ in (P3[:, 0], P3[:, 1], P3[:, 2], c):
                    fx_ = np.clip(((2 * mid_x - P_[:, 0] - cx0_) / cs_).astype(int), 0, nW_ - 1)
                    fy_ = np.clip(((P_[:, 1] - cy0_) / cs_).astype(int), 0, nH_ - 1)
                    hit_ += Cv_[fy_, fx_]
                if os.environ.get("MF_DECALKEEP", "1") == "1":
                    # (all of the broken half stays - its depth already set to the clean half's - and only where
                    #  it does not reach does the clean half's fill in: no seam through the drawing)
                    reg = (np.sign(dx) == -bad) & (hit_ < 2)
                else:
                    reg = (np.sign(dx) == bad) & ~keep_zone(c[:, 0], c[:, 1]) | \
                          (np.sign(dx) == -bad) & (~keep_zone(mxk, c[:, 1]) | (hit_ < 2))
            elif nm == "mf_face":
                side_ = (np.abs(fn[:, 0]) > 0.6) & ~frontish          # (only its parts turned to the side)
                # (and where the drawn face reaches further round the cheek on the clean side than on the
                #  broken one, that part too: without it the broken side's cheek shows the head's own skin
                #  beyond a hard edge where the drawing stops)
                if cov_map is not None:
                    Cv, cx0, cy0, cs = cov_map
                    hit = np.zeros(len(F))
                    for P_ in (P3[:, 0], P3[:, 1], P3[:, 2], c):
                        fx_ = np.clip(((2 * mid_x - P_[:, 0] - cx0) / cs).astype(int), 0, Cv.shape[1] - 1)
                        fy_ = np.clip(((P_[:, 1] - cy0) / cs).astype(int), 0, Cv.shape[0] - 1)
                        hit += Cv[fy_, fx_]
                    gap_ = (hit < 2) & (np.sign(dx) == -bad) & (c[:, 1] > eye_y - 1.0 * head_r)
                    side_ |= gap_
                reg &= side_
            elif os.environ.get("MF_KEEPFRINGE", "0") == "1":
                reg &= ~frontish
        else:
            reg = (c[:, 1] > ya) & (c[:, 1] < yb) & (ad > 0.22 * head_r) & (ad < 1.05 * head_r) & (c[:, 2] > zlim) & sideways
        # (nothing of a held ball or a hand near it)
        for oc, orr in (getattr(model, "_orbs", None) or {}).values():
            reg &= np.linalg.norm(c - np.asarray(oc, float), axis=1) > 1.6 * float(orr)
            reg &= np.linalg.norm(c - np.array([2 * mid_x - oc[0], oc[1], oc[2]]), axis=1) > 1.6 * float(orr)
        kill = reg & (np.sign(dx) == bad)
        src = reg & (np.sign(dx) == -bad)
        # (a held ball - blue/grey, not hair or skin - is never copied or cut; it is rebuilt on its own later)
        # (each face's own colour, from its own picture: the nearest coloured point can be the ball's for a cheek
        #  right behind it, and that cheek then is neither cut nor copied - a hole on the other side)
        img_ = None
        si_ = _tp._image_of(model, p)
        if si_ is not None:
            try:
                from PIL import Image as _Im
                import io as _io
                img_ = np.asarray(_Im.open(_io.BytesIO(model.image_bytes[si_])).convert("RGB"))
            except Exception:
                img_ = None
        held_out = None
        for arr in (src, kill):
            if arr.any():
                j = np.where(arr)[0]
                if img_ is not None:
                    uvc = p.uv[F[j]].astype(float).mean(1)
                    hh, ww = img_.shape[:2]
                    cc_ = img_[np.clip((uvc[:, 1] * hh).astype(int), 0, hh - 1), np.clip((uvc[:, 0] * ww).astype(int), 0, ww - 1)] / 255.0
                    lab_ = _tp._srgb2lab(cc_)
                else:
                    _, nn_ = trc.query(c[j]); lab_ = Ls_[nn_]
                # (steel blue of a ball, not the cyan of gems: a gem is strongly green-blue)
                blue_ = j[(lab_[:, 2] < -8) & (lab_[:, 1] > -14)]
                arr[blue_] = False
                if arr is src and len(blue_):
                    held_out = blue_
        # (where the clean side is not copied - a ball painted on it - the broken side keeps its own: cut
        #  there, it would leave a hole through the cheek)
        if held_out is not None and kill.any():
            from scipy.spatial import cKDTree as _KD
            mb = c[held_out].copy(); mb[:, 0] = 2 * mid_x - mb[:, 0]
            jk = np.where(kill)[0]
            dk, _ = _KD(mb).query(c[jk])
            kill[jk[dk < 0.05 * head_r]] = False
            held_out = None
        # (and below the eyes, skin that has nothing on the clean side to take its place - the clean side
        #  there is hidden behind a held ball or the drawn face's edge, with a hole in it - stays: cut, it
        #  would leave a hole through the cheek)
        if nm != "mf_face" and kill.any() and img_ is not None and os.environ.get("MF_KEEPLONE", "1") == "1":
            from scipy.spatial import cKDTree as _KD2
            gsrc = np.where(src)[0]
            if len(gsrc):
                mg = c[gsrc].copy(); mg[:, 0] = 2 * mid_x - mg[:, 0]
                jk = np.where(kill & (c[:, 1] < eye_y - 0.2 * head_r))[0]
                if len(jk):
                    dk, _ = _KD2(mg).query(c[jk])
                    lone = jk[dk > float(os.environ.get("MF_LONED", "0.03")) * head_r]
                    if len(lone):
                        uvc = p.uv[F[lone]].astype(float).mean(1); hh, ww = img_.shape[:2]
                        cc_ = img_[np.clip((uvc[:, 1] * hh).astype(int), 0, hh - 1), np.clip((uvc[:, 0] * ww).astype(int), 0, ww - 1)] / 255.0
                        lb = _tp._srgb2lab(cc_)
                        skinish = (lb[:, 0] > 55) & (lb[:, 1] > 5) & (lb[:, 1] < 35) & (lb[:, 2] > 3) & (lb[:, 2] < 30)
                        kill[lone[skinish]] = False
                        if os.environ.get("MF_DEBUG"):
                            log(f"DBG lone skin kept: {int(skinish.sum())}")
        if os.environ.get("MF_DEBUG") and nm == "mf_face":
            log(f"DBG decal after colour: kill {int(kill.sum())} src {int(src.sum())} (reg {int(reg.sum())})")
        # (low down - the choker - jewellery is left alone: its middle piece would be cut in two)
        low_ = c[:, 1] < eye_y - 0.75 * head_r
        # (nor anything under the chin round the neck: the choker's middle is not mirrored)
        neck_ = (low_ & (ad < 0.6 * head_r)) | ((c[:, 1] < eye_y - 0.8 * head_r) & (c[:, 2] > head_c[2] + 0.5 * head_r))   # (and a held ball in front)
        # (out in front of the jaw's sides nothing belongs to the head: a ball held up beside the face)
        if nm != "mf_face":                                    # (the drawn face is never a ball)
            neck_ |= (c[:, 1] < eye_y - 0.4 * head_r) & (ad > 0.55 * head_r) & (c[:, 2] > zf - 0.15 * head_r)
        kill &= ~neck_; src &= ~neck_
        if os.environ.get("MF_SIDEMODE", "all") != "all":
            for arr in (kill, src):
                if arr.any():
                    j = np.where(arr)[0]; arr[j[jewel(c[j])]] = False
        if src.any() and dz_map is not None and nm != "mf_face" and not proj_done:
            Zd_, has_, gx0, gx1, gy0, gy1, ng = dz_map
            js = np.where(src)[0]
            mc = c[js].copy(); mc[:, 0] = 2 * mid_x - mc[:, 0]
            fx = np.clip((mc[:, 0] - gx0) / (gx1 - gx0) * (ng - 1), 0, ng - 1); fy = np.clip((mc[:, 1] - gy0) / (gy1 - gy0) * (ng - 1), 0, ng - 1)
            zd_ = _nd.map_coordinates(Zd_, [fy, fx], order=1)
            under = has_[fy.round().astype(int), fx.round().astype(int)] & (np.abs(mc[:, 2] - zd_) < 0.04 * head_r)
            src[js[under]] = False
        if os.environ.get("MF_DEBUG"):
            log(f"DBG mirror {nm or '-'}: kill {int(kill.sum())} src {int(src.sum())} of {len(F)}")
        newF = F[~kill]
        if src.any():
            Fs = F[src]
            u = np.unique(Fs); re = -np.ones(len(p.pos), int); re[u] = np.arange(len(u))
            V = p.pos[u].astype(float).copy(); V[:, 0] = 2 * mid_x - V[:, 0]
            off = len(p.pos)
            p.pos = np.concatenate([p.pos, V.astype(np.float32)])
            if p.nrm is not None:
                Nn = p.nrm[u].copy(); Nn[:, 0] *= -1; p.nrm = np.concatenate([p.nrm, Nn])
            if p.uv is not None:
                p.uv = np.concatenate([p.uv, p.uv[u]])
            for attr in ("uv1", "tan", "col"):
                a_ = getattr(p, attr, None)
                if a_ is not None:
                    setattr(p, attr, np.concatenate([a_, a_[u]]))
            newF = np.concatenate([newF, (re[Fs] + off)[:, ::-1]])
            copied += int(src.sum())
        cut += int(kill.sum())
        p.idx = newF.reshape(-1).astype(np.uint32)
    # the fringe kept for the front view hangs out in front of the face on that side; from the side it is seen
    # edge-on as streaks across the eye. Its depth is laid down onto the face (just in front of it): the front
    # view does not change (depth only), the side view shows the eye like the clean side.
    try:
        fp = [p for p in model.prims if p.material is not None and (model.materials[p.material].get("name") or "") == "mf_face"]
        if fp:
            FP = np.concatenate([q.pos for q in fp]).astype(float)
            n = 48
            gx0, gx1 = mid_x - 1.0 * head_r, mid_x + 1.0 * head_r; gy0, gy1 = eye_y - 0.5 * head_r, eye_y + 0.6 * head_r
            ix = np.clip(((FP[:, 0] - gx0) / (gx1 - gx0) * (n - 1)).round().astype(int), 0, n - 1)
            iy = np.clip(((FP[:, 1] - gy0) / (gy1 - gy0) * (n - 1)).round().astype(int), 0, n - 1)
            Zs = np.full((n, n), -np.inf); np.maximum.at(Zs, (iy, ix), FP[:, 2])
            ok = np.isfinite(Zs)
            if ok.sum() > 50:
                idx = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
                Zs = nd.grey_dilation(Zs[tuple(idx)], size=(3, 3))
                laid = 0
                for p in prims:
                    nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
                    if nm == "mf_face":
                        continue
                    Q = p.pos.astype(float)
                    d = Q[:, 0] - mid_x
                    sel = (np.sign(d) == bad) & (np.abs(d) > 0.15 * head_r) & (np.abs(d) < 1.0 * head_r) & \
                          (Q[:, 1] > gy0) & (Q[:, 1] < eye_y + 0.35 * head_r)
                    if not sel.any():
                        continue
                    ii = np.where(sel)[0]
                    fx = (Q[ii, 0] - gx0) / (gx1 - gx0) * (n - 1); fy = (Q[ii, 1] - gy0) / (gy1 - gy0) * (n - 1)
                    zs = nd.map_coordinates(Zs, [fy, fx], order=1, mode="nearest")
                    over = Q[ii, 2] - zs
                    lim = np.full(len(ii), float(os.environ.get('MF_LAY', '9')) * head_r)
                    # beside the eye (on its outer side) the hair lies close on the face: standing out there it
                    # hangs across the eye when seen from the side (depth only: the front view is the same)
                    ir_ = getattr(model, "_irises", None)
                    if ir_ is not None and os.environ.get("MF_OUTERLAY", "0") == "1":
                        e_ = np.asarray(ir_[1] if bad == 1 else ir_[0], float)
                        ew_ = 0.5 * abs(ir_[1][0] - ir_[0][0])
                        outer = (bad * (Q[ii, 0] - e_[0]) > -0.2 * ew_) & (Q[ii, 1] > e_[1] - 1.2 * ew_) & (Q[ii, 1] < e_[1] + 1.4 * ew_)
                        lim[outer] = 0.015 * head_r
                    m_ = over > lim
                    if m_.any():
                        Q[ii[m_], 2] = zs[m_] + lim[m_] + 0.1 * (over[m_] - lim[m_])
                        laid += int(m_.sum())
                        p.pos = Q.astype(np.float32)
                    # faces seen edge-on from the front (hardly visible there) standing in front of the eye: from
                    # the side they are the streaks and flaps over the eye; they go
                    F = p.idx.reshape(-1, 3); P3 = Q[F]
                    cc = P3.mean(1); fn = np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0])
                    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
                    dd = cc[:, 0] - mid_x
                    inn = (np.sign(dd) == bad) & (np.abs(dd) > 0.1 * head_r) & (np.abs(dd) < 0.9 * head_r) & \
                          (cc[:, 1] > eye_y - 0.5 * head_r) & (cc[:, 1] < eye_y + 0.45 * head_r)
                    if inn.any():
                        jj = np.where(inn)[0]
                        zc = nd.map_coordinates(Zs, [(cc[jj, 1] - gy0) / (gy1 - gy0) * (n - 1), (cc[jj, 0] - gx0) / (gx1 - gx0) * (n - 1)], order=1, mode="nearest")
                        edge = (np.abs(fn[jj, 2]) < 0.35) & (cc[jj, 2] > zc - 0.01 * head_r)
                        # (and thin shards - long, narrow triangles - standing in front of the face there: from the
                        #  front they are hair-thin lines, from the side the spikes over the eye)
                        PJ = P3[jj]
                        el = np.linalg.norm(PJ - PJ[:, [1, 2, 0]], axis=2)
                        ar = np.linalg.norm(np.cross(PJ[:, 1] - PJ[:, 0], PJ[:, 2] - PJ[:, 0]), axis=1)
                        thin = ar / (el.max(1) ** 2 + 1e-12) < float(os.environ.get("MF_THIN", "0"))
                        edge |= thin & (cc[jj, 2] > zc + 0.01 * head_r)
                        # hair standing in front of that eye: from the front it is a few strands over the eye, from
                        # the side a tangle of shards across it. It goes (the eye shows as on the other side)
                        ir_ = getattr(model, "_irises", None)
                        if ir_ is not None and os.environ.get("MF_EYEHAIR", "0") == "1":
                            e_ = np.asarray(ir_[1] if bad == 1 else ir_[0], float)
                            ew_ = 0.5 * abs(ir_[1][0] - ir_[0][0])
                            over_eye = ((cc[jj, 0] - e_[0]) / (0.55 * ew_)) ** 2 + ((cc[jj, 1] - (e_[1] + 0.1 * ew_)) / (0.6 * ew_)) ** 2 < 1
                            edge |= over_eye & (cc[jj, 2] > zc + 0.005 * head_r)
                        if edge.any():
                            keep = np.ones(len(F), bool); keep[jj[edge]] = False
                            p.idx = F[keep].reshape(-1).astype(np.uint32); laid += int(edge.sum())
                # the drawn face's surface there is pleated (folds turned up and down above the eye, seen from the
                # side as pale streaks). Its depth alone is smoothed: x and y stay, so the front view is the same.
                for q in fp:
                    Q = q.pos.astype(float); F = q.idx.reshape(-1, 3)
                    d = Q[:, 0] - mid_x
                    # (fading in from the face's middle and out at the top and bottom: no step where it starts)
                    wv = np.clip((bad * d - 0.04 * head_r) / (0.14 * head_r), 0, 1) * \
                         np.clip((Q[:, 1] - (eye_y - 0.45 * head_r)) / (0.12 * head_r), 0, 1) * \
                         np.clip(((eye_y + 0.55 * head_r) - Q[:, 1]) / (0.12 * head_r), 0, 1)
                    mv = wv > 0
                    if mv.sum() < 10:
                        continue
                    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
                    for _ in range(int(os.environ.get("MF_ZSM", "0" if proj_done else "25"))):
                        acc = np.zeros(len(Q)); deg = np.zeros(len(Q))
                        np.add.at(acc, e[:, 0], Q[e[:, 1], 2]); np.add.at(acc, e[:, 1], Q[e[:, 0], 2])
                        np.add.at(deg, e[:, 0], 1); np.add.at(deg, e[:, 1], 1)
                        m2 = mv & (deg > 0)
                        Q[m2, 2] = Q[m2, 2] + 0.5 * wv[m2] * (acc[m2] / deg[m2] - Q[m2, 2])
                    q.pos = Q.astype(np.float32)
                    if q.nrm is not None:
                        fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
                        Nn = np.zeros_like(Q)
                        for kk in range(3):
                            np.add.at(Nn, F[:, kk], fn)
                        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12
                        sg_ = np.sign(np.einsum("ij,ij->i", Nn, q.nrm)); sg_[sg_ == 0] = 1
                        q.nrm[mv] = (Nn * sg_[:, None])[mv].astype(np.float32)
                    laid += int(mv.sum())
                if laid:
                    log(f"前髪を顔に沿わせました(横から見て目にかかる筋をなくす、{laid} 点)")
    except Exception as ex:
        log(f"(前髪を沿わせる処理はスキップ: {ex})")
    if cut or copied:
        log(f"横顔の崩れていた側を、きれいな側の横顔の左右反転に置き換えました(正面を向いた部分はそのまま、削除 {cut} 面・反転 {copied} 面)")
    return cut


def drawn_iris_centres(model, eye_y=None, head_r=None):
    """The drawn irises' centres in 3-D (from the face decal's own picture: the iris colour's texels), as
    [(x, y, z) of the eye with smaller x, (x, y, z) of the other], or None. The face's true middle is halfway
    between them - the head's middle can be off to one side."""
    from . import texproj as _tp
    fp = [p for p in model.prims if p.material is not None and (model.materials[p.material].get("name") or "") == "mf_face"]
    if not fp:
        return None
    p = fp[0]
    s = _tp._image_of(model, p)
    if s is None or p.uv is None:
        return None
    from PIL import Image
    import io as _io
    T = np.asarray(Image.open(_io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
    t = _tp._texels(p, T.shape[1], T.shape[0])
    if t is None:
        return None
    ty, tx, tri, bary = t
    F = p.idx.reshape(-1, 3)
    X = np.einsum("nk,nkj->nj", bary, p.pos[F[tri]])
    L = _tp._srgb2lab(T[ty, tx])
    sat = np.linalg.norm(L[:, 1:], axis=1)
    # the iris: the most common strongly coloured, not skin-like hue among dark-to-mid texels near the eyes' height
    cand = (sat > 18) & (L[:, 0] > 25) & (L[:, 0] < 75)
    hue = np.degrees(np.arctan2(L[:, 2], L[:, 1])) % 360
    skinhue = (hue > 330) | (hue < 80)        # (skin, blush, red hair: not an iris here)
    cand &= ~skinhue
    if eye_y is not None and head_r is not None:
        cand &= np.abs(X[:, 1] - eye_y) < 0.35 * head_r        # (at the eyes' height: not the jewellery)
    if os.environ.get("MF_DEBUG"):
        print("DBG iris cand", int(cand.sum()), len(X), flush=True)
    if cand.sum() < 100:
        return None
    from scipy.cluster.vq import kmeans2
    pts = X[cand][:, :2]
    try:
        cen, lab = kmeans2(pts, 2, minit="++", seed=1)
    except Exception:
        return None
    out = []
    for j in range(2):
        q = X[cand][lab == j]
        if len(q) < 30:
            return None
        out.append(np.median(q, 0))
    out.sort(key=lambda v: v[0])
    if os.environ.get("MF_DEBUG"):
        print("DBG iris out", [np.round(o, 3) for o in out], flush=True)
    if abs(out[0][1] - out[1][1]) > 0.5 * abs(out[1][0] - out[0][0]):
        return None
    return out


def sink_under_face(model, head_c, head_r, mid_x, eye_y, log=print):
    """Pieces of the head's own skin lying just in front of the drawn face (they poke through it as ragged
    lighter or darker patches on the cheeks and jaw, from the front and from an angle) are pushed in just
    behind it. Only skin-coloured pieces close to it: hair hanging in front of the face stays."""
    import io as _io
    from PIL import Image as _Im
    from . import texproj as _tp
    fp = [q for q in model.prims if q.material is not None and (model.materials[q.material].get("name") or "") == "mf_face"]
    if not fp:
        return 0
    cs = 0.01 * head_r; cx0 = mid_x - 1.4 * head_r; cy0 = eye_y - 1.4 * head_r
    nW = int(2.8 * head_r / cs) + 1; nH = int(2.4 * head_r / cs) + 1
    Z = np.full((nH, nW), -np.inf)
    for q in fp:
        for t in q.pos[q.idx.reshape(-1, 3)].astype(float):
            xs = (t[:, 0] - cx0) / cs; ys = (t[:, 1] - cy0) / cs
            x0_, x1_ = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), nW - 1))
            y0_, y1_ = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), nH - 1))
            if x1_ < x0_ or y1_ < y0_:
                continue
            gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1) + 0.5, np.arange(y0_, y1_ + 1) + 0.5)
            dd = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(dd) < 1e-9:
                continue
            A = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd
            B = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd
            C = 1 - A - B
            m = (A >= 0) & (B >= 0) & (C >= 0)
            z = A * t[0, 2] + B * t[1, 2] + C * t[2, 2]
            sub = Z[y0_:y1_ + 1, x0_:x1_ + 1]
            sub[m] = np.maximum(sub[m], z[m])
    inside = np.isfinite(Z)
    from scipy import ndimage as nd
    # (a little beyond its outline too, at its edge's depth: the head's skin poking out between the jagged
    #  edge's points is what makes the outline ragged)
    dil = int(os.environ.get("MF_SINKDIL", "0"))
    if dil > 0:
        idx_ = nd.distance_transform_edt(~inside, return_distances=False, return_indices=True)
        Z = Z[tuple(idx_)]
        inside = nd.binary_dilation(inside, iterations=dil)
    else:
        inside = nd.binary_erosion(inside, iterations=2)
    # the skin colour: the drawn face's middle
    skin = None
    try:
        q = fp[0]; si = _tp._image_of(model, q)
        img = np.asarray(_Im.open(_io.BytesIO(model.image_bytes[si])).convert("RGB")).astype(float) / 255
        Q = q.pos.astype(float); k = (np.abs(Q[:, 0] - mid_x) < 0.4 * head_r) & (Q[:, 1] < eye_y - 0.25 * head_r) & (Q[:, 1] > eye_y - 0.6 * head_r)
        uv = q.uv[k].astype(float)
        cc = img[np.clip((uv[:, 1] * img.shape[0]).astype(int), 0, img.shape[0] - 1), np.clip((uv[:, 0] * img.shape[1]).astype(int), 0, img.shape[1] - 1)]
        skin = np.median(_tp._srgb2lab(cc), axis=0)
    except Exception:
        pass
    moved = 0
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm == "mf_face" or nm.startswith(("orb", "tmpl_", "legs_")) or p.uv is None:
            continue
        Q = p.pos.astype(float)
        ix = ((Q[:, 0] - cx0) / cs).astype(int); iy = ((Q[:, 1] - cy0) / cs).astype(int)
        ok = (ix >= 0) & (ix < nW) & (iy >= 0) & (iy < nH) & (Q[:, 1] < eye_y + 0.1 * head_r)
        if not ok.any():
            continue
        j = np.where(ok)[0]
        j = j[inside[iy[j], ix[j]]]
        if not len(j):
            continue
        zd = Z[iy[j], ix[j]]
        over = Q[j, 2] - zd
        near = (over > -0.012 * head_r) & (over < float(os.environ.get("MF_SINKD", "0.08")) * head_r)
        j = j[near]; zd = zd[near]
        if not len(j):
            continue
        if skin is not None:
            si = _tp._image_of(model, p)
            if si is None:
                continue
            img = np.asarray(_Im.open(_io.BytesIO(model.image_bytes[si])).convert("RGB")).astype(float) / 255
            uv = p.uv[j].astype(float)
            cc = img[np.clip((uv[:, 1] * img.shape[0]).astype(int), 0, img.shape[0] - 1), np.clip((uv[:, 0] * img.shape[1]).astype(int), 0, img.shape[1] - 1)]
            lab = _tp._srgb2lab(cc)
            sk = np.linalg.norm(lab[:, 1:] - skin[1:], axis=1) < 22
            j = j[sk]; zd = zd[sk]
        if not len(j):
            continue
        Q[j, 2] = zd - 0.015 * head_r
        p.pos = Q.astype(np.float32); moved += len(j)
    if moved:
        log(f"顔の絵から突き出ていた頭の肌を絵の後ろへ下げました({moved} 点)")
    return moved


def drop_folds_beside_face(model, head_c, head_r, mid_x, eye_y, log=print):
    """Beside the drawn face - the cheeks round to the jaw - the generated head has flaps folded back on
    themselves: faces turned inward that are still seen from the front and from an angle, as dark wedges and
    ragged patches along the outline. Faces there turned into the head (away from outside) are removed; the
    surface behind them shows."""
    fp = [q for q in model.prims if q.material is not None and (model.materials[q.material].get("name") or "") == "mf_face"]
    allP = np.concatenate([p.pos for p in model.prims]).astype(float)
    zf = float(np.percentile(allP[(np.abs(allP[:, 0] - mid_x) < 0.3 * head_r) & (np.abs(allP[:, 1] - eye_y) < 0.3 * head_r), 2], 98))
    ctr = np.array([mid_x, eye_y - 0.4 * head_r, zf - 0.9 * head_r])
    gone = 0
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm == "mf_face" or nm.startswith(("orb", "tmpl_", "legs_")):
            continue
        F = p.idx.reshape(-1, 3)
        if not len(F):
            continue
        P = p.pos.astype(float); c = P[F].mean(1)
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        o = c - ctr; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12
        dot = np.einsum("ij,ij->i", fn, o)
        ad = np.abs(c[:, 0] - mid_x)
        zone = (c[:, 1] > eye_y - 1.1 * head_r) & (c[:, 1] < eye_y - 0.15 * head_r) & (ad > 0.15 * head_r) & \
               (ad < 1.1 * head_r) & (c[:, 2] > zf - 0.7 * head_r)
        k = zone & (dot < float(os.environ.get("MF_FOLDDOT", "-0.1")))
        if k.any():
            p.idx = F[~k].reshape(-1).astype(np.uint32); gone += int(k.sum())
    if gone:
        log(f"顔の横で裏返って折れ込んでいた頭の面を取り除きました({gone} 面)")
    return gone


def smooth_cheek_surface(model, head_c, head_r, mid_x, eye_y, log=print):
    """The generated head's skin round the cheeks and the jaw beside the drawn face is a crumple of small
    facets: lit, it is the ragged light and dark patches along the face's outline. Its skin there is smoothed
    in place (each point drawn toward its neighbours, a few times); hair and jewellery are not moved."""
    import io as _io
    from PIL import Image as _Im
    from . import texproj as _tp
    allP = np.concatenate([p.pos for p in model.prims]).astype(float)
    zf = float(np.percentile(allP[(np.abs(allP[:, 0] - mid_x) < 0.3 * head_r) & (np.abs(allP[:, 1] - eye_y) < 0.3 * head_r), 2], 98))
    moved = 0
    for p in model.prims:
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        if nm == "mf_face" or nm.startswith(("orb", "tmpl_", "legs_")) or p.uv is None:
            continue
        si = _tp._image_of(model, p)
        if si is None:
            continue
        img = np.asarray(_Im.open(_io.BytesIO(model.image_bytes[si])).convert("RGB")).astype(float) / 255
        Q = p.pos.astype(float); F = p.idx.reshape(-1, 3)
        ad = np.abs(Q[:, 0] - mid_x)
        zone = (Q[:, 1] > eye_y - 1.1 * head_r) & (Q[:, 1] < eye_y - 0.15 * head_r) & (ad > 0.12 * head_r) & \
               (ad < 1.0 * head_r) & (Q[:, 2] > zf - 0.6 * head_r)
        if zone.sum() < 20:
            continue
        uv = p.uv.astype(float)
        cc = img[np.clip((uv[:, 1] * img.shape[0]).astype(int), 0, img.shape[0] - 1), np.clip((uv[:, 0] * img.shape[1]).astype(int), 0, img.shape[1] - 1)]
        lb = _tp._srgb2lab(cc)
        skin = (lb[:, 0] > 55) & (lb[:, 1] > 5) & (lb[:, 1] < 35) & (lb[:, 2] > 3) & (lb[:, 2] < 30)
        mv = zone & skin
        # (fade at the zone's edge so no step appears)
        w = np.clip(np.minimum.reduce([(Q[:, 1] - (eye_y - 1.1 * head_r)) / (0.15 * head_r), ((eye_y - 0.15 * head_r) - Q[:, 1]) / (0.15 * head_r),
                                       (ad - 0.12 * head_r) / (0.1 * head_r), (1.0 * head_r - ad) / (0.15 * head_r)]), 0, 1) * mv
        if mv.sum() < 20:
            continue
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        deg = np.zeros(len(Q)); np.add.at(deg, e[:, 0], 1); np.add.at(deg, e[:, 1], 1)
        for _ in range(int(os.environ.get("MF_CHEEKSM", "8"))):
            acc = np.zeros_like(Q)
            np.add.at(acc, e[:, 0], Q[e[:, 1]]); np.add.at(acc, e[:, 1], Q[e[:, 0]])
            avg = acc / np.maximum(deg, 1)[:, None]
            Q += (0.5 * w)[:, None] * (avg - Q) * (deg > 0)[:, None]
        p.pos = Q.astype(np.float32); moved += int(mv.sum())
    if moved:
        log(f"顔の横の頬・あごの肌の細かい凹凸をならしました({moved} 点)")
    return moved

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
    c = np.asarray(head_centre, float)
    # below the eyes and above the mouth, near the middle (the fringe above must not be taken for it)
    box = (np.abs(P[:, 0] - c[0]) < 0.15 * head_r) & (P[:, 1] < c[1] - 0.4 * head_r) & (P[:, 1] > c[1] - 0.8 * head_r) \
        & (P[:, 2] > c[2])
    if box.sum() < 20:
        return None
    tip = P[box][np.argmax(P[box][:, 2])]
    smooth_region(m, tip, 0.22 * head_r, strength, shrink=True)
    return tip


def smooth_region(m, centre, radius, iters=15, shrink=False):
    """extra smoothing that fades out at the radius (a clean face surface for toon shading)"""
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
    wgt = np.clip(1.5 - np.linalg.norm(W - np.asarray(centre), axis=1) / radius, 0, 1)[:, None]
    for _ in range(iters):
        for lam in ((0.5,) if shrink else (0.5, -0.53)):     # shrink: plain Laplacian, flattens bumps
            W = W + lam * wgt * ((A @ W) / deg[:, None] - W)
    newP = W[wid]
    for i, p in enumerate(m.prims):
        p.pos = newP[offs[i]:offs[i + 1]]
    recompute_normals(m)
    return m

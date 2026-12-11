"""Legs hidden under a skirt: the pictures never show them, so the generator guesses (badly).
Remove the guessed legs that no picture can see and build clean legs with bare feet and toes in the skin colour."""
import numpy as np
from . import glb


def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------- mesh building blocks
def _tube(path, radii, ring=20):
    """swept circle along a polyline -> (V, N, F)"""
    path = np.asarray(path, float); radii = np.asarray(radii, float)
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 0, 1.0])
    V = []; N = []
    for p, t, r in zip(path, T, radii):
        a = np.cross(t, ref)
        if np.linalg.norm(a) < 1e-3:
            a = np.cross(t, [1, 0, 0])
        a /= np.linalg.norm(a); b = np.cross(t, a)
        ang = np.linspace(0, 2 * np.pi, ring, endpoint=False)
        n = np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b
        V.append(p + r * n); N.append(n)
    V = np.concatenate(V); N = np.concatenate(N)
    F = []
    for i in range(len(path) - 1):
        for k in range(ring):
            a, b = i * ring + k, i * ring + (k + 1) % ring
            c, d = a + ring, b + ring
            F += [[a, c, b], [b, c, d]]
    # caps
    for end, sign in ((0, -1), (len(path) - 1, 1)):
        ci = len(V); V = np.vstack([V, path[end]]); N = np.vstack([N, T[end] * sign])
        for k in range(ring):
            a, b = end * ring + k, end * ring + (k + 1) % ring
            F.append([ci, b, a] if sign < 0 else [ci, a, b])
    return V, N, np.array(F)


def _ellipsoid(c, axes, radii, nu=24, nv=14):
    """axes: 3x3 rows = unit directions; radii along them"""
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False); v = np.linspace(0, np.pi, nv)
    uu, vv = np.meshgrid(u, v)
    s = np.stack([np.sin(vv) * np.cos(uu), np.sin(vv) * np.sin(uu), np.cos(vv)], -1).reshape(-1, 3)
    A = np.asarray(axes, float); R = np.asarray(radii, float)
    V = c + (s * R) @ A
    Nl = s / R; N = Nl @ A; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    F = []
    for i in range(nv - 1):
        for k in range(nu):
            a, b = i * nu + k, i * nu + (k + 1) % nu
            F += [[a, b, a + nu], [b, b + nu, a + nu]]
    F = np.array(F)
    # make the winding point outwards
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", fn, tri.mean(1) - c) < 0
    F[flip] = F[flip][:, ::-1]
    return V, N, F


def _merge(parts):
    V = []; N = []; F = []; o = 0
    for v, n, f in parts:
        V.append(v); N.append(n); F.append(f + o); o += len(v)
    return np.concatenate(V), np.concatenate(N), np.concatenate(F)


def _loft(sections):
    """sections: list of rings (k,3) with the same k -> closed tube surface with end caps"""
    R = np.asarray(sections, float); n, k, _ = R.shape
    V = R.reshape(-1, 3); F = []
    for i in range(n - 1):
        for a in range(k):
            b = (a + 1) % k
            F += [[i * k + a, (i + 1) * k + a, i * k + b], [i * k + b, (i + 1) * k + a, (i + 1) * k + b]]
    c0 = len(V); V = np.vstack([V, R[0].mean(0), R[-1].mean(0)])
    for a in range(k):
        b = (a + 1) % k
        F += [[c0, a, b], [c0 + 1, (n - 1) * k + b, (n - 1) * k + a]]
    F = np.array(F)
    # orient outwards (by the centroid of each ring) and compute smooth normals
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.einsum("ij,ij->", fn, tri.mean(1) - V.mean(0)) < 0:
        F = F[:, ::-1]; fn = -fn
    N = np.zeros_like(V); np.add.at(N, F[:, 0], fn); np.add.at(N, F[:, 1], fn); np.add.at(N, F[:, 2], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return V, N, F


def build_leg(hip, knee, ankle, toe, side):
    """one bare leg from the hip joint to the toe tips (side = +1 left / -1 right, creature faces +Z)"""
    hip, knee, ankle, toe = (np.asarray(x, float) for x in (hip, knee, ankle, toe))
    L = np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee)
    f = toe - ankle; f[1] = 0
    if np.linalg.norm(f) < 1e-6:
        f = np.array([0, 0, 1.0])
    f /= np.linalg.norm(f); up = np.array([0, 1.0, 0]); lat = np.cross(up, f)   # lat = the creature's left
    inner = -lat * side                                                          # toward the body centre
    Lf = 0.34 * L
    ground = 0.0
    # ---- leg: thigh, knee, calf, ankle (radius profile as a fraction of the leg length)
    prof_t = [0.0, 0.2, 0.45, 0.52, 0.66, 0.85, 1.0, 1.12]
    prof_r = [0.105, 0.088, 0.058, 0.056, 0.062, 0.044, 0.038, 0.05]
    pts = []; rad = []
    for t in np.linspace(0, 1.0, 30):
        if t <= 0.5:
            p = hip + (knee - hip) * (t / 0.5)
        else:
            p = knee + (ankle - knee) * ((t - 0.5) / 0.5)
        pts.append(p); rad.append(np.interp(t, prof_t, prof_r) * L)
    # continue straight down into the foot so the ankle always meets the instep
    end_y = ground + 0.12 * Lf
    if ankle[1] > end_y:
        for t in np.linspace(0, 1, 6)[1:]:
            q = ankle.copy(); q[1] = ankle[1] + (end_y - ankle[1]) * t
            pts.append(q); rad.append((0.038 + 0.012 * t) * L)
    hscale = max(1.0, (ankle[1] * 0.9) / (0.27 * Lf))
    parts = [_tube(pts, rad, 24)]
    # ---- foot: lofted sole from heel to the ball, flat underneath
    heel = np.array([ankle[0], ground, ankle[2]]) - f * 0.2 * Lf
    st = np.linspace(0, 0.76, 22)
    wid = np.interp(st, [0, 0.08, 0.3, 0.55, 0.7, 0.76], [0.10, 0.25, 0.27, 0.36, 0.39, 0.37])
    top = np.interp(st, [0, 0.06, 0.2, 0.4, 0.6, 0.76], [0.08, 0.2, 0.27, 0.22, 0.12, 0.09])
    top = top * np.interp(st, [0, 0.2, 0.5, 0.76], [hscale, hscale, 1 + (hscale - 1) * 0.4, 1.0])
    shift = np.interp(st, [0, 0.5, 0.76], [0.0, 0.02, 0.04])           # ball widens toward the big toe
    ang = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    rings = []
    for s_, w, h, sh in zip(st, wid, top, shift):
        c = heel + f * s_ * Lf + inner * sh * Lf
        x = np.cos(ang); y = np.sin(ang)
        yy = np.where(y > 0, y * h, y * 0.03) * Lf + 0.03 * Lf          # flat sole
        xx = x * w * 0.5 * Lf * np.where(y > 0, 1.0, 1.0)
        rings.append(c + xx[:, None] * lat + yy[:, None] * up)
    parts.append(_loft(rings))
    # ---- toes: big toe on the inner side, then four smaller ones curving back
    ball = heel + f * 0.66 * Lf
    spec = [(0.075, 0.24, 0.14), (0.05, 0.2, 0.055), (0.046, 0.18, -0.02), (0.042, 0.155, -0.085), (0.038, 0.125, -0.145)]
    for r, ln, off in spec:
        r *= Lf; ln *= Lf
        base = ball + inner * off * Lf + up * (r + 0.01 * Lf)
        tip = base + f * ln - up * 0.25 * r
        tp = [base + (tip - base) * t for t in np.linspace(0, 1, 8)]
        tr = [r * min(1.0, np.sqrt(max(1e-4, (1 - t) * 3))) * (1.0 if t < 0.8 else 0.9) for t in np.linspace(0, 1, 8)]
        tr[-1] = r * 0.35
        parts.append(_tube(tp, tr, 14))
    return _merge(parts)


# ---------------------------------------------------------------- smooth legs (implicit surface)
def _rcone(P, a, b, ra, rb):
    """distance to a round cone from a (radius ra) to b (radius rb), good enough for blending"""
    ab = b - a; t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - (ra + t * (rb - ra))


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def build_legs_smooth(M, top_y, voxel=None):
    """both bare legs, the crotch and the feet with toes as ONE smooth surface (no seams, no facets).
    Returns (V, N, F) or None when scikit-image is missing."""
    try:
        from skimage.measure import marching_cubes
    except Exception:
        return None
    ul, ur = M["upleg_L"], M["upleg_R"]
    L = np.linalg.norm(M["knee_L"] - ul) + np.linalg.norm(M["ankle_L"] - M["knee_L"])
    vox = voxel or 0.011 * L
    pts = np.array([M[k + s] for k in ("upleg_", "knee_", "ankle_", "toe_") for s in "LR"])
    lo = pts.min(0) - 0.25 * L; hi = pts.max(0) + 0.25 * L
    lo[1] = -2 * vox; hi[1] = top_y + 2 * vox
    nx, ny, nz = np.ceil((hi - lo) / vox).astype(int) + 1
    gx, gy, gz = np.meshgrid(lo[0] + np.arange(nx) * vox, lo[1] + np.arange(ny) * vox, lo[2] + np.arange(nz) * vox, indexing="ij")
    P = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
    up = np.array([0, 1.0, 0])
    D = np.full(len(P), 1e9)
    # crotch / hips: a soft wide capsule between the two hip joints
    pel_c = (ul + ur) * 0.5 + up * 0.03 * L
    D = _rcone(P, pel_c + (ul - pel_c) * 1.2, pel_c + (ur - pel_c) * 1.2, 0.115 * L, 0.115 * L)
    fwd_c = (M["toe_L"] + M["toe_R"]) * 0.5 - (M["ankle_L"] + M["ankle_R"]) * 0.5; fwd_c[1] = 0
    fwd_c = fwd_c / (np.linalg.norm(fwd_c) + 1e-12) if np.linalg.norm(fwd_c) > 1e-6 else np.array([0, 0, 1.0])
    for s, side in (("L", 1), ("R", -1)):
        hip, knee, ankle, toe = (np.asarray(M[k + s], float) for k in ("upleg_", "knee_", "ankle_", "toe_"))
        f = toe - ankle; f[1] = 0; f = f / (np.linalg.norm(f) + 1e-12) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
        lat = np.cross(up, f); inner = -lat * side
        top = hip + (hip - knee) * 0.25
        midt = hip + (knee - hip) * 0.45; calf = knee + (ankle - knee) * 0.3
        # one tapered chain (plain min of segments that share end radii: no bulges where they meet)
        # (proportions of a slim anime figure: full thighs that nearly meet at the top, a slim knee, a calf
        #  with some shape, a fine ankle - never stick legs)
        calf = knee + (ankle - knee) * 0.28; shin = knee + (ankle - knee) * 0.7
        # a leg is not a straight tube: the thigh bows forward, the calf muscle sits at the back
        midt = midt + f * 0.025 * L
        calf = calf - f * 0.022 * L
        chain = [(top, 0.15), (hip, 0.145), (midt, 0.118), (knee, 0.082), (calf, 0.09), (shin, 0.066), (ankle, 0.05)]
        d = np.full(len(P), 1e9)
        # the radius follows a smooth curve along the leg (many short pieces): no ring at the knee, no
        # sausage bulges where pieces meet
        from scipy.interpolate import PchipInterpolator
        cp = np.array([c_ for c_, _ in chain]); cr = np.array([r_ for _, r_ in chain]) * L
        cs_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cp, axis=0), axis=1))]
        ss = np.linspace(0, cs_[-1], 60)
        pts_ = PchipInterpolator(cs_, cp, axis=0)(ss)            # a smooth bend, no kink where the leg turns
        rr_ = PchipInterpolator(cs_, cr)(ss)
        for k in range(len(ss) - 1):
            d = np.minimum(d, _rcone(P, pts_[k], pts_[k + 1], rr_[k], rr_[k + 1]))
        # foot: a solid wedge - heel, a high instep under the ankle, down to the ball - then toes
        Lf = 0.44 * L; g = 0.0                # a foot is about 0.14 of the body height (~0.45 of the leg)
        base = np.array([ankle[0], g, ankle[2]])
        heel = base - f * 0.13 * Lf + up * 0.075 * Lf
        inst = base + f * 0.2 * Lf + up * 0.17 * Lf
        ball = base + f * 0.62 * Lf + inner * 0.03 * Lf + up * 0.075 * Lf
        d = _smin(d, _rcone(P, ankle, base + up * 0.2 * Lf, 0.05 * L, 0.12 * Lf), 0.02 * L)
        d = _smin(d, _rcone(P, heel, base + f * 0.05 * Lf + up * 0.12 * Lf, 0.09 * Lf, 0.13 * Lf), 0.02 * L)
        d = _smin(d, _rcone(P, base + f * 0.05 * Lf + up * 0.12 * Lf, inst, 0.13 * Lf, 0.12 * Lf), 0.02 * L)
        d = _smin(d, _rcone(P, inst, ball, 0.12 * Lf, 0.085 * Lf), 0.02 * L)
        # the foot is wide at the ball (both sides of the sole), narrower at the heel
        side_v = -inner
        d = _smin(d, _rcone(P, heel + f * 0.12 * Lf, ball + inner * 0.13 * Lf, 0.075 * Lf, 0.08 * Lf), 0.02 * L)
        d = _smin(d, _rcone(P, heel + f * 0.12 * Lf, ball + side_v * 0.12 * Lf, 0.075 * Lf, 0.07 * Lf), 0.02 * L)
        for r, ln, off in ((0.06, 0.24, 0.15), (0.047, 0.23, 0.06), (0.043, 0.2, -0.015), (0.04, 0.17, -0.085), (0.037, 0.14, -0.15)):
            b0 = ball + inner * off * Lf + f * 0.02 * Lf - up * 0.02 * Lf
            tip = b0 + f * ln * Lf - up * 0.015 * Lf
            d = _smin(d, _rcone(P, b0, tip, r * Lf, r * 0.85 * Lf), 0.012 * L)
        D = _smin(D, d, 0.07 * L)          # (a rounded crotch, not a square notch)
        # buttock: a round mass behind and a little below the hip joint (with a fold where it meets the thigh)
        lat_out = lat * side
        bc = hip - f * 0.075 * L + lat_out * 0.025 * L
        D = _smin(D, _rcone(P, bc + up * 0.03 * L, bc - up * 0.06 * L - f * 0.01 * L, 0.115 * L, 0.1 * L), 0.035 * L)
        # the outer hip (where the thigh bone sticks out) gives the hips their width
        D = _smin(D, _rcone(P, hip + lat_out * 0.06 * L + up * 0.03 * L, hip + lat_out * 0.02 * L - up * 0.2 * L,
                            0.1 * L, 0.075 * L), 0.06 * L)
        # kneecap
        D = _smin(D, _rcone(P, knee + f * 0.05 * L + up * 0.015 * L, knee + f * 0.05 * L - up * 0.015 * L, 0.035 * L, 0.03 * L), 0.02 * L)
    # the lower belly in front, between the hips (the crotch closes higher at the front than at the back)
    D = _smin(D, _rcone(P, pel_c + fwd_c * 0.03 * L + up * 0.04 * L, pel_c + fwd_c * 0.035 * L - up * 0.05 * L, 0.12 * L, 0.07 * L), 0.04 * L)
    D = np.maximum(D, -P[:, 1])                     # flat soles
    D = np.maximum(D, P[:, 1] - top_y)              # stop under the skirt lining
    vol = D.reshape(nx, ny, nz)
    if vol.min() > 0:
        return None
    from scipy import ndimage
    vol = ndimage.gaussian_filter(vol, 0.8)          # no voxel steps
    V, F, N, _ = marching_cubes(vol, 0.0, spacing=(vox, vox, vox))
    V = V + lo
    # Taubin smoothing (keeps the volume) and fresh normals
    from scipy import sparse
    n_ = len(V); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n_, n_)).tocsr()
    A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    flat = V[:, 1] < 0.004 * L
    for lam in (0.5, -0.53) * 8:
        D_ = (A @ V) / deg[:, None] - V
        V = V + lam * D_
        V[flat, 1] = 0.0
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return V.astype(np.float32), N.astype(np.float32), F


# ---------------------------------------------------------------- hidden-part removal
def _visible_faces(cent, H, res=400, surf=None):
    """face centroids seen from front / back / left / right. The depth of each view comes from dense
    surface samples (surf), so big triangles of the outer cloth leave no gaps to peek through."""
    pts = surf if surf is not None else cent
    lo = np.minimum(pts.min(0), cent.min(0)); hi = np.maximum(pts.max(0), cent.max(0)); cs = (hi - lo).max() / res
    from scipy import ndimage
    n = res + 3
    vis = np.zeros(len(cent), bool)
    for axis, sign in ((2, 1), (2, -1), (0, 1), (0, -1)):
        u = 0 if axis == 2 else 2
        best = np.full((n, n), -np.inf)
        i = ((pts[:, u] - lo[u]) / cs).astype(int); j = ((pts[:, 1] - lo[1]) / cs).astype(int)
        np.maximum.at(best, (j, i), pts[:, axis] * sign)
        best = ndimage.grey_dilation(np.where(np.isfinite(best), best, -1e9), size=3)
        ci = ((cent[:, u] - lo[u]) / cs).astype(int); cj = ((cent[:, 1] - lo[1]) / cs).astype(int)
        vis |= cent[:, axis] * sign >= best[cj, ci] - 0.012 * H
    return vis


def _dist_to_polyline(P, pts):
    d = np.full(len(P), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a; t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return d


def fix_winding(V, N, F):
    """make every triangle face the way its vertex normals point (three.js culls by winding: a leg wound
    inside-out shows its far, unlit side - it looks black)"""
    F = np.asarray(F).reshape(-1, 3).copy()
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", fn, N[F].sum(1)) < 0
    F[flip] = F[flip][:, ::-1]
    return F


def _open_skirt(model, M, H, hip_y, log):
    from .rig import sample_surface
    Ps, owner = [], []
    for i, p in enumerate(model.prims):
        F = p.idx.reshape(-1, 3).astype(np.int64)
        if len(F) == 0:
            continue
        X = sample_surface(p.pos, F, int(min(1_500_000, 40 * len(F))))
        Ps.append(X)
    if not Ps:
        return 0
    X = np.concatenate(Ps)
    cx, cz = M["hips"][0], M["hips"][2]
    # the hem opening, per direction, from the lowest ring of the skirt
    low = X[X[:, 1] < 0.08 * H]
    if len(low) < 100:
        return 0
    nseg = 72
    def ang_of(Q):
        return ((np.arctan2(Q[:, 2] - cz, Q[:, 0] - cx) % (2 * np.pi)) / (2 * np.pi) * nseg).astype(int) % nseg
    rl = np.hypot(low[:, 0] - cx, low[:, 2] - cz); al = ang_of(low)
    hem = np.zeros(nseg)
    for k in range(nseg):
        v = rl[al == k]
        hem[k] = np.percentile(v, 95) if len(v) else 0
    # lowest surface above every column
    cs = 0.006 * H
    lo = X[:, [0, 2]].min(0)
    ij = ((X[:, [0, 2]] - lo) / cs).astype(int); n = ij.max(0) + 1
    colmin = np.full(n, np.inf)
    np.minimum.at(colmin, (ij[:, 0], ij[:, 1]), X[:, 1])
    total = 0
    for p in model.prims:
        F = p.idx.reshape(-1, 3)
        if len(F) == 0:
            continue
        c = p.pos[F].mean(1)
        cij = np.clip(((c[:, [0, 2]] - lo) / cs).astype(int), 0, n - 1)
        first = c[:, 1] <= colmin[cij[:, 0], cij[:, 1]] + 0.012 * H
        r = np.hypot(c[:, 0] - cx, c[:, 2] - cz)
        inside = r < 0.97 * hem[ang_of(c)]
        # the lid looks DOWN; a thin cloth wall (inside and outside surfaces close together) must survive
        fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
        fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
        lid = first & inside & (c[:, 1] < hip_y - 0.04 * H) & (fn[:, 1] < -0.5)
        if lid.any():
            if p.material is not None:
                model.materials[p.material]["doubleSided"] = True
            p.idx = F[~lid].reshape(-1).astype(np.uint32); total += int(lid.sum())
    if total > 100:
        log(f"スカートの裏ぶたを開けました({total} 面)")
    return total


def replace_hidden_legs(model, markers, skin_srgb, log=print, lining=None):
    """lining: sRGB colour of the skirt cloth (for its inside)"""
    M = {k: np.asarray(v, float) for k, v in markers.items()}
    n_before = len(model.prims)
    allP = model.all_pos; H = allP[:, 1].max() - allP[:, 1].min()
    hip_y = M["hips"][1]
    L = np.linalg.norm(M["knee_L"] - M["upleg_L"]) + np.linalg.norm(M["ankle_L"] - M["knee_L"])
    # 1. remove generated leg pieces that no picture can see
    removed = 0
    cents = [p.pos[p.idx.reshape(-1, 3)].mean(1) for p in model.prims]
    from .rig import sample_surface
    Pall = np.concatenate([p.pos for p in model.prims]); offs = np.cumsum([0] + [len(p.pos) for p in model.prims])
    Fall = np.concatenate([p.idx.reshape(-1, 3).astype(np.int64) + offs[i] for i, p in enumerate(model.prims)])
    vis = _visible_faces(np.concatenate(cents), H, surf=sample_surface(Pall, Fall, 1500000))
    off = 0
    for p, c in zip(model.prims, cents):
        v = vis[off:off + len(c)]; off += len(c)
        # everything under the skirt that no picture can show: the guessed legs and the clutter inside the skirt
        # (the skirt itself stays, its material is double-sided)
        # only the hidden pieces around the legs - hidden folds of the skirt itself must stay, or it gets holes
        legzone = np.zeros(len(c), bool)
        for sd in ("L", "R"):
            legzone |= _dist_to_polyline(c, [M["upleg_" + sd], M["knee_" + sd], M["ankle_" + sd], M["toe_" + sd]]) < 0.2 * L
        kill = ~v & (c[:, 1] < hip_y - 0.03 * H) & legzone
        # the guessed feet that peek out under the hem go too (the new feet take their place)
        near = np.zeros(len(c), bool)
        for sd in ("L", "R"):
            near |= _dist_to_polyline(c, [M["knee_" + sd], M["ankle_" + sd], M["toe_" + sd]]) < 0.22 * L
        kill |= near & (c[:, 1] < 0.09 * H)
        if kill.any():
            if p.material is not None:
                model.materials[p.material]["doubleSided"] = True
            F = p.idx.reshape(-1, 3)[~kill]
            p.idx = F.reshape(-1).astype(np.uint32); removed += int(kill.sum())
    # 1b. the generator makes a long skirt as a SOLID bell: its underside is a lid of cloth that hides the
    # legs. Look up from under the hem: whatever is seen first inside the hem opening is that lid - open it.
    opened = _open_skirt(model, M, H, hip_y, log)
    # 2. new legs
    lin = _srgb_to_linear(skin_srgb)
    model.materials.append({"name": "legs_skin", "pbrMetallicRoughness": {"baseColorFactor": [*map(float, lin), 1.0],
                                                                          "metallicFactor": 0.0, "roughnessFactor": 0.65}})
    mi = len(model.materials) - 1
    yd = 0.5 * (M["upleg_L"][1] + hip_y)
    smooth = build_legs_smooth(M, yd + 0.015 * H)
    if smooth is not None:
        V, N, F = smooth
        pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32); pr.material = mi
        model.prims.append(pr)
    else:
        for s, side in (("L", 1), ("R", -1)):
            top = M["upleg_" + s] + (M["upleg_" + s] - M["knee_" + s]) * 0.2   # up into the lining
            V, N, F = build_leg(top, M["knee_" + s], M["ankle_" + s], M["toe_" + s], side)
            F = fix_winding(V, N, F)
            pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32); pr.material = mi
            model.prims.append(pr)
        model.materials.append({"name": "legs_pelvis", "pbrMetallicRoughness": {"baseColorFactor": [*map(float, lin), 1.0],
                                                                                "metallicFactor": 0.0, "roughnessFactor": 0.65}})
        ul, ur = M["upleg_L"], M["upleg_R"]
        pc = (ul + ur) * 0.5; half = abs(ul[0] - ur[0]) * 0.5
        V, N, F = _ellipsoid(pc + [0, 0.01 * L, 0], np.eye(3), [half + 0.1 * L, 0.11 * L, 0.115 * L])
        F = fix_winding(V, N, F)
        pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32); pr.material = len(model.materials) - 1
        model.prims.append(pr)
    # close the skirt above the thighs with a lining (a disc that fits the skirt's inside), so looking up the
    # skirt shows cloth and bare legs, not the hollow body
    yd = 0.5 * (M["upleg_L"][1] + hip_y)
    cx, cz = M["hips"][0], M["hips"][2]
    P0 = np.concatenate([q.pos[np.unique(q.idx)] for q in model.prims[:n_before] if len(q.idx)])
    nseg = 48; ang = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    ys = np.linspace(0.03 * H, yd, 14)

    def inner_radius(y, prev):
        band = P0[np.abs(P0[:, 1] - y) < 0.02 * H]
        rr = prev.copy() if prev is not None else np.full(nseg, 0.12 * H)
        if len(band) > 50:
            a_ = np.arctan2(band[:, 2] - cz, band[:, 0] - cx) % (2 * np.pi); r_ = np.hypot(band[:, 0] - cx, band[:, 2] - cz)
            bi = (a_ / (2 * np.pi) * nseg).astype(int) % nseg
            for k in range(nseg):
                sel = r_[bi == k]
                sel = sel[sel > 0.06 * H]            # not the legs
                if len(sel):
                    rr[k] = np.percentile(sel, 8) * 0.94   # the innermost surface there is the skirt itself
        rr = np.clip(rr, 0.06 * H, None)
        for _ in range(2):
            rr = 0.5 * rr + 0.25 * (np.roll(rr, 1) + np.roll(rr, -1))
        return rr
    rings = []; prev = None
    for y in ys[::-1]:                     # from the waist down, never wider than the ring below allows
        prev = inner_radius(y, prev); rings.append((y, prev.copy()))
    rings = rings[::-1]
    # the hem itself: keep the lining a little inside the lowest ring
    V = []; 
    for y, rr in rings:
        V += [[cx + r * np.cos(t), y, cz + r * np.sin(t)] for r, t in zip(rr, ang)]
    V.append([cx, yd + 0.005 * H, cz]); V = np.array(V); top = len(V) - 1
    F = []
    for i in range(len(rings) - 1):
        for k in range(nseg):
            a0 = i * nseg + k; a1 = i * nseg + (k + 1) % nseg
            F += [[a0, a1, a0 + nseg], [a1, a1 + nseg, a0 + nseg]]
    last = (len(rings) - 1) * nseg
    F += [[top, last + k, last + (k + 1) % nseg] for k in range(nseg)]
    F = np.array(F)
    # normals point inwards / down (seen from inside the skirt)
    N = np.zeros_like(V); N[:-1] = -(V[:-1] - [cx, 0, cz]) * [1, 0, 1]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; N[-1] = [0, -1, 0]
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", fn, N[F].mean(1)) < 0; F[flip] = F[flip][:, ::-1]
    col = np.array(lining if lining is not None else [0.9, 0.88, 0.88])
    model.materials.append({"name": "legs_under", "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorFactor": [*map(float, _srgb_to_linear(col * 0.9)), 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}})
    pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32); pr.material = len(model.materials) - 1
    model.prims.append(pr)
    log(f"スカートの中の足を作り直しました(見えない部分 {removed} 面を削除、素足+指先まで)")
    return model

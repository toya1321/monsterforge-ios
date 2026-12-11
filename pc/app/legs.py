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


def _sweep(P, pts, rr):
    """a tube of varying radius along a polyline: distance to the centre line minus the radius at the closest
    point (no little spherical caps bulging out where the pieces meet, as a union of cones would have)"""
    best = np.full(len(P), 1e18); rad = np.zeros(len(P))
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]; ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        dd = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        m = dd < best
        best[m] = dd[m]; rad[m] = rr[k] + t[m] * (rr[k + 1] - rr[k])
    return best - rad


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def build_legs_smooth(M, top_y, voxel=None, thick=1.0):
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
    D = _rcone(P, pel_c + (ul - pel_c) * 1.2, pel_c + (ur - pel_c) * 1.2, 0.115 * L * thick, 0.115 * L * thick)
    fwd_c = (M["toe_L"] + M["toe_R"]) * 0.5 - (M["ankle_L"] + M["ankle_R"]) * 0.5; fwd_c[1] = 0
    fwd_c = fwd_c / (np.linalg.norm(fwd_c) + 1e-12) if np.linalg.norm(fwd_c) > 1e-6 else np.array([0, 0, 1.0])
    for s, side in (("L", 1), ("R", -1)):
        hip, knee, ankle, toe = (np.asarray(M[k + s], float) for k in ("upleg_", "knee_", "ankle_", "toe_"))
        f = toe - ankle; f[1] = 0; f = f / (np.linalg.norm(f) + 1e-12) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
        lat = np.cross(up, f); inner = -lat * side
        pts_, rr_ = _leg_tube(M, s, L, thick)
        d = _sweep(P, pts_, rr_)
        D = _smin(D, d, 0.07 * L)          # (a rounded crotch, not a square notch)
        # buttock: a round mass behind and a little below the hip joint (with a fold where it meets the thigh)
        lat_out = lat * side
        bc = hip - f * 0.075 * L + lat_out * 0.025 * L
        D = _smin(D, _rcone(P, bc + up * 0.03 * L, bc - up * 0.06 * L - f * 0.01 * L, 0.115 * L * thick, 0.1 * L * thick), 0.035 * L)
        # the outer hip (where the thigh bone sticks out) gives the hips their width
        D = _smin(D, _rcone(P, hip + lat_out * 0.06 * L + up * 0.03 * L, hip + lat_out * 0.02 * L - up * 0.2 * L,
                            0.1 * L * thick, 0.075 * L * thick), 0.06 * L)
        # kneecap
        D = _smin(D, _rcone(P, knee + f * 0.05 * L + up * 0.015 * L, knee + f * 0.05 * L - up * 0.015 * L, 0.035 * L, 0.03 * L), 0.02 * L)
    # the lower belly in front, between the hips (the crotch closes higher at the front than at the back)
    D = _smin(D, _rcone(P, pel_c + fwd_c * 0.03 * L + up * 0.04 * L, pel_c + fwd_c * 0.035 * L - up * 0.05 * L, 0.12 * L, 0.07 * L), 0.04 * L)
    # the lower legs and feet are made on a finer grid of their own (toes need it): the legs stop mid-shin
    y_cut = _shin_cut(M)
    D = np.maximum(D, y_cut - P[:, 1])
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
    for lam in (0.5, -0.53) * 8:
        D_ = (A @ V) / deg[:, None] - V
        V = V + lam * D_
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    F = np.asarray(F).reshape(-1, 3)
    build_legs_smooth.nails = []
    build_legs_smooth.feet = []
    use_tmpl = True
    try:
        from . import templates
        templates.load("foot")
    except Exception:
        use_tmpl = False
    for s_, side in (("L", 1), ("R", -1)):
        ank_, toe_ = np.asarray(M["ankle_" + s_], float), np.asarray(M["toe_" + s_], float)
        tube_ = _leg_tube(M, s_, L, thick)
        if use_tmpl:
            # the foot of a game character (template), the lower leg down to it made finely here
            placement = foot_placement(ank_, toe_, side, L, thick)
            ft = build_shin(tube_, _shin_cut(M), placement["shin_bottom"], L)
            build_legs_smooth.feet.append((placement, tube_))
        else:
            ft = build_foot(ank_, toe_, side, L, thick, tube=tube_, y_cut=_shin_cut(M))
        if ft is not None:
            Vf, Nf, Ff = ft
            build_legs_smooth.nails += getattr(build_foot, "nails", [])
            F = np.concatenate([F, Ff + len(V)]); V = np.concatenate([V, Vf]); N = np.concatenate([N, Nf])
    return V.astype(np.float32), N.astype(np.float32), F


def _shin_cut(M):
    """height where the legs hand over to the finely made lower leg + foot"""
    y = [M["ankle_" + s][1] + 0.45 * (M["knee_" + s][1] - M["ankle_" + s][1]) for s in "LR"]
    return float(min(y))


def _leg_tube(M, s, L, thick):
    """the leg's centre line and radius along it (points, radii), smooth from the hip to the ankle"""
    from scipy.interpolate import PchipInterpolator
    up = np.array([0, 1.0, 0])
    hip, knee, ankle, toe = (np.asarray(M[k + s], float) for k in ("upleg_", "knee_", "ankle_", "toe_"))
    f = toe - ankle; f[1] = 0; f = f / (np.linalg.norm(f) + 1e-12) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
    top = hip + (hip - knee) * 0.25
    # (proportions of a slim anime figure: full thighs that nearly meet at the top, a slim knee, a calf
    #  with some shape, a fine ankle - never stick legs; the thigh bows forward, the calf sits at the back)
    midt = hip + (knee - hip) * 0.45 + f * 0.025 * L
    calf = knee + (ankle - knee) * 0.28 - f * 0.022 * L
    shin = knee + (ankle - knee) * 0.7
    tk = thick
    chain = [(top, 0.15 * tk), (hip, 0.145 * tk), (midt, 0.118 * tk), (knee, 0.082 * tk), (calf, 0.09 * tk),
             (shin, 0.066 * tk), (ankle, 0.05 * (0.5 + 0.5 * tk))]
    cp = np.array([c_ for c_, _ in chain]); cr = np.array([r_ for _, r_ in chain]) * L
    cs_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cp, axis=0), axis=1))]
    ss = np.linspace(0, cs_[-1], 60)
    return PchipInterpolator(cs_, cp, axis=0)(ss), PchipInterpolator(cs_, cr)(ss)


def lower_body_from_template(model, M, top_y, H, L, Pall, skin_srgb, log=print, cloth=None):
    """Hips, both legs and both feet in one piece: the lower body of an anime game model (VRoid sample),
    each bone of it turned and stretched onto this character's joints. Thickness follows the character's own
    arms; the feet are sized to the body and stand on the ground."""
    from . import templates, texproj
    T = templates.load("lowerbody")
    V0 = T["V"].astype(float); F0 = T["F"].astype(int); W = T["W"].astype(float); JP = T["JP"].astype(float)
    # 0 hips, 1-4 left upper leg / lower leg / foot / toe, 5-8 right
    ar = arm_thickness(Pall, M, H)
    rs = float(np.clip((ar / float(T["FOREARM"])) if ar else (L / 0.768) ** 0.6, 0.7, 1.35))
    sole = float(V0[:, 1].min())
    foot_len_t = 0.203
    w = 0.5 + 0.5 * float(np.clip((ar / 0.7) / (0.09 * L), 0.75, 1.15) if ar else 1.0)
    sf = float(np.clip(0.5 * (0.127 * H + 0.44 * L * w) / foot_len_t, 0.6, 1.4))
    ul = 0.5 * (np.asarray(M["upleg_L"], float) + np.asarray(M["upleg_R"], float))
    hips_t = JP[0]; mid_t = 0.5 * (JP[1] + JP[5])
    hips_n = ul + (hips_t - mid_t) * rs
    heads = JP.copy(); targets = {}
    up = np.array([0, 1.0, 0])
    xf = {}
    for side, (iu, il, ifo, ito), sd in ((1, (1, 2, 3, 4), "L"), (-1, (5, 6, 7, 8), "R")):
        knee = np.asarray(M["knee_" + sd], float); ank = np.asarray(M["ankle_" + sd], float); toe = np.asarray(M["toe_" + sd], float)
        u_head = hips_n + (JP[iu] - hips_t) * rs
        f = toe - ank; f[1] = 0; f = f / np.linalg.norm(f) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
        ank_n = np.array([ank[0], (JP[ifo][1] - sole) * sf, ank[2]])
        targets[iu] = (u_head, knee); targets[il] = (knee, ank_n)
        ang = np.arctan2(f[0], f[2]); ca, sa = np.cos(ang), np.sin(ang)
        Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
        xf[ifo] = (JP[ifo], ank_n, Ry, sf); xf[ito] = (JP[ifo], ank_n, Ry, sf)        # foot and toes move as one
    tails = {1: JP[2], 2: JP[3], 5: JP[6], 6: JP[7]}

    def bone_apply(b, X):
        if b == 0:
            return hips_n + (X - hips_t) * rs
        if b in xf:
            h0, hn, Ry, sc = xf[b]
            return hn + ((X - h0) * sc) @ Ry.T
        h0, t0 = JP[b], tails[b]; hn, tn = targets[b]
        u0 = t0 - h0; l0 = np.linalg.norm(u0); un = u0 / l0
        R = _rot_to(u0, tn - hn); a = np.linalg.norm(tn - hn) / l0
        rel = X - h0; along = rel @ un
        proj = np.outer(along, un); perp = rel - proj
        return hn + (proj * a + perp * rs) @ R.T

    Vn = np.zeros_like(V0)
    for b in range(W.shape[1]):
        wb = W[:, b]
        if wb.any():
            Vn += wb[:, None] * bone_apply(b, V0)
    # under the skirt's lining only
    keep = ~(Vn[F0][:, :, 1] > top_y).any(1)
    F0 = F0[keep]
    used = np.unique(F0); re = -np.ones(len(Vn), int); re[used] = np.arange(len(used))
    Vn = Vn[used]; UV = T["UV"][used]; F0 = re[F0]
    Vn[:, 1] = np.maximum(Vn[:, 1], 0.0)
    fn = np.cross(Vn[F0[:, 1]] - Vn[F0[:, 0]], Vn[F0[:, 2]] - Vn[F0[:, 0]])
    if (np.einsum("ij,ij->i", fn, Vn[F0].mean(1) - np.array([Vn[:, 0].mean(), Vn[F0].mean(1)[:, 1].mean(), Vn[:, 2].mean()])) > 0).mean() < 0.5:
        F0 = F0[:, ::-1]
    mi = templates.material(model, "tmpl_lower", T, skin_srgb, cloth_srgb=cloth if cloth is not None else skin_srgb)
    templates.add_prim(model, Vn, F0, UV, mi)
    log(f"下半身をゲームキャラの形で作り直しました(腰・太もも・膝・ふくらはぎ・足、太さ {rs:.2f} 倍)")
    return True


def _rot_to(a, b):
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.9999:
        return -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def foot_placement(ankle, toe, side, L, thick):
    """where and how big the template foot goes (sole on the ground, pointing where the toes point)"""
    from . import templates
    T = templates.load("foot")
    f = toe - ankle; f[1] = 0
    f = f / np.linalg.norm(f) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
    w = 0.5 + 0.5 * thick
    Vt = T["V"]; sole = float(Vt[:, 1].min())
    length_t = float(np.ptp(Vt[T["W"][:, 2] < 0.5][:, 2]))
    s = 0.44 * L * w / length_t
    stub_top = (float(Vt[:, 1].max()) - sole) * s
    ank_h = (float(T["JP"][0][1]) - sole) * s
    return dict(ankle=ankle, f=f, side=side, s=s, sole=sole, stub_top=stub_top, L=L,
                shin_bottom=ank_h + 0.25 * (stub_top - ank_h))


def build_shin(tube, y_top, y_bottom, L):
    """the lower leg between the leg (above y_top) and the template foot's own ankle (below y_bottom)"""
    try:
        from skimage.measure import marching_cubes
    except Exception:
        return None
    from scipy import ndimage
    tp, tr = tube
    sel = (tp[:, 1] < y_top + 0.1 * L) & (tp[:, 1] > y_bottom - 0.1 * L)
    if sel.sum() < 2:
        return None
    k0, k1 = max(0, np.where(sel)[0].min() - 1), min(len(tp), np.where(sel)[0].max() + 2)
    pts, rr = tp[k0:k1], tr[k0:k1] * 0.985
    lo = pts.min(0) - rr.max() - 0.05 * L; hi = pts.max(0) + rr.max() + 0.05 * L
    lo[1] = max(lo[1], y_bottom - 0.03 * L); hi[1] = min(hi[1], y_top + 0.06 * L)
    vox = 0.004 * L
    n = np.ceil((hi - lo) / vox).astype(int) + 1
    P = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * vox for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    D = _sweep(P, pts, rr)
    D = np.maximum(D, P[:, 1] - (y_top + 0.04 * L))
    D = np.maximum(D, y_bottom - P[:, 1])
    vol = ndimage.gaussian_filter(D.reshape(tuple(n)), 0.6)
    if vol.min() > 0:
        return None
    V, Fm, Nm, _ = marching_cubes(vol, 0.0, spacing=(vox, vox, vox))
    V = V + lo
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, Fm[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return V.astype(np.float32), N.astype(np.float32), Fm


def add_template_feet(model, feet, skin_srgb, log=print):
    """the game character's feet (one painted texture for both), each standing where its leg ends; the top
    of its ankle is fitted into the leg's own lower end"""
    from . import templates
    T = templates.load("foot")
    mi = templates.material(model, "tmpl_foot", T, skin_srgb)
    for pl, (tp, tr) in feet:
        V = T["V"].astype(float).copy(); F = T["F"].astype(int).copy()
        ank_t = T["JP"][0].astype(float).copy()
        if pl["side"] < 0:                                   # the template is a left foot
            V[:, 0] *= -1; ank_t[0] *= -1; F = F[:, ::-1]
        s = pl["s"]
        # turn about the vertical so the template's +Z points where the toes point
        f = pl["f"]; ang = np.arctan2(f[0], f[2])
        ca, sa = np.cos(ang), np.sin(ang)
        Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
        Vw = ((V - np.array([ank_t[0], pl["sole"], ank_t[2]])) * s) @ Ry.T + np.array([pl["ankle"][0], 0.0, pl["ankle"][2]])
        # the ankle's upper part slides into the leg: same centre line and (a hair less) the leg's radius
        # (full fit from where the leg's own end sits, fading into the foot's shape over a short way below)
        yb = pl["shin_bottom"]
        wgt = np.clip((Vw[:, 1] - (yb - 0.03 * pl["L"])) / (0.03 * pl["L"]), 0, 1)
        if wgt.any():
            sel = wgt > 0
            yy = Vw[sel, 1]
            cx = np.interp(yy, tp[::-1, 1], tp[::-1, 0]) if tp[0, 1] > tp[-1, 1] else np.interp(yy, tp[:, 1], tp[:, 0])
            cz = np.interp(yy, tp[::-1, 1], tp[::-1, 2]) if tp[0, 1] > tp[-1, 1] else np.interp(yy, tp[:, 1], tp[:, 2])
            rt = np.interp(yy, tp[::-1, 1], tr[::-1]) if tp[0, 1] > tp[-1, 1] else np.interp(yy, tp[:, 1], tr)
            ring = Vw[sel]
            cen = np.stack([cx, cz], 1)
            rel = ring[:, [0, 2]] - cen
            rad = np.linalg.norm(rel, axis=1, keepdims=True)
            lim = rt[:, None] * 0.97
            # (whatever stands out of the leg is pulled in to the leg's own surface; nothing is pushed out)
            target = cen + rel / np.maximum(rad, 1e-6) * np.minimum(rad, lim)
            ww = wgt[sel][:, None]
            new = ring.copy(); new[:, [0, 2]] = ring[:, [0, 2]] * (1 - ww) + target * ww
            Vw[sel] = new
        tri = Vw[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        templates.add_prim(model, Vw, F, T["UV"], mi)
    log("足をゲームキャラの足の形で作り直しました(左右とも同じ形)")


def build_foot(ankle, toe, side, L, thick=1.0, tube=None, y_cut=None):
    """a bare foot with five separate toes (big toe, four smaller ones, gaps between them), a heel, an arch and
    an instep, on a flat sole. Made on its own fine grid. side: +1 left, -1 right."""
    try:
        from skimage.measure import marching_cubes
    except Exception:
        return None
    from scipy import ndimage
    up = np.array([0, 1.0, 0])
    f = toe - ankle; f[1] = 0
    f = f / np.linalg.norm(f) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.0])
    lat = np.cross(up, f)                      # the creature's left
    inner = -lat * side                        # toward the other foot (the big toe's side)
    Lf = 0.44 * L
    w = 0.5 + 0.5 * thick                      # feet follow the build a little, not fully
    base = np.array([ankle[0], 0.0, ankle[2]])
    back = base - f * 0.2 * Lf                 # the back of the heel
    def at(a, b, h):                           # a point a*Lf forward from the heel's back, b*Lf inward, h*Lf up
        return back + f * a * Lf + inner * b * Lf * w + up * h * Lf
    lo = np.minimum(back, at(1.05, 0, 0)) - Lf * 0.3; hi = np.maximum(back, at(1.05, 0, 0)) + Lf * 0.3
    lo[1] = -0.02 * Lf; hi[1] = max(ankle[1] + 0.25 * Lf, 0.5 * Lf)
    if y_cut is not None:
        hi[1] = max(hi[1], y_cut + 0.06 * L)
        if tube is not None:
            lo = np.minimum(lo, tube[0][tube[0][:, 1] < y_cut + 0.06 * L].min(0) - 0.12 * L)
            hi = np.maximum(hi, np.r_[tube[0][tube[0][:, 1] < y_cut + 0.06 * L].max(0)[:1] + 0.12 * L, hi[1],
                                      tube[0][tube[0][:, 1] < y_cut + 0.06 * L].max(0)[2:] + 0.12 * L])
            lo[1] = -0.02 * Lf
    vox = Lf / 150
    n = np.ceil((hi - lo) / vox).astype(int) + 1
    g = [lo[i] + np.arange(n[i]) * vox for i in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    R = lambda r: r * Lf * w
    # heel, the outer and inner edges, the arch and the instep up to the ankle
    D = _rcone(P, at(0.12, 0.0, 0.11), at(0.2, 0.0, 0.12), R(0.11), R(0.11))
    D = _smin(D, _rcone(P, at(0.16, -0.04, 0.07), at(0.66, -0.13, 0.055), R(0.075), R(0.055)), R(0.05))   # outer edge
    D = _smin(D, _rcone(P, at(0.16, 0.04, 0.09), at(0.68, 0.11, 0.07), R(0.075), R(0.068)), R(0.05))      # inner edge
    D = _smin(D, _rcone(P, at(0.25, 0.0, 0.19), at(0.62, -0.01, 0.1), R(0.105), R(0.07)), R(0.05))        # instep
    if tube is not None:
        # the lower leg, exactly as the leg above has it (a hair thinner, so the leg's own end covers the join)
        tp, tr = tube
        low = np.where(tp[:, 1] < (y_cut if y_cut is not None else 1e9) + 0.1 * L)[0]
        k0 = max(0, low.min() - 1)
        sh = _sweep(P, tp[k0:], tr[k0:] * 0.985)
        D = _smin(D, sh, R(0.05))
        # the ankle settles into the heel and the instep (no thin neck above the foot)
        D = _smin(D, _rcone(P, ankle, at(0.22, 0.0, 0.12), tr[-1] * 0.985, R(0.09)), R(0.04))
    else:
        D = _smin(D, _rcone(P, ankle, at(0.24, 0.0, 0.26), 0.05 * L * w, R(0.12)), R(0.06))                # ankle
    # the ball of the foot across the toes' roots
    D = _smin(D, _rcone(P, at(0.70, 0.11, 0.065), at(0.63, -0.15, 0.05), R(0.068), R(0.05)), R(0.03))
    # toes: (root position forward, sideways, radius, length); kept apart so each one shows
    # (side by side with only a shallow groove between them, as real toes lie - not separate sausages)
    toes = [(0.71, 0.11, 0.056, 0.15), (0.72, 0.03, 0.04, 0.12), (0.70, -0.034, 0.038, 0.105),
            (0.67, -0.094, 0.036, 0.09), (0.63, -0.15, 0.033, 0.075)]
    T = np.full(len(P), 1e9)
    nails = []
    for a, b, r, ln in toes:
        root = at(a - 0.02, b, r + 0.01)
        mid = at(a + ln * 0.5, b - 0.004 * np.sign(b + 1e-9), r + 0.022)      # a slight upward arch
        tip = at(a + ln, b - 0.01 * np.sign(b + 1e-9), r * 0.92)
        t = _smin(_rcone(P, root, mid, R(r), R(r * 0.95)), _rcone(P, mid, tip, R(r * 0.95), R(r * 0.88)), R(0.01))
        tw = (mid - tip) / (np.linalg.norm(mid - tip) + 1e-12)
        nails.append((tip + tw * R(r) * 0.35 + up * R(r * 0.88) * 0.9, tw, up, R(r) * 1.25, R(r) * 1.2, R(r) * 0.14))
        T = _smin(T, t, R(0.006)) if T.min() < 1e8 else t     # a little blend: grooves, not gaps
    D = _smin(D, T, R(0.022))
    D = np.maximum(D, -P[:, 1])                # flat sole
    if y_cut is not None:
        D = np.maximum(D, P[:, 1] - (y_cut + 0.04 * L))
    vol = ndimage.gaussian_filter(D.reshape(tuple(n)), 0.6)
    if vol.min() > 0:
        return None
    V, Fm, Nm, _ = marching_cubes(vol, 0.0, spacing=(vox, vox, vox))
    V = V + lo
    from scipy import sparse
    n_ = len(V); E = np.concatenate([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n_, n_)).tocsr()
    A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    flat = V[:, 1] < 0.01 * Lf
    for lam in (0.5, -0.53) * 4:
        V = V + lam * ((A @ V) / deg[:, None] - V)
        V[flat, 1] = 0.0
    fn = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, Fm[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    # (the legs above use the same winding)
    build_foot.nails = nails
    return V.astype(np.float32), N.astype(np.float32), Fm


def arm_thickness(P, M, H):
    """how thick the character's forearms are (median radius at mid forearm), or None"""
    rs = []
    for sd in ("L", "R"):
        if "elbow_" + sd not in M or "wrist_" + sd not in M:
            continue
        a, b = np.asarray(M["elbow_" + sd], float), np.asarray(M["wrist_" + sd], float)
        ab = b - a; ln = np.linalg.norm(ab)
        if ln < 0.03 * H:
            continue
        u = ab / ln
        t = (P - a) @ u
        mid = (t > 0.3 * ln) & (t < 0.7 * ln)
        d = np.linalg.norm((P - a) - np.outer(t, u), axis=1)
        near = mid & (d < 0.07 * H)
        if near.sum() < 30:
            continue
        # the arm's own surface is the nearest shell round the bone line
        rs.append(np.percentile(d[near], 25))
    # (a puffy sleeve or a guessed joint off the arm's middle only makes an arm look thicker: the thinner
    #  reading is the safer one)
    return float(min(rs)) if rs else None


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
        lid = first & inside & (c[:, 1] < min(hip_y - 0.04 * H, 0.5 * (M['upleg_L'][1] + M['knee_L'][1]))) & (fn[:, 1] < -0.5)   # (never the frills round the hips)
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
            legzone |= _dist_to_polyline(c, [M["upleg_" + sd], M["knee_" + sd], M["ankle_" + sd], M["toe_" + sd]]) < min(0.2 * L, 0.055 * H)
        # (well below the waist: the frills round the hips are the dress, seen or not)
        kill = ~v & (c[:, 1] < min(hip_y - 0.03 * H, M["upleg_L"][1] - 0.08 * H)) & legzone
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
    thick = 1.0
    try:
        ar = arm_thickness(Pall, M, H)
        if ar is not None:
            # a forearm is about 0.7 of a calf in thickness; the legs follow the character's own arms
            thick = float(np.clip((ar / 0.7) / (0.09 * L), 0.75, 1.15))
            log(f"足の太さを腕の太さに合わせました(標準の {thick:.2f} 倍)")
    except Exception:
        thick = 1.0
    smooth = None
    tmpl_done = False
    try:
        tmpl_done = lower_body_from_template(model, M, yd + 0.015 * H, H, L, Pall, skin_srgb, log, cloth=lining)
    except Exception as ex:
        log(f"(下半身テンプレートは使えませんでした: {ex})")
    if not tmpl_done:
        smooth = build_legs_smooth(M, yd + 0.015 * H, thick=thick)
    if tmpl_done:
        pass
    elif smooth is not None:
        V, N, F = smooth
        pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32); pr.material = mi
        model.prims.append(pr)
        if getattr(build_legs_smooth, "feet", None):
            try:
                add_template_feet(model, build_legs_smooth.feet, skin_srgb, log)
            except Exception as ex:
                log(f"(足のテンプレートは使えませんでした: {ex})")
        else:
            try:
                from . import nails as _nails
                _nails.add_nails(model, getattr(build_legs_smooth, "nails", []), skin_srgb)
            except Exception:
                pass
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
                sel = sel[sel > 0.035 * H]           # not the legs
                if len(sel):
                    # the innermost surface there is the skirt itself (near the waist the dress lies close to
                    # the body: the lining must stay inside it there too)
                    rr[k] = np.percentile(sel, 3) * 0.9
        rr = np.clip(rr, 0.035 * H, None)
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

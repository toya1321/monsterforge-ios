"""A clean anime face: the face surface of an anime 3-D model (VRM 1.0 sample by pixiv, VRM Public License 1.0)
put in place of the generated face's front, fitted to the drawn eyes and chin. The generated face is lumpy and
blotchy; this one is smooth like a game character's. The drawing's eyes, brows and mouth are then painted on it
by the face decal, on plain skin."""
import io
import os
import numpy as np
from PIL import Image

from . import glb, texproj

_T = None


def _template():
    global _T
    if _T is None:
        d = np.load(os.path.join(os.path.dirname(__file__), "assets", "face_mesh.npz"))
        _T = {k: d[k] for k in d.files}
    return _T


NOSE = (0.0, -0.428)      # the template's nose tip (x, y), in eye-to-chin spans from the eyes' middle
MOUTH = (0.0, -0.70)      # the template's closed lips: the dark slit between them on a front render of the template itself (-0.686..-0.716)


def refined_kp(pose, path):
    """the 68 face points of the pose (in pose["shape"] pixels), with the mouth moved onto the drawn mouth.
    The point detector is made for photos: on an anime drawing it puts the mouth well below the drawn
    mouth line. The drawn line is found in the picture: the longest dark stroke across the lower face."""
    if "_kp_ref" in pose:
        return pose["_kp_ref"]
    kp = np.asarray(pose["kp"], float)[23:91].copy()
    try:
        rgb, _ = texproj.picture(path, 1024)
        k = rgb.shape[1] / pose["shape"][1]
        q = kp * k
        eL, eR = q[42:48].mean(0), q[36:42].mean(0)
        ew = abs(eL[0] - eR[0])
        nose, chin = q[30], q[8]
        mo = 0.5 * (q[[62, 66]].mean(0) + q[[48, 54]].mean(0))
        xa, xb = int(min(q[48, 0], mo[0] - 0.35 * ew) - 0.15 * ew), int(max(q[54, 0], mo[0] + 0.35 * ew) + 0.15 * ew)
        ya, yb = int(nose[1] + 0.08 * (chin[1] - nose[1])), int(chin[1] - 0.2 * (chin[1] - nose[1]))
        xa, ya = max(xa, 0), max(ya, 0); xb, yb = min(xb, rgb.shape[1] - 1), min(yb, rgb.shape[0] - 1)
        win = rgb[ya:yb, xa:xb]
        lab = texproj._srgb2lab(win.reshape(-1, 3)).reshape(win.shape)
        Lm = np.median(lab[..., 0])
        dark = lab[..., 0] < Lm - 22
        from scipy import ndimage as _nd
        lb, n = _nd.label(dark)
        best, bw = None, 0.0
        for i in range(1, n + 1):
            yy, xx = np.where(lb == i)
            w_ = xx.max() - xx.min() + 1; h_ = yy.max() - yy.min() + 1
            if w_ < 0.25 * ew or w_ < 1.5 * h_:
                continue                                       # not a horizontal stroke
            score = w_ - 2.0 * abs(xx.mean() + xa - mo[0]) * 0.3
            if score > bw:
                best, bw = (xx, yy), score
        if best is not None:
            xx, yy = best
            c = np.array([0.5 * (xx.min() + xx.max()) + xa, yy.mean() + ya])
            d = (c - mo) / k
            if np.abs(d).max() < 0.6 * (chin[1] - nose[1]) / k:
                kp[48:68] += d
                # the corners: the stroke's two ends
                il, ir = np.argmin(xx), np.argmax(xx)
                kp[48] = np.array([xx[il] + xa, yy[il] + ya]) / k
                kp[54] = np.array([xx[ir] + xa, yy[ir] + ya]) / k
    except Exception:
        pass
    # the eyes: the point detector (made for photos) can put an anime drawing's eye points anywhere near the
    # eyes. The drawn eyes are found in the picture itself: the two big non-skin, non-hair blobs (white + iris)
    # left and right of the nose at eye height
    try:
        from scipy import ndimage as nd
        rgb, _ = texproj.picture(path, 1024)
        k = rgb.shape[1] / pose["shape"][1]
        q = kp * k
        nose, chin = q[30], q[8]
        ey0 = q[36:48, 1].mean()
        sp = max(chin[1] - ey0, 10)
        x0, x1 = int(max(nose[0] - 1.0 * sp, 0)), int(min(nose[0] + 1.0 * sp, rgb.shape[1] - 1))
        y0, y1 = int(max(ey0 - 0.45 * sp, 0)), int(min(ey0 + 0.3 * sp, rgb.shape[0] - 1))
        lab = texproj._srgb2lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
        sy_ = int(ey0 + 0.45 * (chin[1] - ey0)); sx_ = int(nose[0])
        skin = np.median(lab[max(sy_ - 5, 0):sy_ + 6, max(sx_ - 5, 0):sx_ + 6].reshape(-1, 3), 0)
        top = lab[max(int(ey0 - 0.9 * sp), 0):max(int(ey0 - 0.6 * sp), 1), x0:x1].reshape(-1, 3)
        top = top[np.linalg.norm(top - skin, axis=1) > 15]
        hair = np.median(top, 0) if len(top) > 20 else None
        L = lab[y0:y1, x0:x1]
        m = (np.linalg.norm(L - skin, axis=-1) > 16) & (L[..., 0] > 28)
        if hair is not None:
            hv = hair[1:] / (np.linalg.norm(hair[1:]) + 1e-6)
            cv = L[..., 1:] / (np.linalg.norm(L[..., 1:], axis=-1, keepdims=True) + 1e-6)
            m &= ~((np.linalg.norm(cv - hv, axis=-1) < 0.45) & (np.linalg.norm(L[..., 1:], axis=-1) > 0.4 * np.linalg.norm(hair[1:])))
        m = nd.binary_opening(m, iterations=1)
        m = nd.binary_fill_holes(nd.binary_closing(m, iterations=2))
        lb, n = nd.label(m)
        if n >= 2:
            sizes = nd.sum(m, lb, range(1, n + 1))
            cents = nd.center_of_mass(m, lb, range(1, n + 1))
            cand = []
            for i_, (sz, (cy_, cx_)) in enumerate(zip(sizes, cents)):
                if sz < 0.002 * sp * sp:
                    continue
                cand.append((sz, i_ + 1, cx_ + x0, cy_ + y0))
            L_ = [c for c in cand if c[2] < nose[0]]; R_ = [c for c in cand if c[2] >= nose[0]]
            if L_ and R_:
                el = max(L_)[1]; er = max(R_)[1]
                newp = []
                for lab_id in (el, er):
                    ys, xs = np.where(lb == lab_id)
                    ys = ys + y0; xs = xs + x0
                    cy_, cx_ = ys.mean(), xs.mean()
                    row = xs[np.abs(ys - cy_) < 2]; colm = ys[np.abs(xs - cx_) < 2]
                    w_ = xs.max() - xs.min()
                    if w_ < 0.1 * sp or not len(row) or not len(colm):
                        newp = []; break
                    lft, rgt = np.array([row.min(), cy_]), np.array([row.max(), cy_])
                    tp, bt = np.array([cx_, colm.min()]), np.array([cx_, colm.max()])
                    newp.append((lft, rgt, tp, bt))
                if len(newp) == 2:
                    # image-left eye = points 36..41 (36 its left corner, 39 its right), image-right eye = 42..47
                    (l1, r1, t1, b1), (l2, r2, t2, b2) = newp
                    sixa = [l1, 0.5 * (l1 + t1) + [0, -0.0], t1 * 0 + 0.5 * (t1 + r1), r1, 0.5 * (r1 + b1), 0.5 * (b1 + l1)]
                    sixa[1] = np.array([0.6 * l1[0] + 0.4 * r1[0], t1[1]]); sixa[2] = np.array([0.4 * l1[0] + 0.6 * r1[0], t1[1]])
                    sixa[4] = np.array([0.4 * l1[0] + 0.6 * r1[0], b1[1]]); sixa[5] = np.array([0.6 * l1[0] + 0.4 * r1[0], b1[1]])
                    sixb = [l2, np.array([0.6 * l2[0] + 0.4 * r2[0], t2[1]]), np.array([0.4 * l2[0] + 0.6 * r2[0], t2[1]]), r2,
                            np.array([0.4 * l2[0] + 0.6 * r2[0], b2[1]]), np.array([0.6 * l2[0] + 0.4 * r2[0], b2[1]])]
                    kp[36:42] = np.array(sixa) / k
                    kp[42:48] = np.array(sixb) / k
                    pose["_eye_open"] = [np.array([l1, r1, t1, b1]) / k, np.array([l2, r2, t2, b2]) / k]
    except Exception:
        pass
    pose["_kp_ref"] = kp
    return kp


def eye_openings(pose, path):
    """the drawn eyes' openings (white + iris inside the lash line), per eye: outer corner, inner corner, top and
    bottom, in pose["shape"] pixels; [eye with the smaller x, eye with the larger x] or None"""
    refined_kp(pose, path)
    if "_eye_open" in pose:
        return pose["_eye_open"]
    res = None
    try:
        from scipy import ndimage as nd
        rgb, _ = texproj.picture(path, 2048)
        k = rgb.shape[1] / pose["shape"][1]
        kp = refined_kp(pose, path) * k
        em = 0.5 * (kp[36:42].mean(0) + kp[42:48].mean(0)); sp = kp[8, 1] - em[1]
        lab = texproj._srgb2lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
        sy, sx_ = int(em[1] + 0.35 * sp), int(em[0])
        skin = np.median(lab[max(sy - 6, 0):sy + 7, max(sx_ - 6, 0):sx_ + 7].reshape(-1, 3), 0)
        out = []
        for ids in (range(36, 42), range(42, 48)):
            q = kp[list(ids)]
            c = q.mean(0); rx = (q[:, 0].max() - q[:, 0].min()) * 0.8 + 3; ry = max(q[:, 1].max() - q[:, 1].min(), 0.45 * rx) * 1.4 + 3
            x0, x1 = int(max(c[0] - rx, 0)), int(min(c[0] + rx, rgb.shape[1] - 1)); y0, y1 = int(max(c[1] - ry, 0)), int(min(c[1] + ry, rgb.shape[0] - 1))
            L = lab[y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            ell = ((xx - c[0]) / rx) ** 2 + ((yy - c[1]) / ry) ** 2 < 1
            inside = ell & (np.linalg.norm(L - skin, axis=-1) > 14) & (L[..., 0] > 30)
            inside = nd.binary_fill_holes(nd.binary_closing(inside, iterations=2))
            lb, n = nd.label(inside)
            if n == 0:
                out.append(None); continue
            m = lb == (np.argmax(nd.sum(inside, lb, range(1, n + 1))) + 1)
            ys, xs = np.where(m)
            cyy, cxx = ys.mean(), xs.mean()
            row = xs[np.abs(ys - cyy) < 2]; col = ys[np.abs(xs - cxx) < 2]
            if not len(row) or not len(col):
                out.append(None); continue
            pts_ = np.array([[row.min(), cyy], [row.max(), cyy], [cxx, col.min()], [cxx, col.max()]], float) + [x0, y0]
            out.append(pts_ / k)        # left, right, top, bottom
        if len(out) == 2 and all(o is not None for o in out):
            out.sort(key=lambda o: o[:, 0].mean())
            res = out
    except Exception:
        res = None
    pose["_eye_open"] = res
    return res


def face_points(pose, front_path, model):
    """eye centres and chin of the drawing, placed on the model's front (x, y) - or None"""
    if not pose or len(pose["kp"]) < 91:
        return None
    kp, sc = np.asarray(pose["kp"], float).copy(), np.asarray(pose["sc"], float)
    f = 23
    kp[f:f + 68] = refined_kp(pose, front_path)
    eR, eL, chin = list(range(f + 36, f + 42)), list(range(f + 42, f + 48)), f + 8
    if sc[eR].mean() < 0.45 or sc[eL].mean() < 0.45 or sc[chin] < 0.35:
        return None
    _, mask = texproj.picture(front_path, max(pose["shape"][:2]))
    Q, _ = texproj._yaw(model.all_pos, 0)
    lo, cs, iou = texproj.fit(Q, mask)
    if iou < 0.6:
        return None
    to = lambda p: np.array([lo[0] + p[0] * cs, lo[1] - p[1] * cs])
    # the face decal places the drawing with its own flow-corrected projection (it is what puts the drawn
    # fringe on the modelled fringe): the face points must come from that same projection, or the 3-D face
    # lands higher or lower than the drawing around it. Fit picture -> (x, y) on the front surface near the face.
    try:
        Ps, Ns, Cs = texproj.sample_colours(model, 300000)
        _, R = texproj._yaw(Ps, 0)
        pl = texproj._make_plan(Ps, Cs, front_path, R, 1.0)
        k = pl["rgb"].shape[1] / pose["shape"][1]
        fk = kp[f + 0:f + 68] * k
        lo_, hi_ = fk.min(0), fk.max(0); pad = 0.25 * (hi_ - lo_)
        px, py, vis, _ = texproj._lookup(pl, Ps)
        near = vis & (Ns[:, 2] > 0.3) & (px > lo_[0] - pad[0]) & (px < hi_[0] + pad[0]) & (py > lo_[1] - pad[1]) & (py < hi_[1] + pad[1])
        if near.sum() > 200:
            A = np.stack([px[near], py[near], np.ones(near.sum())], 1)
            M, *_ = np.linalg.lstsq(A, Ps[near][:, :2], rcond=None)
            to = lambda p, M=M: np.array([p[0] * k, p[1] * k, 1.0]) @ M
    except Exception:
        pass
    out = {"eye_L": to(kp[eL].mean(0)), "eye_R": to(kp[eR].mean(0)), "chin": to(kp[chin]),
           "_pose": pose, "_path": front_path, "_to": (lo, cs)}
    # the nose's tip and the mouth's middle, so the 3-D nose and lips sit under the drawn ones
    if sc[f + 30] >= 0.35:
        out["nose"] = to(kp[f + 30])
    eo = eye_openings(pose, front_path)
    if eo is not None:
        out["eye_open"] = [np.array([to(p_) for p_ in o]) for o in eo]     # [smaller x eye, larger x eye] x (l, r, t, b)
    # the drawn eyes' boxes (lashes included), for checking whether hair covers them
    boxes = []
    for ids in (eR, eL):
        q = kp[ids]; w_ = q[:, 0].max() - q[:, 0].min()
        lo_ = np.array([q[:, 0].min() - 0.1 * w_, q[:, 1].min() - 0.35 * w_]); hi_ = np.array([q[:, 0].max() + 0.1 * w_, q[:, 1].max() + 0.2 * w_])
        a_, b_ = to(lo_), to(hi_)
        boxes.append((np.minimum(a_, b_), np.maximum(a_, b_), (lo_, hi_)))
    out["eye_boxes"] = boxes
    if sc[[f + 48, f + 54]].mean() >= 0.35:
        ml, mr = kp[f + 48], kp[f + 54]
        if ml[0] > mr[0]:
            ml, mr = mr, ml
        out["mouth_l"], out["mouth_r"] = to(ml), to(mr)
    mo = [f + 62, f + 66, f + 48, f + 54]
    if sc[mo].mean() >= 0.35:
        out["mouth"] = to(0.5 * (kp[[f + 62, f + 66]].mean(0) + kp[[f + 48, f + 54]].mean(0)))
    return out


def put_face(model, pts, head_c, head_r, skin_srgb, log=print):
    T = _template()
    V0 = T["V"].astype(float); F0 = T["F"].astype(int); te = T["eyes"].astype(float)
    # only the face itself: up to just above the brows (the forehead above lies under the fringe)
    keepf = (V0[F0][:, :, 1] < 0.42).all(1) & ~((V0[F0][:, :, 1] > 0.05) & (np.abs(V0[F0][:, :, 0]) > 0.95)).any(1)
    F0 = F0[keepf]; u = np.unique(F0); re = -np.ones(len(V0), int); re[u] = np.arange(len(u)); V0 = V0[u]; F0 = re[F0]
    # its rim tucks back into the head (no edge standing out of the hair or the cheeks)
    e = np.sort(np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = np.unique(ue[cnt == 1])
    if len(bnd):
        from scipy.spatial import cKDTree as _KD
        db, _ = _KD(V0[bnd][:, :2]).query(V0[:, :2])
        tuck = np.clip(1 - db / 0.15, 0, 1) ** 2
        V0 = V0.copy(); V0[:, 2] -= 0.0 * tuck
    eL, eR, ch = pts["eye_L"], pts["eye_R"], pts["chin"]
    ey = 0.5 * (eL[1] + eR[1])
    span = ey - ch[1]
    r = head_r
    if not (0.35 * r < span < 1.6 * r):
        return False
    P = model.all_pos
    # the face's middle: halfway between the drawn eyes, unless that is clearly off the head's middle line
    cx = 0.5 * (eL[0] + eR[0])
    if abs(cx - head_c[0]) > 0.12 * r:
        cx = head_c[0]
    half = abs(eL[0] - eR[0]) * 0.5
    sx = float(np.clip(half / (abs(te[0, 0]) * span), 0.7, 1.2))
    # the template's nose tip, mouth and chin as 3-D points (front-most on the middle line at their height)
    def _front(y):
        b = (np.abs(V0[:, 0]) < 0.05) & (np.abs(V0[:, 1] - y) < 0.03)
        return np.array([0.0, y, float(V0[b, 2].max()) if b.any() else 0.0])
    lm3 = {"nose": _front(NOSE[1]), "mouth": _front(MOUTH[1]), "chin": _front(-1.0)}
    # a drawing whose nose and mouth sit to one side of the eyes' middle shows a face turned a little:
    # turn the template the same way (about the eyes' depth, so the eyes stay) instead of sliding its nose
    # sideways, which would fold the side of the nose over
    ez_ = float(te[:, 2].mean())
    em = 0.5 * (eL[0] + eR[0])
    angs = []
    # (the nose tip stands furthest out, so it tells the turn best; the mouth only when no nose was found)
    for key in (("nose",) if "nose" in pts else ("mouth",)):
        if key in pts:
            dxt = (pts[key][0] - em) / (span * sx)
            dep = lm3[key][2] - ez_
            if dep > 0.15:
                angs.append(np.clip(np.arcsin(np.clip(dxt / dep, -0.45, 0.45)), -0.21, 0.21))   # (at most 12 deg: the head itself is not turned)
    th = float(np.mean(angs)) if angs else 0.0
    def _rot(Q):
        Q = np.array(Q, float).reshape(-1, 3).copy()
        x, z = Q[:, 0].copy(), Q[:, 2] - ez_
        Q[:, 0] = x * np.cos(th) + z * np.sin(th)
        Q[:, 2] = ez_ - x * np.sin(th) + z * np.cos(th)
        return Q
    if abs(th) > 1e-3:
        V0 = _rot(V0); te = _rot(te)
        lm3 = {k: _rot(v)[0] for k, v in lm3.items()}
        log(f"DBG face turned {np.degrees(th):.1f} deg") if __import__("os").environ.get("MF_DEBUG") else None
    lm2 = {k: (float(v[0]), float(v[1])) for k, v in lm3.items()}
    # depth: the template's eye front at the generated face's surface between the eyes and the nose
    band = (np.abs(P[:, 0] - cx) < 0.6 * half) & (P[:, 1] < ey + 0.05 * span) & (P[:, 1] > ey - 0.3 * span)
    if band.sum() < 10:
        return False
    z_face = float(np.percentile(P[band, 2], 90))
    zt_mid = float(np.max(V0[(np.abs(V0[:, 0]) < 0.3) & (V0[:, 1] < 0.05) & (V0[:, 1] > -0.3), 2]))
    # (a narrower face is also a shallower one: a narrow face with the template's full depth sticks out like a muzzle)
    sz = 0.5 * (1.0 + sx)
    W = np.stack([cx + V0[:, 0] * span * sx, ey + V0[:, 1] * span, z_face + (V0[:, 2] - zt_mid) * span * sz], 1)
    # bend the template so its eyes, nose tip, mouth and chin land exactly under the drawn ones (drawn anime faces
    # put the nose and mouth higher, the eyes closer and often turn the face a little); the rim stays put
    src, dst = [], []
    for key, tp in (("eye_L", (te[0, 0], te[0, 1])), ("eye_R", (te[1, 0], te[1, 1])), ("nose", lm2["nose"]), ("mouth", lm2["mouth"]),
                    ("chin", lm2["chin"])):
        if key not in pts:
            continue
        if key.startswith("eye") and (te[0, 0] > 0) != (eL[0] > eR[0]):
            tp = (-tp[0], tp[1])
        b = np.array([cx + tp[0] * span * sx, ey + tp[1] * span])
        d = np.clip(np.asarray(pts[key][:2], float) - b, -0.22 * span, 0.22 * span)
        src.append(b); dst.append(d)
    if len(src) >= 3:
        from scipy.interpolate import RBFInterpolator
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.stack([cx + 1.25 * span * np.cos(ang), ey - 0.45 * span + 0.95 * span * np.sin(ang)], 1)
        A = np.concatenate([np.array(src), ring]); D = np.concatenate([np.array(dst), np.zeros((len(ring), 2))])
        f_ = RBFInterpolator(A / span, D / span, kernel="thin_plate_spline", smoothing=1e-4)
        W[:, :2] += f_(W[:, :2] / span) * span
        if __import__("os").environ.get("MF_DEBUG"):
          log("DBG face warp " + " ".join(f"{k}:{np.round(d / span, 3)}" for k, d in zip(
            [k for k in ("eye_L", "eye_R", "nose", "mouth", "chin") if k in pts], dst)))
    # the template's front surface as a height map (x, y) -> z, to know what it hides
    gx = np.linspace(W[:, 0].min(), W[:, 0].max(), 120); gy = np.linspace(W[:, 1].min(), W[:, 1].max(), 160)
    H = np.full((len(gy), len(gx)), np.nan)
    ix = np.clip(((W[:, 0] - gx[0]) / (gx[1] - gx[0])).round().astype(int), 0, len(gx) - 1)
    iy = np.clip(((W[:, 1] - gy[0]) / (gy[1] - gy[0])).round().astype(int), 0, len(gy) - 1)
    Hf = np.full(H.size, -1e9); np.maximum.at(Hf, iy * len(gx) + ix, W[:, 2]); H = Hf.reshape(H.shape)
    from scipy import ndimage
    cov = H > -1e8
    cov = ndimage.binary_closing(cov, iterations=3)
    Hc = np.where(H > -1e8, H, np.nan)
    idx = ndimage.distance_transform_edt(np.isnan(Hc), return_distances=False, return_indices=True)
    Hc = Hc[tuple(idx)]
    inner = cov
    inner_wide = ndimage.binary_dilation(cov, iterations=10)
    # remove the generated face where it would show through or in front of the new one (skin only: hair in
    # front of the face stays)
    from scipy.spatial import cKDTree
    Ps, _, Cs = texproj.sample_colours(model, 300000)
    Ls = texproj._srgb2lab(np.clip(Cs, 0, 1)); sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    tree = cKDTree(Ps)
    top = (np.linalg.norm((Ps - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps[:, 1] > head_c[1] + 0.6 * head_r)
    hl = np.median(Ls[top], 0) if top.sum() > 30 else None
    removed = 0
    for p in model.prims:
        Fp = p.idx.reshape(-1, 3)
        if not len(Fp):
            continue
        c = p.pos[Fp].mean(1)
        jx = np.clip(((c[:, 0] - gx[0]) / (gx[1] - gx[0])).round().astype(int), 0, len(gx) - 1)
        jy = np.clip(((c[:, 1] - gy[0]) / (gy[1] - gy[0])).round().astype(int), 0, len(gy) - 1)
        inbox = (c[:, 0] >= gx[0]) & (c[:, 0] <= gx[-1]) & (c[:, 1] >= gy[0]) & (c[:, 1] <= gy[-1])
        inside = inner[jy, jx] & inbox
        # the generator's own eyes and lashes reach a little past the new face's outline: dark specks there
        near_out = inner_wide[jy, jx] & inbox & ~inside
        front = c[:, 2] > Hc[jy, jx] - 0.3 * span
        cand = np.where(inside & front & (c[:, 2] > z_face - 1.0 * span))[0]
        if not len(cand):
            continue
        _, nn = tree.query(c[cand])
        lab = Ls[nn]
        skinish = np.linalg.norm(lab[:, 1:] - sk[1:], axis=1) < 22
        # (near the template's surface everything goes: the old face's features, its blotches)
        close = (c[cand, 2] - Hc[jy[cand], jx[cand]]) < 0.12 * span
        kill = np.zeros(len(Fp), bool); # (dark bits close to the template are the generator's own eyes and lashes; hair has the hair's hue)
        hairish = np.linalg.norm(lab[:, 1:] - hl[1:], axis=1) < 18 if hl is not None else np.zeros(len(cand), bool)
        # (anything of the old face standing out in front of the new one - its nose, a cheek - goes too)
        infront = (c[cand, 2] - Hc[jy[cand], jx[cand]]) > 0.01 * span
        kill[cand[skinish | (close | infront) & ~hairish]] = True
        no = np.where(near_out & front & (c[:, 1] > ch[1] + 0.45 * span))[0]
        if len(no):
            _, nn2 = tree.query(c[no]); lab2 = Ls[nn2]
            dk = (lab2[:, 0] < sk[0] - 40) & ~((np.linalg.norm(lab2[:, 1:] - hl[1:], axis=1) < 18) if hl is not None else False)
            kill[no[dk]] = True
        if kill.any():
            p.idx = Fp[~kill].reshape(-1).astype(np.uint32); removed += int(kill.sum())
    # the new face's picture: the drawing, mapped onto the template through the SAME pairs of points (the
    # template's eyes, nose tip, mouth and chin <-> the drawn ones), so the drawn nose is painted exactly on
    # the 3-D nose, the mouth on the lips and the eyes in the eye hollows - whatever the rest of the
    # projection does. Only the eyes, brows, nose tip and mouth of the drawing are kept; the rest is skin.
    uv, img = None, None
    try:
        uv, img = _landmark_texture(V0, te, pts, skin_srgb, log, lm2)
    except Exception as ex:
        log(f"DBG face texture failed: {ex}") if __import__("os").environ.get("MF_DEBUG") else None
    if img is None:
        img = Image.new("RGB", (4, 4), tuple(int(round(c * 255)) for c in np.clip(skin_srgb, 0, 1)))
    b = io.BytesIO(); img.save(b, "PNG")
    model.image_bytes.append(b.getvalue()); model.images.append({"mimeType": "image/png"})
    tex = {"source": len(model.images) - 1}
    if model.samplers:
        tex["sampler"] = 0
    model.textures.append(tex)
    model.materials.append({"name": "tmpl_face", "pbrMetallicRoughness": {"baseColorTexture": {"index": len(model.textures) - 1},
                                                                          "metallicFactor": 0.0, "roughnessFactor": 0.8}})
    # at the temples the model has hair where the template still has skin: there the template would stand out
    # of the hair as a flat skin-coloured wedge
    if hl is not None:
        vc = V0[F0].mean(1); wc = W[F0].mean(1)
        side = (np.abs(vc[:, 0]) > 0.6) & (vc[:, 1] > -0.15)
        if side.any():
            _, nn3 = tree.query(wc[side]); l3 = Ls[nn3]
            hairy = np.linalg.norm(l3[:, 1:] - hl[1:], axis=1) < 18
            drop = np.zeros(len(F0), bool); drop[np.where(side)[0][hairy]] = True
            F0 = F0[~drop]
    fn = np.cross(W[F0[:, 1]] - W[F0[:, 0]], W[F0[:, 2]] - W[F0[:, 0]])
    N = np.zeros_like(W)
    for k in range(3):
        np.add.at(N, F0[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if (N[:, 2] > 0).mean() < 0.5:
        F0 = F0[:, ::-1]; N = -N
    pr = glb.Prim(); pr.pos = W.astype(np.float32); pr.nrm = N.astype(np.float32)
    pr.uv = (np.full((len(W), 2), 0.5) if uv is None else uv).astype(np.float32); pr.idx = F0.reshape(-1).astype(np.uint32)
    pr.material = len(model.materials) - 1
    model.prims.append(pr)
    model._face_marks = {"eye_L": np.array([eL[0], eL[1], z_face]), "eye_R": np.array([eR[0], eR[1], z_face]), "chin_y": float(ch[1])}
    log(f"顔をアニメ調3Dモデルの顔の形で作り直しました(元の顔 {removed} 面を置き換え)")
    return True


def _feature_alpha(im, skin_srgb, kp68, hair_lab=None):
    """0..1 per pixel: 1 where the drawing shows the eyes, brows, nose tip or mouth (kp68 = the 68 face points
    in this image's pixels), 0 for plain skin, jaw outline, cheek hatching and hair shadows"""
    from scipy import ndimage as _nd
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    lab = texproj._srgb2lab(im.reshape(-1, 3)).reshape(im.shape)
    a = np.clip((np.linalg.norm(lab - sk, axis=-1) - 10) / 10, 0, 1)
    px, py = kp68[:, 0], kp68[:, 1]
    h, w = im.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    keep = np.zeros((h, w), bool)
    eye_w = np.hypot(px[45] - px[36], py[45] - py[36]) / 2 + 1e-6
    # eyes with lashes and brows only: a 3-D face shows its nose and the lips' shape by its own shading, so the
    # drawing's nose mark, shadows and lip colour are not painted (painted they look drawn on a 3-D surface)
    for ids, padx, pady, up in ((range(17, 22), 0.25, 0.25, 0.0), (range(22, 27), 0.25, 0.25, 0.0),
                                (range(36, 42), 0.35, 0.55, 0.15), (range(42, 48), 0.35, 0.55, 0.15)):
        ids = list(ids)
        cx_, cy_ = px[ids].mean(), py[ids].mean() - up * eye_w
        rx = (px[ids].max() - px[ids].min()) / 2 + padx * eye_w
        ry = (py[ids].max() - py[ids].min()) / 2 + pady * eye_w
        keep |= ((xx - cx_) / max(rx, 1)) ** 2 + ((yy - cy_) / max(ry, 1)) ** 2 < 1
    keepf = _nd.gaussian_filter(keep.astype(np.float32), max(1.0, 0.004 * w))
    a = a * np.clip(keepf * 1.5, 0, 1)
    # the mouth: only its drawn line (the dark stroke), thin and clean
    mo = np.zeros((h, w), bool)
    ids = list(range(48, 68))
    cx_, cy_ = px[ids].mean(), py[ids].mean()
    rx = (px[ids].max() - px[ids].min()) / 2 + 0.12 * eye_w; ry = (py[ids].max() - py[ids].min()) / 2 + 0.1 * eye_w
    mo = ((xx - cx_) / max(rx, 1)) ** 2 + ((yy - cy_) / max(ry, 1)) ** 2 < 1
    line = mo & (lab[..., 0] < sk[0] - 22)
    line = _nd.binary_opening(line, iterations=1) | (line & _nd.binary_erosion(line, iterations=0) if False else line)
    a = np.maximum(a, 0) * 1.0
    # (only the mouth's own stroke: the biggest dark piece; nostril marks or specks near it go)
    lb_, n_ = _nd.label(line)
    if n_ > 1:
        sz = _nd.sum(line, lb_, range(1, n_ + 1))
        line = lb_ == (np.argmax(sz) + 1)
    a = np.where(mo, np.clip(_nd.gaussian_filter(line.astype(np.float32), 0.8) * 1.6, 0, 1), a)
    # small isolated marks (dots under the eyes and so on) read as moles on a 3-D face: they go
    big = a > 0.35
    lb_, n_ = _nd.label(big)
    if n_ > 0:
        sz = _nd.sum(big, lb_, range(1, n_ + 1))
        small = np.isin(lb_, np.where(sz < 0.0004 * h * w)[0] + 1)
        a = np.where(_nd.binary_dilation(small, iterations=2), 0, a)
    if hair_lab is not None:
        # (the drawn fringe over the brows and eyes: on the 3-D model that hair is the modelled hair, painted on
        #  the skin it would show as red strokes on the forehead once the strands are lifted off the eyes)
        hl_ = np.asarray(hair_lab)
        hue_ok = np.linalg.norm(lab[..., 1:] / (np.linalg.norm(lab[..., 1:], axis=-1, keepdims=True) + 1e-6)
                                - hl_[1:] / (np.linalg.norm(hl_[1:]) + 1e-6), axis=-1) < 0.35
        chroma = np.linalg.norm(lab[..., 1:], axis=-1)
        # hair and its darker outlines (same hue, coloured); black lashes and the white of the eyes stay
        hr = hue_ok & (chroma > 0.25 * np.linalg.norm(hl_[1:]))
        hr = _nd.binary_opening(hr, iterations=1)
        # (not on the eyes themselves, and not down at the mouth: the red lips stay)
        eyes_ = np.zeros_like(hr)
        for ids in (range(36, 42), range(42, 48)):
            q = np.stack([px[list(ids)], py[list(ids)]], 1); c_ = q.mean(0)
            rx_ = (q[:, 0].max() - q[:, 0].min()) * 0.6 + 2; ry_ = (q[:, 1].max() - q[:, 1].min()) * 0.8 + 2
            eyes_ |= ((xx - c_[0]) / rx_) ** 2 + ((yy - c_[1]) / ry_) ** 2 < 1
        hr &= ~eyes_ & (yy < py[48:68].min() - 0.15 * eye_w)
        a = a * (1 - _nd.gaussian_filter(hr.astype(np.float32), 1.5))
    return a


def clean_decal(model, skin_srgb, log=print, pose=None):
    """On the painted face, the drawing's soft shading and the generator's blotches become plain skin; the
    drawn lines and colours (eyes, brows, lashes, mouth, blush) stay."""
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    n = 0
    for mt in model.materials:
        if mt.get("name") != "mf_face":
            continue
        t = (mt.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not t:
            continue
        s = model.textures[t["index"]]["source"]
        im = np.asarray(Image.open(io.BytesIO(model.image_bytes[s])).convert("RGB")).astype(np.float32) / 255
        lab = texproj._srgb2lab(im.reshape(-1, 3)).reshape(im.shape)
        d = np.linalg.norm(lab - sk, axis=-1)
        a = np.clip((d - 10) / 10, 0, 1)                       # 0 = skin-ish, 1 = a drawn feature
        crop = getattr(model, "_decal_crop", None)
        if pose is not None and crop is not None and len(pose["kp"]) >= 91:
            # only the eyes with their brows and lashes, the nose's tip and the mouth keep the drawing: the
            # drawn outline of the jaw, hatching on the cheeks and hair shadows are not part of a 3-D face
            x0, y0, x1, y1, W_, H_ = crop
            kp = np.asarray(pose["kp"], float)[23:91] * (W_ / pose["shape"][1])
            h, w = im.shape[:2]
            px = (kp[:, 0] - x0) / (x1 - x0) * w; py = (kp[:, 1] - y0) / (y1 - y0) * h
            yy, xx = np.mgrid[0:h, 0:w]
            keep = np.zeros((h, w), bool)
            eye_w = np.hypot(px[45] - px[36], py[45] - py[36]) / 2 + 1e-6
            for ids, padx, pady, up in ((range(17, 22), 0.25, 0.25, 0.0), (range(22, 27), 0.25, 0.25, 0.0),
                                        (range(36, 42), 0.35, 0.55, 0.15), (range(42, 48), 0.35, 0.55, 0.15),
                                        (range(30, 36), 0.08, 0.06, 0.0), (range(48, 68), 0.18, 0.12, 0.0)):
                ids = list(ids)
                cx_, cy_ = px[ids].mean(), py[ids].mean() - up * eye_w
                rx = (px[ids].max() - px[ids].min()) / 2 + padx * eye_w
                ry = (py[ids].max() - py[ids].min()) / 2 + pady * eye_w
                keep |= ((xx - cx_) / max(rx, 1)) ** 2 + ((yy - cy_) / max(ry, 1)) ** 2 < 1
            from scipy import ndimage as _nd
            keepf = _nd.gaussian_filter(keep.astype(np.float32), 2.0)
            a = a * np.clip(keepf * 1.5, 0, 1)
        a = a[..., None]
        out = im * a + np.asarray(skin_srgb, float)[None, None] * (1 - a)
        b = io.BytesIO(); Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
        model.image_bytes[s] = b.getvalue(); model.images[s]["mimeType"] = "image/png"
        n += 1
    if n:
        log("顔の肌のムラを消して、目・眉・口など描かれた所だけ残しました")


def _landmark_texture(V0, te, pts, skin_srgb, log, lm2=None):
    lm2 = lm2 or {"nose": NOSE, "mouth": MOUTH, "chin": (0.0, -1.0)}
    """UVs for the template's vertices and the texture they point into: a thin-plate warp from the template's
    face points to the drawing's (eyes, nose tip, mouth, chin; a ring further out follows the best similarity
    so the warp stays calm away from the features)"""
    pose, path = pts.get("_pose"), pts.get("_path")
    if pose is None or path is None:
        return None, None
    from scipy.interpolate import RBFInterpolator
    rgb, _ = texproj.picture(path, 2048)
    k = rgb.shape[1] / pose["shape"][1]
    kp = refined_kp(pose, path) * k
    sc = np.asarray(pose["sc"], float)[23:91]
    eR, eL = kp[36:42].mean(0), kp[42:48].mean(0)
    if eL[0] < eR[0]:
        eL, eR = eR, eL
    pos_eye = te[0] if te[0, 0] > 0 else te[1]            # the template eye on the +x (picture right) side
    neg_eye = te[1] if te[0, 0] > 0 else te[0]
    src = [pos_eye[:2], neg_eye[:2], lm2["chin"]]
    dst = [eL, eR, kp[8]]
    if sc[30] >= 0.35:
        src.append(lm2["nose"]); dst.append(kp[30])
    if sc[[62, 66, 48, 54]].mean() >= 0.35:
        src.append(lm2["mouth"]); dst.append(0.5 * (kp[[62, 66]].mean(0) + kp[[48, 54]].mean(0)))
        if "mouth_l" in lm2:
            ml, mr = kp[48], kp[54]
            if ml[0] > mr[0]:
                ml, mr = mr, ml
            src += [lm2["mouth_l"], lm2["mouth_r"]]; dst += [ml, mr]
    eo = eye_openings(pose, path)
    if False and eo is not None and "eye_box" in lm2:
        for o, row in zip(eo, (lm2["eye_box"][1], lm2["eye_box"][0])):     # smaller-x eye <-> template's -x eye
            o = o * k
            # template: outer, inner, top, bottom -> left/right by the eye's side
            ox, ix, ty, by, cxe, cye = row
            l_t, r_t = (min(ox, ix), max(ox, ix))
            src += [(l_t, cye), (r_t, cye), (cxe, ty), (cxe, by)]
            dst += [o[0], o[1], o[2], o[3]]
    src = np.array(src, float); dst = np.array(dst, float)
    # template y is up, picture y is down
    S = src * [1, -1]
    # best similarity (scale + shift) for the ring
    ms, md = S.mean(0), dst.mean(0)
    scl = np.sqrt(((dst - md) ** 2).sum() / max(((S - ms) ** 2).sum(), 1e-9))
    ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = np.stack([1.4 * np.cos(ang), 0.45 + 1.1 * np.sin(ang)], 1)    # template coords, y down
    A = np.concatenate([S, ring]); D = np.concatenate([dst, (ring - ms) * scl + md])
    f_ = RBFInterpolator(A, D, kernel="thin_plate_spline", smoothing=1e-6)
    P = f_(V0[:, :2] * [1, -1])                              # picture pixel of every template vertex
    x0, y0 = P.min(0) - 4; x1, y1 = P.max(0) + 4
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(rgb.shape[1] - 1, x1), min(rgb.shape[0] - 1, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, None
    side = 1024
    crop = rgb[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
    cw, ch = crop.shape[1], crop.shape[0]
    im = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)).astype(np.float32) / 255
    kpc = np.stack([(kp[:, 0] - int(x0)) / cw * side, (kp[:, 1] - int(y0)) / ch * side], 1)
    pts["_kpc"] = kpc
    a = _feature_alpha(im, skin_srgb, kpc, pts.get("_hair_lab"))[..., None]
    out = im * a + np.asarray(skin_srgb, float)[None, None] * (1 - a)
    uv = np.stack([(P[:, 0] - int(x0)) / cw, (P[:, 1] - int(y0)) / ch], 1)
    return np.clip(uv, 0, 1), Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))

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


def _template(name):
    if name not in _H:
        d = dict(np.load(os.path.join(HEADS, name + ".npz")))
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
    F0 = F0[(V0[F0][:, :, 1] > NLO - 0.25).all(1)]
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
                   ("mouth", lm2["mouth"]), ("chin", lm2["chin"])):
        if k_ not in pts:
            continue
        if k_.startswith("eye") and (te[0, 0] > 0) != (eL[0] > eR[0]):
            tp = (-tp[0], tp[1])
        b = np.array([cx + tp[0] * span * sx, ey + tp[1] * span])
        src.append(b); dst.append(np.clip(np.asarray(pts[k_][:2], float) - b, -0.22 * span, 0.22 * span))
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
    idxs = ut.query_ball_point(Uw, 0.07)
    r_old = np.array([np.percentile(R0h[i], 25) if len(i) >= 3 else np.nan for i in idxs])
    ok = np.isfinite(r_old) & (wsk > 0)
    target = np.where(ok, 0.96 * np.nan_to_num(r_old), Rw)
    Rn = Rw + (target - Rw) * wsk
    # (and never out of the generated surface anywhere behind the face: a skull bulging through the hair)
    cap = np.isfinite(r_old) & (V0[:, 2] < -0.5) & (V0[:, 1] > -0.2) & (Rn > 0.97 * np.nan_to_num(r_old, nan=1e9))   # (the skull only, not the jaw)
    Rn[cap] = 0.97 * r_old[cap]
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
            onc = q[:, [0, 2]].mean(0)
            r_neck = float(np.percentile(np.linalg.norm(q[:, [0, 2]] - onc, axis=1), 35))
            tn = W[neck][np.abs(W[neck, 1] - (y_bot + 0.15 * span)) < 0.1 * span]
            if len(tn) > 5:
                r_t = float(np.median(np.linalg.norm(tn[:, [0, 2]] - nc, axis=1)))
                k = np.clip((NLO + 0.35 - V0[:, 1]) / 0.25, 0, 1)
                # (the generated "neck" there may include a choker or the hair: only a moderate change)
                s_ = float(np.clip(0.97 * r_neck / max(r_t, 1e-6), 0.85, 1.25))
                rel = W[:, [0, 2]] - nc
                newxz = (onc + rel * s_)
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
            rmax = 0.97 * rn[j][:, None]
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
        lowf = (c[cand, 1] < ey - 0.3 * span) & (c[cand, 1] > ey - 1.0 * span) & (np.abs(c[cand, 0] - cx) < 0.75 * span * sx) & \
               (c[cand, 2] > hc[2])
        kill |= lowf & ~hairish & (sd > -0.1 * span)
        # (under the chin only skin-like bits: a choker or a collar there stays)
        under = (c[cand, 1] <= ey - 1.0 * span) & (c[cand, 1] > ey - 1.25 * span) & (np.abs(c[cand, 0] - cx) < 0.75 * span * sx) & \
                (c[cand, 2] > hc[2]) & (np.linalg.norm(lab[:, 1:] - sk[1:], axis=1) < 35)
        kill |= under & ~hairish & (sd > -0.1 * span)
        # (inside the new head nothing can be seen; it goes too unless it is hair, which may come through it)
        kill |= (sd < -0.02 * span) & ~hairish & (c[cand, 1] > ey - 1.05 * span)   # (not round the neck: a choker stays)
        if kill.any():
            k_ = np.zeros(len(Fp), bool); k_[cand[kill]] = True
            p.idx = Fp[~k_].reshape(-1).astype(np.uint32); removed += int(kill.sum())
    # ---- check from the front: what covers the new face? Bits of the old face left in front of it are removed;
    # hair over the eyes is measured and reported
    rr_ = np.hypot((V0[:, 0]) / 1.0, (V0[:, 1] + 0.45) / 1.05)
    probe = np.where((wf > 0.95) & (rr_ < 1.0) & (V0[:, 2] > -0.4))[0]
    eyez = np.where((wf > 0.95) & (np.min(np.hypot(V0[:, None, 0] - te[None, :, 0], V0[:, None, 1] - te[None, :, 1]), 1) < 0.25))[0]
    stats = {}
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
        cover = np.zeros(len(fi), bool)
        for i0 in range(0, len(probe), 400):
            q = W[probe[i0:i0 + 400]]
            a, b, c = A_[fi][None], B_[fi][None], C_[fi][None]
            v0 = b - a; v1 = c - a; v2 = q[:, None, :] - a
            d00 = (v0[..., :2] ** 2).sum(-1); d01 = (v0[..., :2] * v1[..., :2]).sum(-1); d11 = (v1[..., :2] ** 2).sum(-1)
            d20 = (v2[..., :2] * v0[..., :2]).sum(-1); d21 = (v2[..., :2] * v1[..., :2]).sum(-1)
            den = d00 * d11 - d01 * d01 + 1e-18
            vv = (d11 * d20 - d01 * d21) / den; ww = (d00 * d21 - d01 * d20) / den; uu = 1 - vv - ww
            inside = (vv >= 0) & (ww >= 0) & (uu >= 0)
            z = uu * a[..., 2] + vv * b[..., 2] + ww * c[..., 2]
            hit = inside & (z > q[:, None, 2] + 0.01 * span)
            cover |= hit.any(0)
            if i0 == 0:
                pass
        kill = cover & ~hairf
        if kill.any():
            k_ = np.zeros(len(Fp), bool); k_[fi[kill]] = True
            p.idx = Fp[~k_].reshape(-1).astype(np.uint32)
            stats["bits"] = stats.get("bits", 0) + int(kill.sum())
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
        _prim(F0[ff], _mat("tmpl_face", img), uv)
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

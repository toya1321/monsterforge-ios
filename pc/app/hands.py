"""Open hands rebuilt from the drawing.

The generator often melts the fingers of an open hand into one paddle. When the pose reader sees all
21 points of a hand clearly in the front picture (and the hand holds nothing), the hand is rebuilt as one
smooth surface along those points: palm, five fingers with their joints, in the drawing's pose. Depth comes
from the generated hand itself (the drawing has none)."""
import numpy as np

from . import glb, texproj
from .legs import _rcone, _smin, fix_winding, _srgb_to_linear

FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def _hand_ok(kp, sc):
    """21 clear points with plausible finger lengths"""
    if sc.mean() < 0.7 or sc.min() < 0.5:
        return False
    w = kp[0]
    palm = np.median([np.linalg.norm(kp[m] - w) for m in (5, 9, 13, 17)])
    if palm < 3:
        return False
    for ch in FINGERS[1:]:
        ln = sum(np.linalg.norm(kp[ch[i + 1]] - kp[ch[i]]) for i in range(3))
        if not (0.35 * palm < ln < 1.6 * palm):
            return False
    return True


def rebuild_hands(model, poses, front_path, markers, skin_srgb, log=print, held=()):
    """poses: the parts.read_pictures() result. held: hand names ('hand_L', ...) that hold something."""
    r = (poses or {}).get("front")
    if not r:
        return 0
    kp_all, sc_all = np.asarray(r["kp"], float), np.asarray(r["sc"], float)
    if len(kp_all) < 133:
        return 0
    allP = model.all_pos
    H = allP[:, 1].max() - allP[:, 1].min()
    _, mask = texproj.picture(front_path, max(r["shape"][:2]))
    Q, _ = texproj._yaw(allP, 0)
    lo, cs, iou = texproj.fit(Q, mask)
    if iou < 0.6:
        return 0
    done = 0
    for name, a in (("hand_L", 91), ("hand_R", 112)):
        if name in held or name not in markers:
            continue
        kp, sc = kp_all[a:a + 21], sc_all[a:a + 21]
        if not _hand_ok(kp, sc):
            continue
        X = np.stack([lo[0] + kp[:, 0] * cs, lo[1] - kp[:, 1] * cs], 1)
        # the drawn hand must be where the model's hand is
        hm = np.asarray(markers[name], float)
        if np.linalg.norm(X.mean(0) - hm[:2]) > 0.06 * H:
            continue
        wm = markers.get("wrist_" + name[-1])
        try:
            em = markers.get("elbow_" + name[-1])
            if wm is None or em is None:
                continue
            if _rebuild_one(model, X, hm, H, skin_srgb, log, name, np.asarray(wm, float), np.asarray(em, float)):
                done += 1
        except Exception as ex:
            log(f"(手の作り直しはスキップ: {ex})")
    return done


def _rebuild_one(model, X2, hm, H, skin_srgb, log, name, wm, em):
    from skimage.measure import marching_cubes
    from scipy import ndimage
    hl = np.linalg.norm(X2[12] - X2[0])                  # wrist to middle fingertip = hand length
    if hl < 0.04 * H or hl > 0.16 * H:
        return False
    P = np.concatenate([p.pos for p in model.prims])
    adir = wm - em; adir /= np.linalg.norm(adir) + 1e-12          # the model's forearm, toward the hand
    # the model's own hand: past the wrist, near the hand
    cut = wm + adir * 0.02 * hl
    own = P[((P - cut) @ adir > 0) & (np.linalg.norm(P - hm, axis=1) < 1.3 * hl)]
    if len(own) < 50:
        return False
    d0 = X2.mean(0) - X2[0]; d0 /= np.linalg.norm(d0) + 1e-12
    ext = np.percentile(np.linalg.norm(own - cut, axis=1), 97)
    k = float(np.clip(ext / hl, 0.8, 1.2))
    X2 = X2[0] + (X2 - X2[0]) * k; hl *= k
    # cut it off, and find the open end of the arm that is left (centre and size of the wrist). A sleeve or
    # cuff reaching over the wrist (not skin-coloured) stays: only skin goes, and anything well past the wrist
    from scipy.spatial import cKDTree
    Ps_, _, Cs_ = texproj.sample_colours(model, 200000)
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    ctree = cKDTree(Ps_); Ls_ = texproj._srgb2lab(np.clip(Cs_, 0, 1))
    removed = 0; ring = []
    for p in model.prims:
        if p.pos is None or len(p.pos) == 0:
            continue
        Fp = p.idx.reshape(-1, 3)
        c = p.pos[Fp].mean(1)
        along = (c - cut) @ adir
        past = (along > 0) & (np.linalg.norm(c - hm, axis=1) < 1.3 * hl)
        if past.any():
            ip = np.where(past)[0]
            _, nn = ctree.query(c[ip])
            skin_like = (np.linalg.norm(Ls_[nn] - sk, axis=1) < 28) & (np.hypot(Ls_[nn, 1], Ls_[nn, 2]) > 0.55 * np.hypot(sk[1], sk[2]))
            keep = ~skin_like & (along[ip] < 0.3 * hl)          # the cuff over the wrist
            past[ip[keep]] = False
        if past.any():
            vin = np.zeros(len(p.pos), bool); vin[Fp[past].ravel()] = True
            vout = np.zeros(len(p.pos), bool); vout[Fp[~past].ravel()] = True
            edge = vin & vout & ((p.pos - cut) @ adir > -0.15 * hl)
            ring.append(p.pos[edge])
            p.idx = Fp[~past].reshape(-1).astype(np.uint32); removed += int(past.sum())
    ring = np.concatenate(ring) if ring else np.zeros((0, 3))
    if len(ring) >= 6:
        wc = ring.mean(0); wr_r = float(np.clip(np.median(np.linalg.norm(ring - wc, axis=1)), 0.05 * hl, 0.14 * hl))
    else:
        wc = cut; wr_r = 0.1 * hl
    X2 = X2 + (wc[:2] - X2[0])                       # the drawn wrist on the model's wrist
    # depth of every point from the generated hand (front-most surface there, then smoothed along the hand)
    near_hand = np.linalg.norm(P - hm, axis=1) < 1.2 * hl
    Ph = P[near_hand]
    if len(Ph) < 50:
        return False
    z = np.empty(21)
    for i in range(21):
        d = np.hypot(Ph[:, 0] - X2[i, 0], Ph[:, 1] - X2[i, 1])
        k = d < 0.08 * hl
        if k.sum() < 3:
            k = d < np.sort(d)[min(20, len(d) - 1)] + 1e-9
        z[i] = np.median(Ph[k, 2])
    # a hand is nearly flat: depths follow a plane fitted through them (no fingers jumping in depth)
    A = np.c_[X2, np.ones(21)]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    zp = A @ coef
    # (game hands are flat and calm: fingers follow the hand's plane, they do not wander in depth)
    z = zp + np.clip(z - zp, -0.04 * hl, 0.04 * hl)
    z_raw = z.copy()
    z = z - z[0] + wc[2]                         # the wrist joins the arm where it is
    K = np.c_[X2, z]
    # Fingers pointing toward (or away from) the viewer look short in a drawing. A finger is given its real
    # length again (proportions of an anime game hand: segments as fractions of the palm's length), the
    # missing part going into depth - toward where the generated hand's fingertips are.
    SEG = [(0.71, 0.43, 0.33), (0.5, 0.31, 0.35), (0.56, 0.35, 0.37), (0.53, 0.33, 0.36), (0.47, 0.27, 0.29)]
    palm = np.linalg.norm(X2[9] - X2[0])         # (the drawing's own palm sets the scale)
    for f, ch in enumerate(FINGERS):
        sgn = 1.0 if z_raw[ch[3]] >= z_raw[ch[0]] else -1.0
        prev2 = X2[ch[0]]; prev3 = K[ch[0]].copy()
        for i in range(3):
            b = ch[i + 1]
            v2 = X2[b] - prev2; l2 = np.linalg.norm(v2)
            want = SEG[f][i] * palm
            dz = (z[b] - z[ch[i]])
            if f > 0 and l2 < 0.85 * want:   # clearly short: the rest goes into depth (not for the thumb)
                dz = dz + sgn * min(np.sqrt(max(want ** 2 - l2 ** 2, 0.0)), 0.8 * want)
            prev2 = X2[b]
            nb = prev3 + np.r_[v2, dz]
            K[b] = nb; prev3 = nb
    # a clean hand made like a game character's (a template hand, posed to the drawing); the implicit hand
    # below is only the fallback
    try:
        if _template_hand(model, K, name, hl, wc, wr_r, adir, skin_srgb, own_ext=ext):
            side = "左手" if name == "hand_L" else "右手"
            log(f"{side}をゲームキャラの手の形で、絵の指のポーズに合わせて作り直しました(元の手 {removed} 面を置き換え)")
            return True
    except Exception as ex:
        log(f"(手のテンプレートは使えませんでした: {ex})")
    # implicit hand
    allK = np.vstack([K, wc - adir * 0.1 * hl])
    lo = allK.min(0) - 0.25 * hl; hi = allK.max(0) + 0.25 * hl
    vox = hl / 48
    n = np.ceil((hi - lo) / vox).astype(int) + 1
    g = [lo[i] + np.arange(n[i]) * vox for i in range(3)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    # proportions measured on an anime game model (VRoid sample): fingers ~0.09 of the hand's length thick,
    # palm ~0.22 thick at the knuckles, fingers side by side with only small gaps
    r_f = 0.047 * hl
    wr = K[0]; mc = K[[5, 9, 13, 17]]
    # the wrist grows out of the arm's open end (a little way back inside it, so no gap can show)
    D = _rcone(G, wc - adir * 0.06 * hl, wr, 0.7 * wr_r, 0.095 * hl)
    # palm: a soft slab between wrist and knuckles
    for m in mc:
        D = _smin(D, _rcone(G, wr, m, 0.1 * hl, 0.085 * hl), 0.04 * hl)
    for i in range(3):
        D = _smin(D, _rcone(G, mc[i], mc[i + 1], 0.08 * hl, 0.08 * hl), 0.04 * hl)
    D = _smin(D, _rcone(G, wr, K[1], 0.09 * hl, 0.07 * hl), 0.04 * hl)    # the thumb's base
    # the ball of the thumb and the web between thumb and index finger (a thumb is no stick on the wrist)
    D = _smin(D, _rcone(G, K[1], K[5], 0.08 * hl, 0.06 * hl), 0.05 * hl)
    D = _smin(D, _rcone(G, K[1] + 0.35 * (K[2] - K[1]), K[5], 0.06 * hl, 0.05 * hl), 0.05 * hl)
    for f, ch in enumerate(FINGERS):
        rr = (1.2 if f == 0 else 1.0 - 0.08 * max(0, f - 2)) * r_f
        for i in range(3):
            a, b = K[ch[i]], K[ch[i + 1]]
            D = _smin(D, _rcone(G, a, b, rr * (1 - 0.08 * i), rr * (0.92 - 0.08 * i)), 0.015 * hl)
    vol = ndimage.gaussian_filter(D.reshape(tuple(n)), 0.7)
    if vol.min() > 0:
        return False
    V, F, N, _ = marching_cubes(vol, 0.0, spacing=(vox, vox, vox))
    V = V + lo
    N = -N                                   # (marching cubes' normals point into the hand here)
    F = fix_winding(V, N, F)
    lin = [float(c_) for c_ in _srgb_to_linear(skin_srgb)]
    mi = None
    for i, mt in enumerate(model.materials):
        if mt.get("name") == "hand_skin":
            mi = i
    if mi is None:
        model.materials.append({"name": "hand_skin", "pbrMetallicRoughness": {"baseColorFactor": [*lin, 1.0],
                                                                               "metallicFactor": 0.0, "roughnessFactor": 0.65}})
        mi = len(model.materials) - 1
    pr = glb.Prim(); pr.pos = V.astype(np.float32); pr.nrm = N.astype(np.float32)
    pr.idx = F.reshape(-1).astype(np.uint32); pr.material = mi
    model.prims.append(pr)
    # nails on the back of each fingertip
    try:
        from . import nails as _nails
        x_f = K[9] - K[0]; y_t = K[5] - K[17]
        back_n = np.cross(x_f, y_t) * (-1.0 if name == "hand_L" else 1.0)
        back_n /= np.linalg.norm(back_n) + 1e-12
        items = []
        for f, ch in enumerate(FINGERS):
            rr = (1.2 if f == 0 else 1.0 - 0.08 * max(0, f - 2)) * r_f * 0.76
            tip, prev = K[ch[3]], K[ch[2]]
            seg = np.linalg.norm(tip - prev)
            toward = (prev - tip) / (seg + 1e-12)
            # (on the surface of the fingertip: its axis + the finger's radius toward the back)
            rt = rr * 0.76 / 0.76       # radius at the fingertip
            items.append((tip + toward * rt * 0.5 + back_n * rt * 0.9, toward, back_n,
                          min(seg * 0.55, rt * 1.9), rt * 1.3, rt * 0.14))
        _nails.add_nails(model, items, skin_srgb)
    except Exception:
        pass
    side = "左手" if name == "hand_L" else "右手"
    log(f"{side}を絵の指の形どおりに作り直しました(指5本、元の手 {removed} 面を置き換え)")
    return True


_TEMPLATE = None


def _load_template():
    global _TEMPLATE
    if _TEMPLATE is None:
        import os
        d = np.load(os.path.join(os.path.dirname(__file__), "assets", "hand_template.npz"))
        _TEMPLATE = {k: d[k] for k in d.files}
    return _TEMPLATE


def _rot_between(a, b):
    """rotation matrix turning direction a onto direction b"""
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.9999:
        ax = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _template_hand(model, K, name, hl, wc, wr_r, adir, skin_srgb, own_ext=None):
    """The hand of an anime game model (a VRoid sample hand: slim straight fingers, flat palm, clean surface),
    turned, scaled and its fingers bent to the drawing's finger points (K: 21 points, 3-D)."""
    T = _load_template()
    V0 = T["V"].astype(float); F0 = T["F"].astype(int); W = T["W"].astype(float)
    JP = T["JP"].astype(float); JE = T["JE"].astype(float)
    right = name == "hand_R"
    if right:                                   # the template is a left hand: mirror it
        mir = np.array([-1.0, 1, 1])
        V0 = V0 * mir; JP = JP * mir; JE = JE * mir; F0 = F0[:, ::-1]
    # template frame: fingers ex, back of the hand ey (up in its T-pose), ez = ex x ey
    ex = JP[7] - JP[0]; ex /= np.linalg.norm(ex)
    ey = np.array([0, 1.0, 0]); ey -= ex * (ey @ ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    # target frame from the drawing
    tx = K[9] - K[0]; tx /= np.linalg.norm(tx) + 1e-12
    side = K[5] - K[17]; side -= tx * (side @ tx); side /= np.linalg.norm(side) + 1e-12
    tz = -side if right else side
    ty = np.cross(tz, tx)
    Rg = np.stack([tx, ty, tz], 1) @ np.stack([ex, ey, ez], 1).T
    tl = np.linalg.norm(JE[2] - JP[0])          # template: wrist to middle fingertip
    s = (own_ext if own_ext else hl) / tl
    s = float(np.clip(s, 0.75 * hl / tl, 1.3 * hl / tl))
    org = JP[0]
    place = lambda X: (X - org) @ Rg.T * s + wc - adir * 0.06 * hl   # (the wrist reaches into the arm)
    # bones: 0 hand, then thumb1..3, index1..3, middle1..3, ring1..3, little1..3
    chains = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]
    heads = place(JP); tails = np.zeros_like(heads)
    for f, ch in enumerate(chains):
        tails[ch[0]] = heads[ch[1]]; tails[ch[1]] = heads[ch[2]]; tails[ch[2]] = place(JE[f:f + 1])[0]
    Rb = [np.eye(3) for _ in range(16)]; newhead = heads.copy()
    for f, ch in enumerate(chains):
        kch = FINGERS[f]
        Racc = np.eye(3)
        prev_tail = None
        for i, b in enumerate(ch):
            h0 = heads[b]; t0 = tails[b]
            hd = h0 if i == 0 else prev_tail                 # the finger's root stays where the template has it
            rest = Racc @ (t0 - h0)
            want = K[kch[i + 1]] - K[kch[i]]
            if np.linalg.norm(want) < 1e-6:
                want = rest
            # (game hands bend gently: a joint turns at most 70 degrees away from its rest direction, and the
            #  drawing's direction is followed only most of the way)
            rn = rest / np.linalg.norm(rest); wn = want / np.linalg.norm(want)
            ang = np.arccos(np.clip(rn @ wn, -1, 1))
            lim = np.radians(70)
            k_ = 0.85 if ang * 0.85 <= lim else lim / max(ang, 1e-9)
            wd = rn * (1 - k_) + wn * k_
            Rstep = _rot_between(rest, wd)
            Racc = Rstep @ Racc
            Rb[b] = Racc; newhead[b] = hd
            prev_tail = hd + Racc @ (t0 - h0)
    # skin: every vertex follows its bones
    Vp = place(V0)
    Vn = np.zeros_like(Vp)
    for b in range(16):
        w = W[:, b]
        if not w.any():
            continue
        Vn += w[:, None] * ((Vp - heads[b]) @ Rb[b].T + newhead[b])
    # smooth normals
    fn = np.cross(Vn[F0[:, 1]] - Vn[F0[:, 0]], Vn[F0[:, 2]] - Vn[F0[:, 0]])
    N = np.zeros_like(Vn)
    for k in range(3):
        np.add.at(N, F0[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if (np.einsum("ij,ij->i", fn, Vn[F0].mean(1) - Vn.mean(0)) > 0).mean() < 0.5:
        F0 = F0[:, ::-1]; N = -N
    lin = [float(c_) for c_ in _srgb_to_linear(skin_srgb)]
    mi = next((i for i, mt in enumerate(model.materials) if mt.get("name") == "hand_skin"), None)
    if mi is None:
        model.materials.append({"name": "hand_skin", "pbrMetallicRoughness": {"baseColorFactor": [*lin, 1.0],
                                                                               "metallicFactor": 0.0, "roughnessFactor": 0.65}})
        mi = len(model.materials) - 1
    pr = glb.Prim(); pr.pos = Vn.astype(np.float32); pr.nrm = N.astype(np.float32)
    pr.idx = F0.reshape(-1).astype(np.uint32); pr.material = mi
    model.prims.append(pr)
    # (the template's wrist simply reaches into the arm or sleeve: a plug there would poke through the flat
    #  wrist or the cuff)
    try:
        raise RuntimeError("no plug")
        from skimage.measure import marching_cubes
        from scipy import ndimage
        a = wc - adir * 0.12 * hl; b = wc + adir * 0.1 * hl
        lo = np.minimum(a, b) - 0.15 * hl; hi = np.maximum(a, b) + 0.15 * hl
        vox = hl / 60; n = np.ceil((hi - lo) / vox).astype(int) + 1
        G = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * vox for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        # the template's own wrist: its open end, nearest the arm
        w0 = newhead[0]; ax_ = tx
        along = (Vn - w0) @ ax_
        ring_ = Vn[along < along.min() + 0.04 * hl]
        rad_ = np.linalg.norm((ring_ - w0) - np.outer((ring_ - w0) @ ax_, ax_), axis=1)
        r_end = float(np.median(rad_)) if len(rad_) > 3 else 0.08 * hl
        b = w0 + ax_ * (along.min() + 0.15 * hl)
        D = _rcone(G, a, b, min(0.85 * wr_r, 0.92 * r_end), 0.88 * r_end)     # (a slim wrist, never a ball)
        vol = ndimage.gaussian_filter(D.reshape(tuple(n)), 0.7)
        if vol.min() < 0:
            Vq, Fq, Nq, _ = marching_cubes(vol, 0.0, spacing=(vox, vox, vox))
            Vq = Vq + lo; Nq = -Nq; Fq = fix_winding(Vq, Nq, Fq)
            q = glb.Prim(); q.pos = Vq.astype(np.float32); q.nrm = Nq.astype(np.float32)
            q.idx = Fq.reshape(-1).astype(np.uint32); q.material = mi
            model.prims.append(q)
    except Exception:
        pass
    # nails: small and flush near each fingertip, on the back of the finger
    try:
        from . import nails as _nails
        items = []
        for f, ch in enumerate(chains):
            b = ch[2]
            tip = newhead[b] + Rb[b] @ (tails[b] - heads[b])
            d = tip - newhead[b]; ln = np.linalg.norm(d); d /= ln + 1e-12
            up = Rb[b] @ (Rg @ ey); up -= d * (up @ d); up /= np.linalg.norm(up) + 1e-12
            # radius of the fingertip from the template's own vertices there
            sel = W[:, b] > 0.6
            if sel.sum() < 6:
                continue
            Vb = Vn[sel]
            tip_x = ((Vb - newhead[b]) @ d).max()                     # the real end of the fingertip
            nl = min(ln * 0.55, 0.45 * tip_x)
            cx = tip_x - 0.62 * nl                                       # the nail's middle, back from the tip
            near_ = Vb[np.abs((Vb - newhead[b]) @ d - cx) < 0.25 * nl]
            if len(near_) < 3:
                continue
            # surface height on the back of the finger there, and the finger's width
            hgt = float(((near_ - newhead[b]) @ up).max())
            wid = float(np.ptp((near_ - newhead[b]) @ np.cross(d, up)))
            c_ = newhead[b] + d * cx + up * (hgt - 0.12 * nl)
            items.append((c_ + d * nl * 0.55, -d, up, nl, 0.62 * wid, 0.16 * nl))
        _nails.add_nails(model, items, skin_srgb)
    except Exception:
        pass
    return True

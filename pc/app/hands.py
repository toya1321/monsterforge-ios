"""Both hands rebuilt alike, with the hand of an anime game model.

The generator melts fingers into paddles, and a hand holding something comes out as a lump. Every hand of a
humanoid is replaced by the same template hand (slim straight fingers, flat palm, painted knuckles and nails),
so left and right always match. The template is turned, scaled and its fingers bent:
  - an open hand whose 21 finger points the pose reader sees clearly: to the drawing's finger pose;
  - a hand holding a ball: wrapped round the ball, the palm on it;
  - any other hand: a relaxed pose continuing the forearm."""
import numpy as np

from . import texproj, templates

FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
CHAINS = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]      # template bones per finger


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


def _rot_between(a, b):
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.9999:
        ax = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _rot_axis(axis, ang):
    a = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def rebuild_hands(model, poses, front_path, markers, skin_srgb, log=print, held=(), orbs=None):
    """poses: parts.read_pictures() result (may be empty). orbs: {hand name: (centre, radius)} of held balls."""
    orbs = orbs or {}
    allP = model.all_pos
    H = allP[:, 1].max() - allP[:, 1].min()
    # the drawing's finger points, mapped onto the model (front view)
    kpX = {}
    r = (poses or {}).get("front")
    if r is not None and len(r["kp"]) >= 133 and front_path:
        kp_all, sc_all = np.asarray(r["kp"], float), np.asarray(r["sc"], float)
        _, mask = texproj.picture(front_path, max(r["shape"][:2]))
        Q, _ = texproj._yaw(allP, 0)
        lo, cs, iou = texproj.fit(Q, mask)
        if iou >= 0.6:
            for name, a in (("hand_L", 91), ("hand_R", 112)):
                kp, sc = kp_all[a:a + 21], sc_all[a:a + 21]
                if _hand_ok(kp, sc):
                    kpX[name] = np.stack([lo[0] + kp[:, 0] * cs, lo[1] - kp[:, 1] * cs], 1)
    done = 0
    for name in ("hand_L", "hand_R"):
        sd = name[-1]
        if name not in markers or "wrist_" + sd not in markers or "elbow_" + sd not in markers:
            continue
        try:
            mode = "hold" if name in orbs else ("drawing" if name in kpX else "rest")
            if _rebuild_one(model, name, mode, kpX.get(name), orbs.get(name), markers, H, skin_srgb, log):
                done += 1
        except Exception as ex:
            log(f"(手の作り直しはスキップ: {ex})")
    return done


def _rebuild_one(model, name, mode, X2, orb, markers, H, skin_srgb, log):
    hm = np.asarray(markers[name], float); sd = name[-1]
    wm = np.asarray(markers["wrist_" + sd], float); em = np.asarray(markers["elbow_" + sd], float)
    adir = wm - em; adir /= np.linalg.norm(adir) + 1e-12
    hl0 = 0.1 * H                                         # a hand is about a tenth of the body's height
    if X2 is not None:
        hl_d = np.linalg.norm(X2[12] - X2[0])
        if 0.04 * H < hl_d < 0.16 * H:
            hl0 = hl_d
    P = np.concatenate([p.pos for p in model.prims])
    cut = wm + adir * 0.02 * hl0
    keep_ball = (lambda X: np.linalg.norm(X - orb[0], axis=1) < 1.04 * orb[1]) if orb is not None else (lambda X: np.zeros(len(X), bool))
    near = ((P - cut) @ adir > 0) & (np.linalg.norm(P - hm, axis=1) < 1.3 * hl0) & ~keep_ball(P)
    own = P[near]
    if len(own) < 50:
        return False
    ext = float(np.percentile(np.linalg.norm(own - cut, axis=1), 97))
    hl = float(np.clip(ext, 0.8 * hl0, 1.2 * hl0))
    # ---- cut the generated hand off (a cuff over the wrist and a held ball stay)
    from scipy.spatial import cKDTree
    Ps_, _, Cs_ = texproj.sample_colours(model, 200000)
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    ctree = cKDTree(Ps_); Ls_ = texproj._srgb2lab(np.clip(Cs_, 0, 1))
    removed = 0; ring = []; backup = []
    wc_guess = cut; hax = hm - cut; hax /= np.linalg.norm(hax) + 1e-12
    for p in model.prims:
        if p.pos is None or len(p.pos) == 0:
            continue
        Fp = p.idx.reshape(-1, 3)
        c = p.pos[Fp].mean(1)
        along = (c - cut) @ adir
        # (skin of the old hand a little before the cut, around the hand's own axis, goes too: the generated
        #  hand does not always end where the wrist joint was put)
        rel = c - wc_guess; dist_ax = np.linalg.norm(rel - np.outer(rel @ hax, hax), axis=1)
        zone = (np.linalg.norm(c - hm, axis=1) < 1.3 * hl) & (along > -0.12 * hl) & (dist_ax < 0.65 * hl)
        cand = zone & ((along > 0) | True)
        past = np.zeros(len(c), bool)
        if cand.any():
            ip = np.where(cand)[0]
            _, nn = ctree.query(c[ip])
            skin_like = (np.linalg.norm(Ls_[nn] - sk, axis=1) < 28) & (np.hypot(Ls_[nn, 1], Ls_[nn, 2]) > 0.55 * np.hypot(sk[1], sk[2]))
            ball = keep_ball(c[ip])
            # past the wrist: everything but a cuff and the ball's own surface; before it: only skin
            cuff = ~skin_like & (along[ip] < 0.15 * hl) & (dist_ax[ip] < 0.5 * hl)
            debris = np.zeros(len(ip), bool)
            if orb is not None:     # bits of the old fingers left floating just outside the ball
                dd = np.linalg.norm(c[ip] - orb[0], axis=1)
                debris = (dd >= 1.03 * orb[1]) & (dd < 1.25 * orb[1])
            take = np.where(along[ip] > 0, ~cuff & ~ball, (skin_like & ~ball) | debris)
            past[ip[take]] = True
        if past.any():
            vin = np.zeros(len(p.pos), bool); vin[Fp[past].ravel()] = True
            vout = np.zeros(len(p.pos), bool); vout[Fp[~past].ravel()] = True
            ring.append(p.pos[vin & vout & ((p.pos - cut) @ adir > -0.15 * hl)])
            backup.append((p, p.idx.copy()))
            p.idx = Fp[~past].reshape(-1).astype(np.uint32); removed += int(past.sum())
    ring = np.concatenate(ring) if ring else np.zeros((0, 3))
    wc = ring.mean(0) if len(ring) >= 6 else cut
    try:
        ok = _place_template(model, name, mode, X2, orb, wc, adir, hl, own, skin_srgb)
    except Exception:
        ok = False
    if not ok:                                            # put the generated hand back
        for p, idx in backup:
            p.idx = idx
        return False
    side = "左手" if sd == "L" else "右手"
    how = {"drawing": "絵の指のポーズ", "hold": "玉を握る形", "rest": "自然に開いた形"}[mode]
    log(f"{side}をゲームキャラの手で作り直しました({how}、元の手 {removed} 面を置き換え)")
    return True


def _drawing_points(X2, own, wc, hl):
    """the drawing's 21 finger points in 3-D (depth from the generated hand, foreshortened fingers lengthened)"""
    X2 = X2 + (wc[:2] - X2[0])
    z = np.empty(21)
    for i in range(21):
        d = np.hypot(own[:, 0] - X2[i, 0], own[:, 1] - X2[i, 1])
        k = d < 0.08 * hl
        if k.sum() < 3:
            k = d <= np.sort(d)[min(20, len(d) - 1)]
        z[i] = np.median(own[k, 2])
    A = np.c_[X2, np.ones(21)]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    zp = A @ coef
    z = zp + np.clip(z - zp, -0.04 * hl, 0.04 * hl)
    z_raw = z.copy(); z = z - z[0] + wc[2]
    K = np.c_[X2, z]
    SEG = [(0.71, 0.43, 0.33), (0.5, 0.31, 0.35), (0.56, 0.35, 0.37), (0.53, 0.33, 0.36), (0.47, 0.27, 0.29)]
    palm = np.linalg.norm(X2[9] - X2[0])
    for f, ch in enumerate(FINGERS):
        sgn = 1.0 if z_raw[ch[3]] >= z_raw[ch[0]] else -1.0
        prev2 = X2[ch[0]]; prev3 = K[ch[0]].copy()
        for i in range(3):
            b = ch[i + 1]
            v2 = X2[b] - prev2; l2 = np.linalg.norm(v2); want = SEG[f][i] * palm
            dz = z[b] - z[ch[i]]
            if f > 0 and l2 < 0.85 * want:
                dz = dz + sgn * min(np.sqrt(max(want ** 2 - l2 ** 2, 0.0)), 0.8 * want)
            prev2 = X2[b]; K[b] = prev3 + np.r_[v2, dz]; prev3 = K[b]
    return K


def _place_template(model, name, mode, X2, orb, wc, adir, hl, own, skin_srgb):
    T = templates.load("hand")
    V0 = T["V"].astype(float); F0 = T["F"].astype(int); W = T["W"].astype(float); UV = T["UV"]
    JP = T["JP"].astype(float); JE = T["JE"].astype(float)
    right = name == "hand_R"
    if right:                                             # the template is a left hand
        mir = np.array([-1.0, 1, 1]); V0 = V0 * mir; JP = JP * mir; JE = JE * mir; F0 = F0[:, ::-1]
    # template frame: fingers ex, back of the hand ey, ez = ex x ey
    ex = JP[7] - JP[0]; ex /= np.linalg.norm(ex)
    ey = np.array([0, 1.0, 0]); ey -= ex * (ey @ ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    K = None
    if mode == "drawing":
        K = _drawing_points(X2, own, wc, hl)
        tx = K[9] - K[0]; tx /= np.linalg.norm(tx) + 1e-12
        thumb = K[5] - K[17]
    else:
        tx = adir.copy()
        if mode == "hold":
            v = orb[0] - wc; back = -(v - tx * (v @ tx))
        else:
            # hanging or held out relaxed: the palm turns toward the body, the back of the hand outward
            back = np.array([1.0 if not right else -1.0, 0, 0])
        back -= tx * (back @ tx)
        if np.linalg.norm(back) < 1e-6:
            back = np.cross(tx, [0, 0, 1.0])
        back /= np.linalg.norm(back)
        # thumb side follows from left/right: for the left hand  thumb = ex x ey  (template), mirrored for right
        thumb = np.cross(tx, back) * (-1.0 if right else 1.0)
    thumb = thumb - tx * (thumb @ tx); thumb /= np.linalg.norm(thumb) + 1e-12
    tz = -thumb if right else thumb
    ty = np.cross(tz, tx)
    tl = np.linalg.norm(JE[2] - JP[0])
    s = hl / tl
    org = JP[0]

    def frame_R(tx_, ty_, tz_):
        return np.stack([tx_, ty_, tz_], 1) @ np.stack([ex, ey, ez], 1).T

    Rg = frame_R(tx, ty, tz)
    if mode == "hold":
        # tilt the hand about its side axis so the palm rests on the ball
        c, rad = orb
        best = None
        for phi in np.radians(np.arange(-45, 46, 5)):
            Rt = _rot_axis(tz, phi)
            tx2, ty2 = Rt @ tx, Rt @ ty
            Rg2 = frame_R(tx2, ty2, tz)
            palm_c = ((JP[7] + JP[0]) * 0.5 - org) @ Rg2.T * s + wc - adir * 0.06 * hl - ty2 * 0.03 * hl
            err = abs(np.linalg.norm(palm_c - c) - (rad + 0.06 * hl))
            if best is None or err < best[0]:
                best = (err, Rg2, tx2, ty2)
        _, Rg, tx, ty = best

    def place(X):
        return (X - org) @ Rg.T * s + wc - adir * 0.06 * hl            # (the wrist reaches into the arm)

    heads = place(JP); tails = np.zeros_like(heads)
    for f, ch in enumerate(CHAINS):
        tails[ch[0]] = heads[ch[1]]; tails[ch[1]] = heads[ch[2]]; tails[ch[2]] = place(JE[f:f + 1])[0]
    back_w = ty                                           # back of the hand, world

    def pose_fingers(target_dirs=None, curls=None):
        Rb = [np.eye(3) for _ in range(16)]; newhead = heads.copy(); tips = []
        for f, ch in enumerate(CHAINS):
            Racc = np.eye(3); prev_tail = None
            for i, b in enumerate(ch):
                h0, t0 = heads[b], tails[b]
                hd = h0 if i == 0 else prev_tail
                rest = Racc @ (t0 - h0)
                if target_dirs is not None:
                    want = target_dirs[f][i]
                    rn = rest / np.linalg.norm(rest); wn = want / (np.linalg.norm(want) + 1e-12)
                    ang = np.arccos(np.clip(rn @ wn, -1, 1)); lim = np.radians(70)
                    k_ = 0.85 if ang * 0.85 <= lim else lim / max(ang, 1e-9)
                    Rstep = _rot_between(rest, rn * (1 - k_) + wn * k_)
                else:
                    th = curls[f] * (1.0 if i == 0 else 1.1)
                    axis = np.cross(rest, -back_w) if f > 0 else np.cross(rest, -back_w + tz * 0.0)
                    Rstep = _rot_axis(axis, th) if np.linalg.norm(axis) > 1e-9 else np.eye(3)
                Racc = Rstep @ Racc
                Rb[b] = Racc; newhead[b] = hd
                prev_tail = hd + Racc @ (t0 - h0)
            tips.append(prev_tail)
        return Rb, newhead, tips

    if mode == "drawing":
        dirs = [[K[FINGERS[f][i + 1]] - K[FINGERS[f][i]] for i in range(3)] for f in range(5)]
        Rb, newhead, _ = pose_fingers(target_dirs=dirs)
    elif mode == "hold":
        c, rad = orb
        curls = []
        for f in range(5):
            pick = 1.1 if f > 0 else 0.6
            for th in np.arange(0.0, 1.15, 0.05):
                cc = [0.0] * 5; cc[f] = th * (1.0 if f > 0 else 0.6)
                _, nh, tips = pose_fingers(curls=cc)
                ch = CHAINS[f]
                pts = np.array([nh[ch[1]], nh[ch[2]], tips[f]])
                if (np.linalg.norm(pts - c, axis=1) < rad + 0.05 * hl).any():
                    pick = cc[f]; break
            curls.append(pick)
        Rb, newhead, _ = pose_fingers(curls=curls)
    else:
        Rb, newhead, _ = pose_fingers(curls=[0.15, 0.2, 0.25, 0.3, 0.35])     # relaxed, a little curled
    Vn = templates.skin_pose(place(V0), W, heads, newhead, Rb)
    fn = np.cross(Vn[F0[:, 1]] - Vn[F0[:, 0]], Vn[F0[:, 2]] - Vn[F0[:, 0]])
    if (np.einsum("ij,ij->i", fn, Vn[F0].mean(1) - Vn.mean(0)) > 0).mean() < 0.5:
        F0 = F0[:, ::-1]
    mi = templates.material(model, "tmpl_hand", T, skin_srgb)
    templates.add_prim(model, Vn, F0, UV, mi)
    return True

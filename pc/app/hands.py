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
    # the sleeve's colour, read on the forearm
    fa = em + (wm - em) * 0.55
    dfa, nfa = ctree.query(fa, k=200)
    sleeve_lab = np.median(Ls_[nfa], axis=0) if np.median(dfa) < 0.1 * hl0 * 3 else None
    if sleeve_lab is not None and np.linalg.norm(sleeve_lab - sk) < 7:
        sleeve_lab = None                                 # a bare arm: skin is skin
    sleeve_end = None
    if sleeve_lab is not None:
        # where the sleeve (or glove) really ends along the arm: the generated hand starts there, whatever
        # the joint guess says
        ax0 = em; axd = hm - em; axl = np.linalg.norm(axd); axd = axd / (axl + 1e-12)
        rel_ = Ps_ - ax0; t_ = rel_ @ axd
        dax = np.linalg.norm(rel_ - np.outer(t_, axd), axis=1)
        tube = (t_ > 0.3 * axl) & (t_ < 1.3 * axl) & (dax < 0.45 * hl0)
        if orb is not None:
            tube &= np.linalg.norm(Ps_ - orb[0], axis=1) > 1.05 * orb[1]
        slv = tube & (np.linalg.norm(Ls_ - sleeve_lab, axis=1) < 16)
        if slv.sum() > 30:
            # walk along the arm in thin slices: the sleeve ends at the first slice where it is no longer
            # mostly sleeve (pale highlights on the hand further on don't count)
            step = 0.04 * hl0; t_end = None
            for t0 in np.arange(0.3 * axl, 1.3 * axl, step):
                sl = tube & (t_ >= t0) & (t_ < t0 + step)
                if sl.sum() < 15:
                    continue
                frac = slv[sl].mean()
                if frac >= 0.5:
                    t_end = t0 + step
                elif t_end is not None:
                    break
            if t_end is not None:
                endpts = Ps_[slv & (t_ > t_end - 0.06 * hl0) & (t_ <= t_end)]
                sleeve_end = (t_end, endpts.mean(0) if len(endpts) > 5 else ax0 + axd * t_end, axd)
    for p in model.prims:
        if p.pos is None or len(p.pos) == 0:
            continue
        if (model.materials[p.material].get("name") if p.material is not None else None) in ("orb", "tmpl_hand", "tmpl_lower", "tmpl_head", "tmpl_face", "tmpl_eye", "tmpl_hair", "tmpl_acc"):
            continue                    # the clean ball and the new parts are never cut
        Fp = p.idx.reshape(-1, 3)
        c = p.pos[Fp].mean(1)
        along = (c - cut) @ adir
        # (skin of the old hand a little before the cut, around the hand's own axis, goes too: the generated
        #  hand does not always end where the wrist joint was put)
        rel = c - wc_guess; dist_ax = np.linalg.norm(rel - np.outer(rel @ hax, hax), axis=1)
        # (inside a sleeve the old hand may start well before the joint: anything not sleeve there goes)
        if sleeve_end is not None:
            # everything past the sleeve's end (minus a little overlap) near the arm's line
            ta = (c - em) @ sleeve_end[2]
            along = ta - (sleeve_end[0] - 0.02 * hl)
            zone = (np.linalg.norm(c - hm, axis=1) < 1.5 * hl) & (along > -0.15 * hl) & (dist_ax < 0.65 * hl)
        else:
            zone = (np.linalg.norm(c - hm, axis=1) < 1.5 * hl) & (along > -0.12 * hl) & (dist_ax < 0.65 * hl)
        cand = zone & ((along > 0) | True)
        past = np.zeros(len(c), bool)
        if cand.any():
            ip = np.where(cand)[0]
            _, nn = ctree.query(c[ip])
            skin_like = (np.linalg.norm(Ls_[nn] - sk, axis=1) < 28) & (np.hypot(Ls_[nn, 1], Ls_[nn, 2]) > 0.55 * np.hypot(sk[1], sk[2]))
            # (anything there that is not the sleeve's own cloth belongs to the old hand, pale or not)
            if sleeve_lab is not None:
                skin_like |= np.linalg.norm(Ls_[nn] - sleeve_lab, axis=1) > 18
            ball = keep_ball(c[ip])
            # past the wrist: everything but a cuff and the ball's own surface; before it: only skin
            cuff = ~skin_like & (along[ip] < 0.15 * hl) & (dist_ax[ip] < 0.5 * hl)
            debris = np.zeros(len(ip), bool)
            if orb is not None:     # bits of the old fingers left floating just outside the ball
                dd = np.linalg.norm(c[ip] - orb[0], axis=1)
                debris = (dd >= 1.03 * orb[1]) & (dd < 1.25 * orb[1])
            orb_made = any((mt.get("name") == "orb") for mt in model.materials)
            if orb_made:
                ball = np.zeros_like(ball)          # (the generated ball is gone already: what is left there is the old hand)
            take = np.where(along[ip] > 0, ~cuff & ~ball, (skin_like & ~ball) | debris)
            past[ip[take]] = True
        if past.any():
            vin = np.zeros(len(p.pos), bool); vin[Fp[past].ravel()] = True
            vout = np.zeros(len(p.pos), bool); vout[Fp[~past].ravel()] = True
            rv = vin & vout & ((p.pos - cut) @ adir > -0.4 * hl)
            if orb is not None:      # (the edge left round the ball is not the wrist)
                rv &= np.linalg.norm(p.pos - orb[0], axis=1) > 1.15 * orb[1]
            ring.append(p.pos[rv])
            backup.append((p, p.idx.copy()))
            p.idx = Fp[~past].reshape(-1).astype(np.uint32); removed += int(past.sum())
    # small loose pieces of the old hand left floating near it (cut off from everything else) go too
    try:
        removed += _drop_loose_bits(model, hm, 1.6 * hl)
    except Exception:
        pass
    ring = np.concatenate(ring) if ring else np.zeros((0, 3))
    if sleeve_end is not None:
        wc = sleeve_end[1]
        adir = sleeve_end[2] * 0.5 + adir * 0.5; adir /= np.linalg.norm(adir)
    elif len(ring) >= 6:
        # the open end of the sleeve/arm: the ring furthest along the arm (bits cut deeper inside don't count)
        al = (ring - cut) @ adir
        wc = ring[al >= np.percentile(al, 60)].mean(0)
    else:
        wc = cut
    try:
        ok = _place_template(model, name, mode, X2, orb, wc, adir, hl, own, skin_srgb)
    except Exception:
        ok = False
    if not ok:                                            # put the generated hand back
        for p, idx in backup:
            p.idx = idx
        return False
    import os as _os
    if _os.environ.get("MF_DEBUG"):
        log(f"DBG {name} sleeve_end={None if sleeve_end is None else np.round(sleeve_end[1],3)} wc={np.round(wc,3)} cut={np.round(cut,3)} hm={np.round(hm,3)} removed={removed}")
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
        # the wrist stays where the sleeve ends; the hand turns there until its palm rests on the ball (its
        # knuckles just outside it), bending as little as it can
        best = None
        for phi in np.radians(np.arange(-70, 71, 5)):
            for psi in np.radians(np.arange(-40, 41, 10)):
                Rt = _rot_axis(ty, psi) @ _rot_axis(tz, phi)
                tx2, ty2, tz2 = Rt @ tx, Rt @ ty, Rt @ tz
                Rg2 = frame_R(tx2, ty2, tz2)
                pl_ = lambda X: (X - org) @ Rg2.T * s + wc - adir * 0.12 * hl
                palm_c = pl_((JP[7] + JP[0]) * 0.5) - ty2 * 0.03 * hl
                knuck = pl_(JP[[4, 7, 10, 13]])
                err = abs(np.linalg.norm(palm_c - c) - (rad + 0.05 * hl))
                inside = np.clip(rad + 0.03 * hl - np.linalg.norm(knuck - c, axis=1), 0, None).sum()
                face = (c - palm_c) @ (-ty2) / (np.linalg.norm(c - palm_c) + 1e-9)    # palm toward the ball
                # (a ball is held from below: a palm over its front would hide it)
                below = np.clip((palm_c[1] - (c[1] - 0.3 * rad)) / rad, 0, None)
                cost = err + 3 * inside + 0.02 * hl * (abs(phi) + abs(psi)) + 0.05 * hl * (1 - face) + 0.08 * hl * below
                if best is None or cost < best[0]:
                    best = (cost, Rg2, tx2, ty2, tz2)
        _, Rg, tx, ty, tz = best

    deep = 0.12 if mode == "hold" else 0.06

    def place(X):
        return (X - org) @ Rg.T * s + wc - adir * deep * hl            # (the wrist reaches into the arm)

    heads = place(JP); tails = np.zeros_like(heads)
    for f, ch in enumerate(CHAINS):
        tails[ch[0]] = heads[ch[1]]; tails[ch[1]] = heads[ch[2]]; tails[ch[2]] = place(JE[f:f + 1])[0]
    back_w = ty                                           # back of the hand, world

    # a game hand's thumb rests close along the index finger, not splayed out sideways
    thumb_in = _rot_axis(ty, np.radians(28 if not right else -28))

    def pose_fingers(target_dirs=None, curls=None):
        Rb = [np.eye(3) for _ in range(16)]; newhead = heads.copy(); tips = []
        for f, ch in enumerate(CHAINS):
            Racc = thumb_in.copy() if f == 0 else np.eye(3); prev_tail = None
            for i, b in enumerate(ch):
                h0, t0 = heads[b], tails[b]
                hd = h0 if i == 0 else prev_tail
                rest = Racc @ (t0 - h0)
                if target_dirs is not None:
                    want = target_dirs[f][i]
                    rn = rest / np.linalg.norm(rest); wn = want / (np.linalg.norm(want) + 1e-12)
                    ang = np.arccos(np.clip(rn @ wn, -1, 1))
                    # (the thumb's reading is the least sure: it only leans a little toward the drawing)
                    lim = np.radians(30 if f == 0 else 70); fol = 0.5 if f == 0 else 0.85
                    k_ = fol if ang * fol <= lim else lim / max(ang, 1e-9)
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
        # each finger curls round the ball as far as it can without any of its skin going into the ball
        # (checked on the finger's own surface, not its bone line)
        Vp0 = place(V0)
        # first the palm clear of the ball (moved out along the ball's radius), then the fingers curl to it
        Rb0, nh0, _ = pose_fingers(curls=[0.0] * 5)
        pv = np.ones(len(W), bool)            # (the open hand, fingers included, starts clear of the ball)
        Vt0 = templates.skin_pose(Vp0[pv], W[pv], heads, nh0, Rb0)
        dd0 = np.linalg.norm(Vt0 - c, axis=1)
        pre = np.zeros(3)
        if (dd0 < rad * 1.01).any():
            out = Vt0.mean(0) - c; out /= np.linalg.norm(out) + 1e-12
            pre = out * float((rad * 1.01 - dd0).max())
        Vp0 = Vp0 + pre
        heads = heads + pre; tails = tails + pre
        curls = []
        for f in range(5):
            fv = W[:, list(CHAINS[f])].sum(1) > 0.5
            # (try curling both ways: whichever brings the fingertip toward the ball is the palm side)
            pick = 0.0; best_d = None
            for sgn_ in (1.0,):                 # (fingers only ever bend toward the palm)
                last = 0.0; dmin = None
                for th in np.arange(0.0, 1.21, 0.04):
                    cc = [0.0] * 5; cc[f] = sgn_ * th * (1.0 if f > 0 else 0.6)
                    Rb_, nh_, _ = pose_fingers(curls=cc)
                    Vt = templates.skin_pose(Vp0[fv], W[fv], heads, nh_, Rb_)
                    dv = np.linalg.norm(Vt - c, axis=1)
                    if (dv < rad * 0.985).any():
                        break
                    last = cc[f]; dmin = dv.min()
                if dmin is not None and (best_d is None or dmin < best_d) and abs(last) > 0:
                    best_d = dmin; pick = last
                if abs(pick) > 0.05 and sgn_ > 0 and best_d is not None and best_d < rad * 1.03:
                    break
            curls.append(pick)
        Rb, newhead, _ = pose_fingers(curls=curls)
        # the whole hand clear of the ball: if the palm still dips in, it moves out along the ball's radius
        Vt = templates.skin_pose(Vp0, W, heads, newhead, Rb)
        dd = np.linalg.norm(Vt - c, axis=1)
        if (dd < rad * 1.01).any():
            push = float((rad * 1.01 - dd).max())
            out = (Vt.mean(0) - c); out /= np.linalg.norm(out) + 1e-12
            hold_shift = out * push
        else:
            hold_shift = np.zeros(3)
    else:
        Rb, newhead, _ = pose_fingers(curls=[0.15, 0.2, 0.25, 0.3, 0.35])     # relaxed, a little curled
    if mode == "hold":
        Vn = templates.skin_pose(Vp0, W, heads, newhead, Rb) + hold_shift
    else:
        Vn = templates.skin_pose(place(V0), W, heads, newhead, Rb)
    fn = np.cross(Vn[F0[:, 1]] - Vn[F0[:, 0]], Vn[F0[:, 2]] - Vn[F0[:, 0]])
    if (np.einsum("ij,ij->i", fn, Vn[F0].mean(1) - Vn.mean(0)) > 0).mean() < 0.5:
        F0 = F0[:, ::-1]
    mi = templates.material(model, "tmpl_hand", T, skin_srgb)
    templates.add_prim(model, Vn, F0, UV, mi)
    return True


def _drop_loose_bits(model, centre, radius, max_faces=400):
    """faces near the hand that form small islands of their own (not joined to the body) are removed"""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    n_rm = 0
    for p in model.prims:
        if p.material is not None and (model.materials[p.material].get("name") or "") in ("orb", "tmpl_hand", "tmpl_lower", "mf_face", "tmpl_head", "tmpl_face", "tmpl_eye", "tmpl_hair", "tmpl_acc"):
            continue
        F = p.idx.reshape(-1, 3)
        if len(F) == 0:
            continue
        ext = (p.pos.max(0) - p.pos.min(0)).max()
        _, wid = np.unique(np.round(p.pos / (ext * 1e-5)).astype(np.int64), axis=0, return_inverse=True)
        Fw = wid.reshape(-1)[F]
        nv = Fw.max() + 1
        e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
        A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
        ncomp, lab = connected_components(A, directed=False)
        fl = lab[Fw[:, 0]]
        size = np.bincount(fl, minlength=ncomp)
        c = p.pos[F].mean(1)
        near = np.linalg.norm(c - centre, axis=1) < radius
        # an island counts only if it lies entirely near the hand
        far_cnt = np.bincount(fl[~near], minlength=ncomp)
        small = (size <= max_faces) & (far_cnt == 0)
        kill = small[fl] & near
        if kill.any():
            p.idx = F[~kill].reshape(-1).astype(np.uint32); n_rm += int(kill.sum())
    return n_rm

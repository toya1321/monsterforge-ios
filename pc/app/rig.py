"""Skeleton templates, automatic joint placement and skin weights.

Coordinates: Y up, the creature faces +Z, its left side is +X (glTF convention).
All heavy lifting is numpy / scipy (both ship with ComfyUI's embedded Python).
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

# ---------------------------------------------------------------- templates
# bones: (name, parent, head marker, tail marker). Markers ending in _L are mirrored to _R.
HUMANOID = {
    "label": "人型(二足)",
    "markers": ["hips", "spine", "chest", "neck", "head", "head_top",
                "shoulder_L", "elbow_L", "wrist_L", "hand_L", "upleg_L", "knee_L", "ankle_L", "toe_L"],
    "bones": [("Hips", None, "hips", "spine"), ("Spine", "Hips", "spine", "chest"), ("Chest", "Spine", "chest", "neck"),
              ("Neck", "Chest", "neck", "head"), ("Head", "Neck", "head", "head_top"),
              ("LeftShoulder", "Chest", "clav_L", "shoulder_L"), ("LeftUpperArm", "LeftShoulder", "shoulder_L", "elbow_L"),
              ("LeftLowerArm", "LeftUpperArm", "elbow_L", "wrist_L"), ("LeftHand", "LeftLowerArm", "wrist_L", "hand_L"),
              ("LeftUpperLeg", "Hips", "upleg_L", "knee_L"), ("LeftLowerLeg", "LeftUpperLeg", "knee_L", "ankle_L"),
              ("LeftFoot", "LeftLowerLeg", "ankle_L", "toe_L")],
    "wing_parent": "Chest", "tail_parent": "Hips",
}
QUADRUPED = {
    "label": "四足",
    "markers": ["pelvis", "spine", "chest", "neck", "head", "snout",
                "fshoulder_L", "felbow_L", "fwrist_L", "fpaw_L", "bhip_L", "bknee_L", "bhock_L", "bpaw_L"],
    "bones": [("Hips", None, "pelvis", "spine"), ("Spine", "Hips", "spine", "chest"), ("Chest", "Spine", "chest", "neck"),
              ("Neck", "Chest", "neck", "head"), ("Head", "Neck", "head", "snout"),
              ("LeftFrontUpper", "Chest", "fshoulder_L", "felbow_L"), ("LeftFrontLower", "LeftFrontUpper", "felbow_L", "fwrist_L"),
              ("LeftFrontFoot", "LeftFrontLower", "fwrist_L", "fpaw_L"),
              ("LeftBackUpper", "Hips", "bhip_L", "bknee_L"), ("LeftBackLower", "LeftBackUpper", "bknee_L", "bhock_L"),
              ("LeftBackFoot", "LeftBackLower", "bhock_L", "bpaw_L")],
    "wing_parent": "Chest", "tail_parent": "Hips",
}
BLOB = {
    "label": "スライム・不定形",
    "markers": ["base", "center", "top"],
    "bones": [("Body", None, "base", "center"), ("Top", "Body", "center", "top")],
    "wing_parent": "Top", "tail_parent": "Body",
}
TEMPLATES = {"humanoid": HUMANOID, "quadruped": QUADRUPED, "blob": BLOB}
WING_MARKERS = ["wingroot_L", "wingmid_L", "wingtip_L"]
TAIL_MARKERS = ["tail1", "tail2", "tail3"]

LABELS = {"hips": "腰", "spine": "背骨", "chest": "胸", "neck": "首", "head": "頭", "head_top": "頭頂",
          "shoulder": "肩", "elbow": "ひじ", "wrist": "手首", "hand": "指先", "upleg": "股関節", "knee": "ひざ",
          "ankle": "足首", "toe": "つま先", "pelvis": "腰", "snout": "鼻先", "fshoulder": "前脚の付け根",
          "felbow": "前脚ひじ", "fwrist": "前脚手首", "fpaw": "前足先", "bhip": "後脚の付け根", "bknee": "後脚ひざ",
          "bhock": "かかと", "bpaw": "後足先", "base": "底", "center": "中心", "top": "てっぺん",
          "wingroot": "翼の付け根", "wingmid": "翼の関節", "wingtip": "翼の先", "tail1": "尻尾の付け根",
          "tail2": "尻尾の中間", "tail3": "尻尾の先"}


def mirror_name(n):
    return n[:-2] + "_R" if n.endswith("_L") else n


def all_markers(kind, wings, tail):
    ms = list(TEMPLATES[kind]["markers"])
    if wings:
        ms += WING_MARKERS
    if tail:
        ms += TAIL_MARKERS
    out = []
    for m in ms:
        out.append(m)
        if m.endswith("_L"):
            out.append(mirror_name(m))
    return out


def bone_defs(kind, wings, tail):
    T = TEMPLATES[kind]; bones = []
    for b in T["bones"]:
        bones.append(b)
    if wings:
        bones += [("LeftWing1", T["wing_parent"], "wingroot_L", "wingmid_L"), ("LeftWing2", "LeftWing1", "wingmid_L", "wingtip_L")]
    if tail:
        bones += [("Tail1", T["tail_parent"], "tail1", "tail2"), ("Tail2", "Tail1", "tail2", "tail3")]
    out = []
    for n, p, h, t in bones:
        out.append((n, p, h, t))
        if "Left" in n:
            r = lambda s: s.replace("Left", "Right") if s else s
            out.append((r(n), r(p) if p and "Left" in p else p, mirror_name(h), mirror_name(t)))
    return out


# ---------------------------------------------------------------- mesh helpers
def sample_surface(P, F, n=300000, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    if area.sum() <= 0:
        return P.copy()
    t = rng.choice(len(F), size=n, p=area / area.sum())
    u = rng.random(n); v = rng.random(n); f = u + v > 1; u[f] = 1 - u[f]; v[f] = 1 - v[f]
    pts = a[t] + (b[t] - a[t]) * u[:, None] + (c[t] - a[t]) * v[:, None]
    return np.concatenate([pts, P])


class Views:
    """front (x,y) and side (z,y) silhouettes with depth, used by the joint guesser"""

    def __init__(self, pts, res=200):
        self.lo = pts.min(0); self.hi = pts.max(0); self.H = self.hi[1] - self.lo[1]
        self.cs = (self.hi - self.lo).max() / res
        self.n = np.ceil((self.hi - self.lo) / self.cs).astype(int) + 1
        ij = ((pts - self.lo) / self.cs).astype(int)
        nx, ny, nz = self.n
        self.front = np.zeros((ny, nx), bool); self.front[ij[:, 1], ij[:, 0]] = True
        self.side = np.zeros((ny, nz), bool); self.side[ij[:, 1], ij[:, 2]] = True
        self.zmax = np.full((ny, nx), -np.inf); np.maximum.at(self.zmax, (ij[:, 1], ij[:, 0]), pts[:, 2])
        self.zmin = np.full((ny, nx), np.inf); np.minimum.at(self.zmin, (ij[:, 1], ij[:, 0]), pts[:, 2])
        self.xmax = np.full((ny, nz), -np.inf); np.maximum.at(self.xmax, (ij[:, 1], ij[:, 2]), pts[:, 0])
        self.front = ndimage.binary_closing(self.front, iterations=1)
        self.side = ndimage.binary_closing(self.side, iterations=1)
        self.pts = pts

    def gx(self, x): return int(np.clip((x - self.lo[0]) / self.cs, 0, self.n[0] - 1))
    def gy(self, y): return int(np.clip((y - self.lo[1]) / self.cs, 0, self.n[1] - 1))
    def gz(self, z): return int(np.clip((z - self.lo[2]) / self.cs, 0, self.n[2] - 1))
    def X(self, i): return self.lo[0] + (i + 0.5) * self.cs
    def Y(self, j): return self.lo[1] + (j + 0.5) * self.cs
    def Z(self, k): return self.lo[2] + (k + 0.5) * self.cs

    def runs(self, j, img=None):
        row = (self.front if img is None else img)[j]
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))

    def midz(self, x, y, r=2):
        i, j = self.gx(x), self.gy(y)
        a = self.zmax[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1]; b = self.zmin[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1]
        ok = np.isfinite(a) & np.isfinite(b)
        if not ok.any():
            near = np.argmin(np.linalg.norm(self.pts[:, :2] - [x, y], axis=1))
            return float(self.pts[near, 2])
        return float((a[ok].max() + b[ok].min()) / 2)

    def center_run(self, j, x0=0.0):
        rs = self.runs(j)
        if not rs:
            return None
        i0 = self.gx(x0)
        for a, b in rs:
            if a <= i0 <= b:
                return a, b
        return min(rs, key=lambda r: min(abs(r[0] - i0), abs(r[1] - i0)))


def _P(x, y, z): return np.array([x, y, z], float)


def guess_markers(P, F, kind, wings, tail):
    """first guess of every joint for a normalised mesh (feet at y=0, centred on x/z, facing +Z)"""
    pts = sample_surface(P, F, 200000)
    body = pts
    if wings and kind in ("humanoid", "quadruped"):
        # wings sit behind the body and would be taken for arms / the top of the head: leave them out
        Ht = pts[:, 1].max()
        col = pts[(np.abs(pts[:, 0]) < 0.08 * Ht) & (pts[:, 1] > 0.3 * Ht) & (pts[:, 1] < 0.7 * Ht)]
        if len(col) > 100:
            zc = np.median(col[:, 2])
            # only above the waist: below it the back of a dress belongs to the body
            cand = pts[(pts[:, 2] > zc - 0.03 * Ht) | (pts[:, 1] < 0.45 * Ht)]
            if len(cand) > 0.2 * len(pts):
                body = cand
    V = Views(body); H = V.H; M = {}
    xc = 0.0
    if kind == "humanoid":
        ny = V.n[1]
        # neck: narrowest central run in the top part
        best = None
        # (between 77% and 89% of the height: lower, a slim waist under long hair is narrower than a
        #  hair-covered neck; higher, the rounded crown of the head is)
        top_j = max(np.where(V.front.any(1))[0]) if V.front.any() else ny - 1
        for j in range(int(top_j * 0.77), int(top_j * 0.89)):
            r = V.center_run(j)
            if r is None:
                continue
            w = r[1] - r[0]
            if best is None or w < best[0]:
                best = (w, j)
        neck_y = V.Y(best[1]) if best else 0.82 * H
        top = V.Y(max(np.where(V.front.any(1))[0]))
        # crotch: lowest row (going up) where the middle is filled after two leg runs
        crotch = None; seen_two = False
        for j in range(int(ny * 0.03), int(ny * 0.65)):
            rs = V.runs(j); i0 = V.gx(xc)
            filled = any(a <= i0 <= b for a, b in rs)
            if not filled and len(rs) >= 2:
                seen_two = True
            if filled and seen_two:
                crotch = V.Y(j); break
        dress = crotch is None
        # waist: the narrowest part of the trunk between the hips and the chest
        wbest = None
        for j in range(V.gy(0.4 * neck_y), V.gy(0.88 * neck_y)):
            r = V.center_run(j)
            if r is not None and (wbest is None or r[1] - r[0] < wbest[0]):
                wbest = (r[1] - r[0], V.Y(j))
        waist_y = wbest[1] if wbest else 0.6 * neck_y
        if dress:
            # legs hidden under a long skirt: placed by the proportions of an anime game body (VRoid sample:
            # crotch at 0.58, hip joints at 0.63, hips at 0.66 of the neck's height), below the dress's waist
            crotch = 0.58 * neck_y
            if waist_y > 0.5 * neck_y:
                crotch = min(crotch, waist_y - 0.1 * neck_y)
        hips_y = crotch + 0.06 * H if not dress else crotch + 0.08 * neck_y
        waist = V.center_run(V.gy((hips_y + neck_y) / 2))
        half = (waist[1] - waist[0]) * V.cs / 2 if waist else 0.12 * H
        sh_y = neck_y - 0.045 * H
        sh_x = min(max(half * 1.25, 0.07 * H), 0.2 * H)
        # arm tips: lateral extremes between the hips and the neck
        bz = V.midz(0.0, (crotch + neck_y) / 2)
        arm_lo = (waist_y - 0.12 * H) if dress else (crotch - 0.15 * H)
        arm_pts = body[(body[:, 1] > arm_lo) & (body[:, 1] < neck_y) & (body[:, 2] > bz - 0.06 * H)]
        if len(arm_pts) < 20:
            arm_pts = pts
        for side, sgn in (("L", 1), ("R", -1)):
            k = np.argmax(arm_pts[:, 0] * sgn)
            hx, hy = arm_pts[k, 0], arm_pts[k, 1]
            if abs(hx) < sh_x * 1.25:            # arms hang beside the body
                hx, hy = sgn * sh_x * 1.05, crotch - 0.02 * H
            shoulder = _P(sgn * sh_x, sh_y, 0)
            hand = _P(hx, hy, 0)
            wrist = shoulder + (hand - shoulder) * 0.86
            elbow = shoulder + (wrist - shoulder) * 0.5
            M["shoulder_" + side], M["elbow_" + side], M["wrist_" + side], M["hand_" + side] = shoulder, elbow, wrist, hand
            # legs
            if dress:
                lx = sgn * min(half * 0.45, 0.06 * H)
            else:
                r = [rr for rr in V.runs(V.gy(crotch * 0.5)) if (V.X((rr[0] + rr[1]) / 2) * sgn) > 0]
                lx = V.X((r[0][0] + r[0][1]) / 2) if r else sgn * half * 0.45
            if dress:
                lx = sgn * 0.056 * neck_y
                M["upleg_" + side] = _P(lx, crotch + 0.05 * neck_y, 0)
                M["knee_" + side] = _P(lx, 0.373 * neck_y, 0)
                M["ankle_" + side] = _P(lx, 0.073 * neck_y, 0)
            else:
                M["upleg_" + side] = _P(lx * 1.0, hips_y - 0.04 * H, 0)
                M["knee_" + side] = _P(lx, crotch * 0.5, 0)
                M["ankle_" + side] = _P(lx, 0.06 * H, 0)
            low = pts[(pts[:, 1] < 0.05 * H) & (np.sign(pts[:, 0]) == sgn)]
            if dress:   # feet hidden under the skirt: a natural foot length in front of the ankle
                M["toe_" + side] = _P(lx * 1.05, 0.02 * H, V.midz(lx, 0.06 * H) + 0.08 * neck_y)
            else:
                tz = np.percentile(low[:, 2], 97) if len(low) > 20 else 0.08 * H
                M["toe_" + side] = _P(lx, 0.02 * H, tz)
        M["hips"] = _P(0, hips_y, 0)
        M["neck"] = _P(0, neck_y, 0)
        M["spine"] = M["hips"] + (M["neck"] - M["hips"]) * 0.33
        M["chest"] = M["hips"] + (M["neck"] - M["hips"]) * 0.66
        M["head"] = _P(0, neck_y + 0.25 * (top - neck_y) * 0.5, 0)
        M["head_top"] = _P(0, top, 0)
        for k, p in M.items():
            if not k.startswith("toe"):
                p[2] = V.midz(p[0], p[1])
        if dress:
            for sd in ("L", "R"):
                M["toe_" + sd][2] = M["ankle_" + sd][2] + 0.08 * neck_y
        body = M["chest"]
    elif kind == "quadruped":
        zf, zb = V.lo[2], V.hi[2]; L = zb - zf
        # belly: lowest y of the central column in the middle of the body
        col = V.side[:, V.gz(zf + 0.5 * L)]
        belly = V.Y(np.argmax(col)) if col.any() else 0.4 * H
        legs_top = belly
        body_y = belly + 0.5 * (V.Y(np.where(col)[0].max()) - belly) if col.any() else 0.6 * H
        # head: most forward point above the belly
        up = pts[pts[:, 1] > belly]
        snout = up[np.argmax(up[:, 2])]
        M["snout"] = _P(0, snout[1], snout[2])
        M["head"] = _P(0, snout[1] + 0.02 * H, snout[2] - 0.15 * L)
        M["neck"] = _P(0, body_y + 0.15 * H, zf + 0.72 * L)
        M["chest"] = _P(0, body_y, zf + 0.62 * L)
        M["spine"] = _P(0, body_y, zf + 0.45 * L)
        M["pelvis"] = _P(0, body_y, zf + 0.25 * L)
        low = pts[pts[:, 1] < belly * 0.6]
        if len(low) < 50:
            low = pts[pts[:, 1] < 0.3 * H]
        zmid = np.median(low[:, 2])
        for side, sgn in (("L", 1), ("R", -1)):
            for pre, front in (("f", True), ("b", False)):
                sel = low[(np.sign(low[:, 0]) == sgn) & ((low[:, 2] > zmid) == front)]
                if len(sel) < 10:
                    sel = low[(low[:, 2] > zmid) == front] if len(low) else pts
                cx, cz = np.median(sel[:, 0]), np.median(sel[:, 2])
                cx = sgn * max(abs(cx), 0.05 * H)
                topj = _P(cx * 0.9, body_y, cz)
                paw = _P(cx, 0.03 * H, cz + 0.03 * L)
                if front:
                    M["fshoulder_" + side] = topj; M["felbow_" + side] = _P(cx, legs_top * 0.65, cz - 0.02 * L)
                    M["fwrist_" + side] = _P(cx, 0.12 * H, cz); M["fpaw_" + side] = paw
                else:
                    M["bhip_" + side] = topj; M["bknee_" + side] = _P(cx, legs_top * 0.7, cz + 0.03 * L)
                    M["bhock_" + side] = _P(cx, 0.18 * H, cz - 0.04 * L); M["bpaw_" + side] = paw
        body = M["chest"]
    else:
        c = pts.mean(0)
        M["base"] = _P(0, 0.0, c[2]); M["center"] = _P(0, 0.45 * H, c[2]); M["top"] = _P(0, H, c[2])
        body = M["center"]
    if wings:
        back = pts[(pts[:, 2] < body[2] - 0.02 * H) & (pts[:, 1] > body[1] - 0.25 * H)]
        if len(back) < 30:
            back = pts[pts[:, 1] > body[1] - 0.2 * H]
        for side, sgn in (("L", 1), ("R", -1)):
            s = back[np.sign(back[:, 0]) == sgn]
            if len(s) < 10:
                s = back
            score = s[:, 0] * sgn + 0.6 * (s[:, 1] - body[1])
            tip = s[np.argmax(score)]
            root = _P(sgn * 0.06 * H, body[1] + 0.05 * H, body[2] - 0.06 * H)
            M["wingroot_" + side] = root
            M["wingtip_" + side] = tip.astype(float)
            M["wingmid_" + side] = root + (tip - root) * 0.45 + _P(0, 0.05 * H, 0)
    if tail:
        hip = M.get("hips", M.get("pelvis", M.get("base")))
        cand = pts[pts[:, 2] < (hip[2] - 0.05 * H)]
        if len(cand) < 20:
            cand = pts
        d = (hip[2] - cand[:, 2]) - 0.3 * np.abs(cand[:, 0])
        tip = cand[np.argmax(d)]
        base = _P(0, hip[1], hip[2] - 0.08 * H if kind != "blob" else hip[2] - 0.1 * H)
        M["tail1"] = base; M["tail3"] = tip.astype(float); M["tail2"] = (base + tip) / 2
    if kind == "humanoid":
        try:
            refine_arms(P, F, M, H)
        except Exception:
            pass
    return {k: [float(v) for v in p] for k, p in M.items()}


def voxelize(P, F, res=110):
    lo = P.min(0); hi = P.max(0); cs = (hi - lo).max() / res; lo = lo - 2 * cs
    n = np.ceil((hi - lo) / cs).astype(int) + 3
    pts = sample_surface(P, F, int(min(2_000_000, 40 * res * res)))
    ij = np.clip(((pts - lo) / cs).astype(int), 0, n - 1)
    shell = np.zeros(n, bool); shell[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    return ndimage.binary_fill_holes(shell), lo, cs


def refine_arms(P, F, M, H):
    """Follow each arm through the body volume from the shoulder to the hand, preferring thin parts
    (a limb) over thick ones (the torso), and put the elbow where that path bends the most.
    A bent arm (holding something at the chest) otherwise gets a straight shoulder-hand guess, and the
    real upper arm ends up skinned to the forearm - it then splits in two when it moves."""
    solid, lo, cs = voxelize(P, F)
    dt = ndimage.distance_transform_edt(solid)
    idx = -np.ones(solid.shape, np.int64); cells = np.argwhere(solid); idx[solid] = np.arange(len(cells))
    n = np.array(solid.shape); rows = []; cols = []; ws = []
    arm_r = max(2.0, 0.03 * H / cs)
    # local thickness: the deepest point nearby (near the surface of the torso is still torso)
    k = max(3, int(round(0.045 * H / cs)) * 2 + 1)
    thick = ndimage.maximum_filter(dt, size=k) * solid
    cost_c = 1 + (thick / arm_r) ** 2                    # thick parts = expensive
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                sa = tuple(slice(max(0, -d), n[i] - max(0, d)) for i, d in enumerate((dx, dy, dz)))
                sb = tuple(slice(max(0, d), n[i] - max(0, -d) or None) for i, d in enumerate((dx, dy, dz)))
                both = solid[sa] & solid[sb]
                ln = np.sqrt(dx * dx + dy * dy + dz * dz)
                rows.append(idx[sa][both]); cols.append(idx[sb][both])
                ws.append(ln * 0.5 * (cost_c[sa][both] + cost_c[sb][both]))
    G = sparse.coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cells),) * 2).tocsr()
    _, nearest = ndimage.distance_transform_edt(~solid, return_indices=True)

    def cell(x):
        c = np.clip(((np.asarray(x) - lo) / cs).astype(int), 0, n - 1)
        c = nearest[:, c[0], c[1], c[2]]
        return idx[c[0], c[1], c[2]]
    for side in ("L", "R"):
        sh, hd = M["shoulder_" + side], M["hand_" + side]
        a, b = cell(sh), cell(hd)
        dist, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
        if not np.isfinite(dist[b]):
            continue
        path = [b]
        while path[-1] != a and pred[path[-1]] >= 0 and len(path) < 5000:
            path.append(pred[path[-1]])
        path = (cells[np.array(path[::-1])] + 0.5) * cs + lo
        if len(path) < 6:
            continue
        seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1)]); L = seg[-1]
        ab = hd - sh; t = np.clip(((path - sh) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        off = np.linalg.norm(path - (sh + t[:, None] * ab), axis=1)
        k = int(np.argmax(off))
        if off[k] > max(0.18 * np.linalg.norm(ab), 0.04 * H) and 0.2 * L < seg[k] < 0.85 * L:
            M["elbow_" + side] = path[k]
            j = int(np.searchsorted(seg, seg[k] + 0.85 * (L - seg[k])))
            M["wrist_" + side] = path[min(j, len(path) - 1)]
            continue
        # straight path but the hand is up near the chest/shoulder: the arm is folded and its elbow hangs
        # below the shoulder - take the lowest thin (limb-like) part beside the body within an upper arm's reach
        if hd[1] > sh[1] - 0.12 * H:
            sgn = 1 if side == "L" else -1
            ce = cells * cs + lo + 0.5 * cs
            thin = thick[solid] <= 1.8 * arm_r
            sel = thin & (ce[:, 0] * sgn > abs(sh[0]) * 0.75) & (ce[:, 1] < sh[1] - 0.05 * H) & (ce[:, 1] > sh[1] - 0.3 * H) \
                & (np.abs(ce[:, 2] - sh[2]) < 0.14 * H)
            o = "R" if side == "L" else "L"
            ref = np.linalg.norm(np.asarray(M["elbow_" + o]) - M["shoulder_" + o])
            ref = ref if 0.07 * H < ref < 0.16 * H else 0.115 * H
            dd = np.linalg.norm(ce - sh, axis=1)
            sel &= (dd > 0.7 * ref) & (dd < 1.15 * ref) & (np.abs(ce[:, 0] - sh[0]) < 0.07 * H)
            if sel.sum() > 5:
                c = ce[sel]; low = c[c[:, 1] <= np.percentile(c[:, 1], 5)]
                el = low.mean(0)
                if sh[1] - el[1] > 0.07 * H:
                    M["elbow_" + side] = el
                    M["wrist_" + side] = el + (hd - el) * 0.8
    # the forearm is rarely straight from the elbow to the marked hand (that may sit on the thumb or on a held
    # object): put the wrist on the forearm itself, following it through the body from the elbow
    for side in ("L", "R"):
        el, hd = np.asarray(M["elbow_" + side], float), np.asarray(M["hand_" + side], float)
        a, b = cell(el), cell(hd)
        dist, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
        if not np.isfinite(dist[b]):
            continue
        path = [b]
        while path[-1] != a and pred[path[-1]] >= 0 and len(path) < 5000:
            path.append(pred[path[-1]])
        path = (cells[np.array(path[::-1])] + 0.5) * cs + lo
        seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1)])
        if len(path) < 4 or seg[-1] > 2.2 * np.linalg.norm(hd - el):
            continue
        w = path[int(np.searchsorted(seg, 0.78 * seg[-1]))]
        # the hand: the forearm continued a little past the wrist, not the far edge of the fingers/object
        M["wrist_" + side] = w
        # the hand points from the wrist to the middle of the palm/fingers (the marked hand is often the
        # thumb or the outer edge of the fist)
        fdir = w - path[int(np.searchsorted(seg, 0.45 * seg[-1]))]; fdir /= np.linalg.norm(fdir) + 1e-12
        V = P[np.unique(F)]
        q = V[(np.linalg.norm(V - w, axis=1) < 0.075 * H) & (((V - w) @ fdir) > 0.012 * H)]
        if len(q) > 20:
            g = q.mean(0) - w; L_ = np.linalg.norm(g)
            if L_ > 0.01 * H:
                M["hand_" + side] = w + g / L_ * min(max(L_ * 1.3, 0.035 * H), 0.06 * H)
        elif np.linalg.norm(hd - w) > 0.06 * H:
            M["hand_" + side] = w + (hd - w) / np.linalg.norm(hd - w) * 0.05 * H


def symmetrize(M):
    """fill in a missing right-side joint from the left one (both sides are guessed separately when possible)"""
    out = dict(M)
    for k in list(M):
        if k.endswith("_L") and mirror_name(k) not in M:
            p = np.array(M[k], float); out[mirror_name(k)] = [-p[0], p[1], p[2]]
    return out


# ---------------------------------------------------------------- skeleton
def build_skeleton(markers, kind, wings, tail):
    M = {k: np.array(v, float) for k, v in markers.items()}
    if kind == "humanoid":
        for s in ("L", "R"):
            sh = M["shoulder_" + s]; nk = M["neck"]; ch = M["chest"]
            c = nk + (sh - nk) * 0.25; c[1] = ch[1] + (nk[1] - ch[1]) * 0.8
            M["clav_" + s] = c
    defs = bone_defs(kind, wings, tail)
    names = [d[0] for d in defs]
    skel = []
    for n, p, h, t in defs:
        skel.append({"name": n, "parent": names.index(p) if p else -1, "head": M[h], "tail": M[t]})
    # order parents before children
    order = []; seen = set()

    def add(i):
        if i in seen:
            return
        if skel[i]["parent"] >= 0:
            add(skel[i]["parent"])
        seen.add(i); order.append(i)
    for i in range(len(skel)):
        add(i)
    remap = {o: k for k, o in enumerate(order)}
    out = []
    for o in order:
        b = dict(skel[o]); b["parent"] = remap[b["parent"]] if b["parent"] >= 0 else -1; out.append(b)
    return out


# ---------------------------------------------------------------- skinning
def _weld(P, eps):
    key = np.round(P / eps).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


LIMB_REACH = {"Hand": 0.07, "LowerArm": 0.075, "UpperArm": 0.085, "Shoulder": 0.12, "Foot": 0.075, "LowerLeg": 0.08,
              "UpperLeg": 0.11, "FrontUpper": 0.1, "FrontLower": 0.08, "FrontFoot": 0.07, "BackUpper": 0.11, "BackLower": 0.08,
              "BackFoot": 0.07}


def skin_weights(prims, skel, res=96, log=print, prim_masks=None):
    """geodesic voxel skinning. prims: list of (P (n,3), F (m,3)). returns per prim (J,W)."""
    P = np.concatenate([p for p, _ in prims]); offs = np.cumsum([0] + [len(p) for p, _ in prims])
    F = np.concatenate([f + offs[i] for i, (_, f) in enumerate(prims)])
    lo = P.min(0); hi = P.max(0); ext = (hi - lo).max(); H = hi[1] - lo[1]
    cs = ext / res; lo = lo - 2 * cs
    n = np.ceil((hi - lo) / cs).astype(int) + 3
    pts = sample_surface(P, F, int(min(2_000_000, max(300000, 40 * res * res))))
    ij = np.clip(((pts - lo) / cs).astype(int), 0, n - 1)
    shell = np.zeros(n, bool); shell[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    solid = ndimage.binary_fill_holes(shell)
    log(f"ボクセル {n[0]}x{n[1]}x{n[2]}  内部 {int(solid.sum())}")
    idx = -np.ones(n, np.int64); cells = np.argwhere(solid); idx[solid] = np.arange(len(cells))
    rows = []; cols = []; ws = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                a = solid[max(0, -dx):n[0] - max(0, dx), max(0, -dy):n[1] - max(0, dy), max(0, -dz):n[2] - max(0, dz)]
                b = solid[max(0, dx):n[0] - max(0, -dx) or None, max(0, dy):n[1] - max(0, -dy) or None, max(0, dz):n[2] - max(0, -dz) or None]
                both = a & b
                ia = idx[max(0, -dx):n[0] - max(0, dx), max(0, -dy):n[1] - max(0, dy), max(0, -dz):n[2] - max(0, dz)][both]
                ib = idx[max(0, dx):n[0] - max(0, -dx) or None, max(0, dy):n[1] - max(0, -dy) or None, max(0, dz):n[2] - max(0, -dz) or None][both]
                rows.append(ia); cols.append(ib); ws.append(np.full(len(ia), np.sqrt(dx * dx + dy * dy + dz * dz)))
    G = sparse.coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cells),) * 2).tocsr()
    _, nearest = ndimage.distance_transform_edt(~solid, return_indices=True)

    def cell_of(x):
        c = np.clip(((x - lo) / cs).astype(int), 0, n - 1)
        c = nearest[:, c[:, 0], c[:, 1], c[:, 2]].T
        return idx[c[:, 0], c[:, 1], c[:, 2]]

    vcell = cell_of(P)
    nb = len(skel)
    D = np.zeros((len(P), nb))
    for bi, b in enumerate(skel):
        L = np.linalg.norm(b["tail"] - b["head"])
        k = max(2, int(L / (cs * 0.5)))
        seg = b["head"] + (b["tail"] - b["head"]) * np.linspace(0, 1, k)[:, None]
        if b["parent"] >= 0 or True:
            seg = seg[1:] if len(seg) > 2 else seg   # the joint itself is shared with the parent
        seeds = np.unique(cell_of(seg))
        d = dijkstra(G, directed=False, indices=seeds, min_only=True)
        dv = d[vcell] * cs
        # unreachable pieces (floating parts) fall back to straight-line distance
        bad = ~np.isfinite(dv)
        if bad.any():
            ab = b["tail"] - b["head"]; t = np.clip(((P[bad] - b["head"]) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            dv[bad] = np.linalg.norm(P[bad] - (b["head"] + t[:, None] * ab), axis=1) * 1.5 + 0.05 * H
        D[:, bi] = dv
    # limbs may only pull vertices close to them (a hand resting on a dress must not drag the dress along)
    allow = np.ones((len(P), nb))
    for bi, b in enumerate(skel):
        key = next((k for k in LIMB_REACH if b["name"].endswith(k) or b["name"].replace("Left", "").replace("Right", "") == k), None)
        if key is None:
            continue
        ab = b["tail"] - b["head"]; t = np.clip(((P - b["head"]) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        de = np.linalg.norm(P - (b["head"] + t[:, None] * ab), axis=1)
        reach = LIMB_REACH[key] * H
        allow[:, bi] = np.clip(1.25 - de / reach, 0, 1)
    if prim_masks is not None:
        for i, pm in enumerate(prim_masks):
            if pm is not None:
                allow[offs[i]:offs[i + 1]] *= np.asarray(pm)[None, :]
    D = D + np.where(allow <= 0.02, 10.0, (1 - allow) ** 2) * H   # far from a limb bone = pushed away, gently near its edge
    tau = 0.018 * H
    dmin = D.min(1, keepdims=True)
    W = np.exp(-(D - dmin) / tau)
    W[(D - dmin) > 5 * tau] = 0
    W *= np.maximum(allow, 1e-6)
    # smooth over the welded surface
    wid = _weld(P, ext * 1e-5)
    nw = wid.max() + 1
    Ww = np.zeros((nw, nb)); np.add.at(Ww, wid, W); cnt = np.bincount(wid, minlength=nw)[:, None]; Ww /= cnt
    e = np.concatenate([wid[F[:, [0, 1]]], wid[F[:, [1, 2]]], wid[F[:, [2, 0]]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nw, nw)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    for _ in range(3):
        Ww = 0.5 * Ww + 0.5 * (A @ Ww) / deg[:, None]
    W = Ww[wid] * allow
    z = W.sum(1) == 0
    if z.any():                      # nothing allowed: the geodesically nearest bone takes it
        W[z] = 0; W[np.where(z)[0], D[z].argmin(1)] = 1.0
    if nb < 4:
        W = np.concatenate([W, np.zeros((len(W), 4 - nb))], 1)
    top = np.argsort(-W, axis=1)[:, :4]
    TW = np.take_along_axis(W, top, 1)
    TW[TW < 0.01] = 0
    TW /= TW.sum(1, keepdims=True) + 1e-12
    top[(TW == 0) | (top >= nb)] = 0
    out = []
    for i in range(len(prims)):
        s = slice(offs[i], offs[i + 1])
        out.append((top[s].astype(np.uint16), TW[s].astype(np.float32)))
    return out

"""Body-part recognition from the drawings (humanoids).

DWPose (whole-body keypoint model, ONNX, runs locally on the CPU) reads the head, shoulders, elbows, wrists,
hips, knees, ankles and toes in every picture. The pictures share one frame, so the 2-D points of the front
and side views pin each joint in 3-D. That is used for:
  * the joints of the skeleton (instead of guessing them from the mesh shape alone),
  * judging generated candidates (an arm the drawings do not have, or one in the wrong place, scores badly),
  * a check before generating: a limb drawn at a different height in the side view than in the front view.
If the model is missing or a picture cannot be read (non-humanoid monsters), everything falls back to the
shape-based guess - nothing gets worse than before.
"""
import json
import os
import urllib.request

import numpy as np
from PIL import Image
from scipy import ndimage

from . import texproj

MODEL_NAME = "dw-ll_ucoco_384.onnx"
MODEL_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"
INPUT_W, INPUT_H = 288, 384
SPLIT = 2.0

# COCO-WholeBody indices ("L" = the character's own left)
KP = {"nose": 0, "eye_L": 1, "eye_R": 2, "ear_L": 3, "ear_R": 4, "shoulder_L": 5, "shoulder_R": 6, "elbow_L": 7,
      "elbow_R": 8, "wrist_L": 9, "wrist_R": 10, "upleg_L": 11, "upleg_R": 12, "knee_L": 13, "knee_R": 14,
      "ankle_L": 15, "ankle_R": 16, "toe_L": 17, "toe_R": 20}
HAND_L = range(91, 112)
HAND_R = range(112, 133)
LIMBS = ("shoulder", "elbow", "wrist", "upleg", "knee", "ankle", "toe")


def model_path(root):
    return os.path.join(root, "models", "dwpose", MODEL_NAME)


def ensure_model(root, log=print):
    p = model_path(root)
    if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
        return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    log("部位認識AI(DWPose)をダウンロード中(約130MB、初回だけ)")
    tmp = p + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, p)
    return p


_SESS = {}


def _session(path):
    if path not in _SESS:
        import onnxruntime as ort
        _SESS[path] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _SESS[path]


def detect(path, model_file, maxside=512):
    """keypoints of one picture in the pixel frame of texproj.picture(path, maxside).
    returns {'kp': (133,2), 'sc': (133,), 'shape': (h,w)} or None"""
    rgb, mask = texproj.picture(path, maxside)
    if mask.sum() < 100:
        return None
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * 1.25, (y1 - y0) * 1.25
    asp = INPUT_W / INPUT_H
    if bw > bh * asp:
        bh = bw / asp
    else:
        bw = bh * asp
    # the drawing on white (the cut-out keeps stray background out of the crop)
    img = np.where(mask[..., None], rgb, 1.0)
    im = Image.fromarray((img * 255).astype(np.uint8))
    crop = im.transform((INPUT_W, INPUT_H), Image.AFFINE,
                        (bw / INPUT_W, 0, cx - bw / 2, 0, bh / INPUT_H, cy - bh / 2),
                        resample=Image.BILINEAR, fillcolor=(255, 255, 255))
    x = np.asarray(crop).astype(np.float32)
    x = (x - np.array([123.675, 116.28, 103.53], np.float32)) / np.array([58.395, 57.12, 57.375], np.float32)
    x = x.transpose(2, 0, 1)[None]
    sess = _session(model_file)
    out = sess.run(None, {sess.get_inputs()[0].name: x})
    sx, sy = out[0][0], out[1][0]                  # (K, W*2), (K, H*2)
    lx = sx.argmax(1); ly = sy.argmax(1)
    vx = sx.max(1); vy = sy.max(1)
    sc = np.minimum(vx, vy)
    kp = np.stack([lx, ly], 1).astype(np.float32) / SPLIT
    kp[:, 0] = kp[:, 0] / INPUT_W * bw + cx - bw / 2
    kp[:, 1] = kp[:, 1] / INPUT_H * bh + cy - bh / 2
    return {"kp": kp, "sc": sc, "shape": (h, w)}


def view_turn(name, side_facing):
    """quarter turns that bring the model into the view of that picture (as in texproj.detect_yaw)"""
    if name == "front":
        return 0
    if name == "back":
        return 2
    if side_facing in ("right", "left"):
        return 1 if (side_facing == "right") == (name == "side") else 3
    return None


def read_pictures(pics, root, side_facing, cache_path=None, log=print):
    """pose of every picture (cached per picture file)"""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path))
        except Exception:
            cache = {}
    out = {}
    mf = None
    for name, path in pics.items():
        if view_turn(name, side_facing) is None:
            continue
        import hashlib
        key = f"{name}:{hashlib.sha1(open(path, 'rb').read()).hexdigest()[:16]}"
        if key in cache:
            c = cache[key]
            out[name] = {"kp": np.array(c["kp"]), "sc": np.array(c["sc"]), "shape": tuple(c["shape"])} if c else None
            continue
        if mf is None:
            mf = ensure_model(root, log)
        try:
            r = detect(path, mf)
        except Exception as ex:
            log(f"部位認識: {name} の絵を読めませんでした ({ex})")
            r = None
        out[name] = r
        cache[key] = {"kp": r["kp"].tolist(), "sc": r["sc"].tolist(), "shape": list(r["shape"])} if r else None
    if cache_path:
        try:
            json.dump(cache, open(cache_path, "w"))
        except Exception:
            pass
    return {k: v for k, v in out.items() if v is not None}


def _point(r, name):
    if name == "hand_L" or name == "hand_R":
        idx = list(HAND_L if name == "hand_L" else HAND_R)
        s = r["sc"][idx]
        good = s > 0.35
        if good.sum() >= 5:
            return r["kp"][idx][good].mean(0), float(np.median(s[good]))
        return None, 0.0
    i = KP[name]
    return r["kp"][i], float(r["sc"][i])


def joints_3d(P, poses, side_facing, pics_shape_mask, min_score=0.35):
    """3-D position of each joint from the 2-D points of all pictures (least squares over the views).
    P: points of the model as it stands (facing +Z, like the front picture).
    pics_shape_mask: {name: mask at the pose's resolution} for the frame fit.
    returns {joint: (xyz, n_views, mean score)}"""
    fits = {}
    for name in poses:
        ex = view_turn(name, side_facing)
        Q, R = texproj._yaw(P, ex)
        lo, cs, iou = texproj.fit(Q, pics_shape_mask[name])
        if iou < 0.6:
            continue
        fits[name] = (R, lo, cs)
    out = {}
    names = list(KP) + ["hand_L", "hand_R"]
    for j in names:
        A = []; b = []; ws = []; sc_all = []
        for name, (R, lo, cs) in fits.items():
            r = poses[name]
            pt, s = _point(r, j)
            if pt is None or s < min_score:
                continue
            # character's left/right are mirrored in the back view; the side view only shows one side reliably
            if name == "back":
                continue
            w = 2.0 if name == "front" else 1.0
            qx = lo[0] + pt[0] * cs; qy = lo[1] - pt[1] * cs
            A.append(R[0]); b.append(qx); ws.append(w * s)
            A.append(R[1]); b.append(qy); ws.append(w * s)
            sc_all.append(s)
        if len(A) < 2:
            continue
        A = np.array(A); b = np.array(b); W = np.sqrt(np.array(ws))
        # depth unknown with the front view alone: keep it out of the solve (filled from the mesh later)
        has_depth = np.abs(A[:, 2]).max() > 0.5
        if has_depth:
            X, *_ = np.linalg.lstsq(A * W[:, None], b * W, rcond=None)
        else:
            X2, *_ = np.linalg.lstsq((A * W[:, None])[:, :2], b * W, rcond=None)
            X = np.array([X2[0], X2[1], np.nan])
        out[j] = (X, len(sc_all), float(np.mean(sc_all)), has_depth)
    return out


def _depth_from_mesh(P, x, y, H):
    near = P[(np.abs(P[:, 0] - x) < 0.015 * H) & (np.abs(P[:, 1] - y) < 0.015 * H)]
    if len(near) < 3:
        return None
    return 0.5 * (near[:, 2].min() + near[:, 2].max())


def markers_from_pose(mesh, guess, poses, side_facing, pics, log=print, skip=()):
    """replace the limb joints of the shape-based guess by the joints read from the drawings, where they are
    read with confidence and fall inside the model"""
    P = np.concatenate([p.pos[np.unique(p.idx)] for p in mesh.prims if len(p.idx)])
    H = P[:, 1].max() - P[:, 1].min()
    masks = {n: texproj.picture(pics[n], 512)[1] for n in poses}
    J = joints_3d(P, poses, side_facing, masks, min_score=0.3)
    if not J:
        return guess, 0
    # inside test with a voxel solid of the model
    solid = None
    try:
        allF = []; off = 0; Ps = []
        for p in mesh.prims:
            if len(p.idx):
                allF.append(p.idx.reshape(-1, 3).astype(np.int64) + off); Ps.append(p.pos); off += len(p.pos)
        from .rig import voxelize as vox
        solid, lo, cs = vox(np.concatenate(Ps), np.concatenate(allF), res=120)
        dist_out, idx_in = ndimage.distance_transform_edt(~solid, return_indices=True)
    except Exception:
        solid = None
    mk = {k: list(v) for k, v in guess.items()}
    used = 0
    snapped = {}

    def place(j):
        """3-D point of joint j from the drawings, pulled inside the model; None if it is not credible"""
        if j in snapped:
            return snapped[j]
        if j not in J:
            return None
        X, nv, s, has_depth = J[j]; X = X.copy()
        if not has_depth:
            z = _depth_from_mesh(P, X[0], X[1], H)
            if z is None:
                snapped[j] = None; return None
            X[2] = z
        if solid is not None:
            c = np.clip(((X - lo) / cs).astype(int), 0, np.array(solid.shape) - 1)
            if dist_out[c[0], c[1], c[2]] * cs > 0.04 * H:
                snapped[j] = None; return None
            if dist_out[c[0], c[1], c[2]] > 0:
                ci = idx_in[:, c[0], c[1], c[2]]; X = (ci + 0.5) * cs + lo
        snapped[j] = X
        return X
    # a whole arm read from the drawing (shoulder, elbow, wrist all credible, sensible lengths) beats the shape
    # guess even when that guess is far off (an arm folded in front of the body, holding something)
    whole = set()
    for sd in "LR":
        ch = [place(f"{n}_{sd}") for n in ("shoulder", "elbow", "wrist")]
        ok = all(c_ is not None for c_ in ch)
        l1 = np.linalg.norm(ch[1] - ch[0]) if ok else 0; l2 = np.linalg.norm(ch[2] - ch[1]) if ok else 1
        if ok and 0.07 * H < l1 < 0.25 * H and 0.06 * H < l2 < 0.25 * H and 0.5 < l1 / max(l2, 1e-6) < 2.0:
            for n, c_ in zip(("shoulder", "elbow", "wrist"), ch):
                mk[f"{n}_{sd}"] = [float(v) for v in c_]; whole.add(f"{n}_{sd}"); used += 1
            hj = place(f"hand_{sd}")
            hd = hj if hj is not None and np.linalg.norm(hj - ch[2]) < 0.1 * H else ch[2] + (ch[2] - ch[1]) * 0.35
            mk[f"hand_{sd}"] = [float(v) for v in hd]; whole.add(f"hand_{sd}"); whole.add(sd + "_done")
        # elbow unreadable (an arm bent in front of the body often is): shoulder and hand from the drawing,
        # the elbow found by following that arm through the model
        if sd + "_done" not in whole and ch[0] is not None and ch[2] is not None:
            hj = place(f"hand_{sd}")
            if np.linalg.norm(ch[2] - ch[0]) < 0.35 * H:
                try:
                    from .rig import refine_arms
                    M2 = {k: np.asarray(v, float) for k, v in mk.items()}
                    M2[f"shoulder_{sd}"] = ch[0]; M2[f"wrist_{sd}"] = ch[2]
                    M2[f"hand_{sd}"] = hj if hj is not None else ch[2] + (ch[2] - ch[0]) * 0.15
                    M2[f"elbow_{sd}"] = 0.5 * (ch[0] + ch[2])
                    allF = []; off = 0; Ps = []
                    for p_ in mesh.prims:
                        if len(p_.idx):
                            allF.append(p_.idx.reshape(-1, 3).astype(np.int64) + off); Ps.append(p_.pos); off += len(p_.pos)
                    refine_arms(np.concatenate(Ps), np.concatenate(allF), M2, H)
                    for n in ("shoulder", "elbow", "wrist", "hand"):
                        mk[f"{n}_{sd}"] = [float(v) for v in M2[f"{n}_{sd}"]]; whole.add(f"{n}_{sd}")
                    used += 3
                except Exception:
                    pass
    for j, (X, nv, s, has_depth) in J.items():
        if j in whole:
            continue
        if j not in mk or j.startswith(("nose", "eye", "ear")) or j.startswith(tuple(skip)):
            continue
        X = X.copy()
        if not has_depth:
            z = _depth_from_mesh(P, X[0], X[1], H)
            if z is None:
                continue
            X[2] = z
        if solid is not None:
            c = np.clip(((X - lo) / cs).astype(int), 0, np.array(solid.shape) - 1)
            d_out = dist_out[c[0], c[1], c[2]] * cs
            if d_out > 0.04 * H:            # far outside the model: the drawing and the model disagree here
                continue
            if d_out > 0:
                ci = idx_in[:, c[0], c[1], c[2]]
                X = (ci + 0.5) * cs + lo
        # a joint read from the drawing should not jump to another body part
        if np.linalg.norm(X - np.asarray(guess[j])) > 0.2 * H:
            continue
        mk[j] = [float(v) for v in X]; used += 1
    # neck and trunk from the shoulders read in the drawing (long hair hides the neck from the shape guess)
    if "shoulder_L" in J and "shoulder_R" in J and J["shoulder_L"][2] > 0.45 and J["shoulder_R"][2] > 0.45:
        sy = 0.5 * (J["shoulder_L"][0][1] + J["shoulder_R"][0][1])
        ny_ = sy + 0.035 * H
        if abs(ny_ - guess["neck"][1]) > 0.04 * H and ny_ < guess["head_top"][1] - 0.08 * H:
            mk["neck"] = [guess["neck"][0], float(ny_), guess["neck"][2]]
            hp = np.asarray(mk["hips"]); nk = np.asarray(mk["neck"])
            mk["spine"] = list(map(float, hp + (nk - hp) * 0.33)); mk["chest"] = list(map(float, hp + (nk - hp) * 0.66))
            ht = np.asarray(mk["head_top"]); mk["head"] = list(map(float, nk + (ht - nk) * 0.125))
            log("部位認識: 首の高さを絵の肩の位置から決めました")
    # the hand points from the wrist to the palm
    for sd in ("L", "R"):
        if f"wrist_{sd}" in mk and f"elbow_{sd}" in mk and f"hand_{sd}" not in J:
            w = np.asarray(mk[f"wrist_{sd}"]); e = np.asarray(mk[f"elbow_{sd}"])
            if np.linalg.norm(np.asarray(mk[f"hand_{sd}"]) - w) > 0.08 * H:
                mk[f"hand_{sd}"] = [float(v) for v in w + (w - e) * 0.35]
    if used:
        log(f"部位認識: 絵から読んだ関節 {used} か所を使いました")
    return mk, used


def pose_score(mesh_points, poses, side_facing, masks, H):
    """how far the joints read from the drawings lie outside a generated model (0 = all inside).
    An arm the model puts somewhere else leaves the drawing's elbow/wrist hanging in the air."""
    J = joints_3d(mesh_points, poses, side_facing, masks)
    if not J:
        return None
    from scipy.spatial import cKDTree
    tree = cKDTree(mesh_points)
    errs = []
    for j, (X, nv, s, has_depth) in J.items():
        if not has_depth or not j.startswith(("elbow", "wrist", "hand", "knee", "ankle", "shoulder")):
            continue
        d, _ = tree.query(X)
        errs.append(min(d / H, 0.15))
    return float(np.mean(errs)) if errs else None


def consistency_warnings(poses, side_facing, masks):
    """limbs drawn at a different height in the side views than in the front view"""
    msgs = []
    if "front" not in poses:
        return msgs
    def norm_y(name, pt):
        m = masks[name]; ys = np.nonzero(m)[0]
        return (pt[1] - ys.min()) / max(ys.max() - ys.min(), 1)
    f = poses["front"]
    for name in ("side", "side2"):
        if name not in poses:
            continue
        r = poses[name]
        for j, label in (("elbow", "肘"), ("wrist", "手首"), ("knee", "膝")):
            # only when the front view shows BOTH sides clearly: otherwise the side view may simply show the arm
            # the front reading missed (e.g. the arm holding something across the body)
            if min(f["sc"][KP[f"{j}_{s}"]] for s in "LR") < 0.45:
                continue
            ys_f = [norm_y("front", f["kp"][KP[f"{j}_{s}"]]) for s in "LR"]
            ys_s = [norm_y(name, r["kp"][KP[f"{j}_{s}"]]) for s in "LR" if r["sc"][KP[f"{j}_{s}"]] > 0.55]
            if not ys_s:
                continue
            # every height seen in the side view should match one in the front view
            worst = max(min(abs(a - b) for b in ys_f) for a in ys_s)
            if worst > 0.06:
                msgs.append(f"「{'横' if name == 'side' else '反対の横'}」の絵の{label}の高さが正面の絵と合っていません"
                            f"(全身の {worst * 100:.0f}% ずれ)。腕や足が二重になる原因になります")
    return msgs


# ---------------------------------------------------------------- making the views agree before generating
def harmonise(framed, model_file, log=print, max_shift=0.1):
    """The pictures are drawn by hand, so the side and back views never match the front exactly: an elbow a
    little higher, a hand a little further out. The 3-D generator then tries to satisfy every view and builds
    the limb twice. Here the side/back pictures are gently warped so that their joints sit where the front
    picture puts them (the height for side views; height and mirrored position for the back view).
    framed: {slot: png bytes} in the shared frame ('front', 'back', 'left', 'right'). Returns the same."""
    import io
    import tempfile
    if "front" not in framed or len(framed) < 2:
        return framed, []
    tmpd = tempfile.mkdtemp(prefix="mf_pose_")
    reads = {}
    for slot, data in framed.items():
        p = os.path.join(tmpd, slot + ".png"); open(p, "wb").write(data)
        try:
            r = detect(p, model_file, maxside=1024)
        except Exception:
            r = None
        if r is not None:
            reads[slot] = r
    if "front" not in reads:
        return framed, []
    F = reads["front"]
    msgs = []
    out = dict(framed)
    names = ("shoulder", "elbow", "wrist", "upleg", "knee", "ankle")
    label = {"shoulder": "肩", "elbow": "肘", "wrist": "手首", "upleg": "腰", "knee": "膝", "ankle": "足首"}
    for slot, r in reads.items():
        if slot == "front":
            continue
        im = np.asarray(Image.open(io.BytesIO(framed[slot])).convert("RGB")).astype(np.float32)
        h, w = im.shape[:2]
        fg = im.max(-1) > 8
        ys = np.nonzero(fg.any(1))[0]
        if len(ys) < 10:
            continue
        Hc = ys.max() - ys.min()
        src, dst, moved = [], [], []
        for j in names:
            for sd in "LR":
                i = KP[f"{j}_{sd}"]
                if r["sc"][i] < 0.45:
                    continue
                p = r["kp"][i].astype(float)
                if slot == "back":
                    fi = KP[f"{j}_{sd}"]
                    if F["sc"][fi] < 0.45:
                        continue
                    t = np.array([w - F["kp"][fi][0], F["kp"][fi][1]])
                else:
                    cand = [F["kp"][KP[f"{j}_{s2}"]] for s2 in "LR" if F["sc"][KP[f"{j}_{s2}"]] >= 0.45]
                    if not cand:
                        continue
                    fy = min((c[1] for c in cand), key=lambda y: abs(y - p[1]))
                    t = np.array([p[0], fy])
                d = np.linalg.norm(t - p)
                if d < 0.012 * Hc or d > max_shift * Hc:
                    continue
                src.append(p); dst.append(t); moved.append(label[j])
        if not src:
            continue
        # a local nudge around each joint only (a soft bump of displacement), the rest of the picture stays put
        T = np.array(dst, float); Dk = np.array([sp - tp for sp, tp in zip(src, dst)], float)
        sig = 0.055 * Hc
        yy0, xx0 = np.mgrid[0:h:4, 0:w:4].astype(np.float32)
        num = np.zeros(yy0.shape + (2,), np.float32); den = np.zeros(yy0.shape, np.float32)
        for t, dk in zip(T, Dk):
            g = np.exp(-((xx0 - t[0]) ** 2 + (yy0 - t[1]) ** 2) / (2 * sig * sig))
            num += g[..., None] * dk; den += g
        coarse = num / np.maximum(den, 1.0)[..., None]      # never more than the joint's own shift
        dx = ndimage.zoom(coarse[..., 0], 4, order=1)[:h, :w]
        dy = ndimage.zoom(coarse[..., 1], 4, order=1)[:h, :w]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        warped = np.stack([ndimage.map_coordinates(im[..., c], [yy + dy, xx + dx], order=1, mode="constant", cval=0)
                           for c in range(3)], -1)
        b = io.BytesIO(); Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).save(b, "PNG")
        out[slot] = b.getvalue()
        jp = {"back": "背面", "left": "左向き", "right": "右向き"}.get(slot, slot)
        msgs.append(f"{jp}の絵の{'・'.join(sorted(set(moved)))}の位置を正面の絵に合わせて少し補正しました")
    for m in msgs:
        log(m)
    return out, msgs


# ---------------------------------------------------------------- common sense: a humanoid has two arms
def expected_limbs(poses):
    """what anyone sees in the front drawing: how many arms (and legs) the character has"""
    f = poses.get("front")
    if f is None:
        return None
    arms = sum(1 for s in "LR" if f["sc"][KP[f"shoulder_{s}"]] > 0.35 and
               max(f["sc"][KP[f"elbow_{s}"]], f["sc"][KP[f"wrist_{s}"]]) > 0.35)
    return {"arms": max(arms, 2) if arms else 2, "legs": 2}


def extra_arm_score(P, C, poses, side_facing, masks, hair_rgb=None):
    """Area of arm-like surface the drawings do not explain (0 = none): thin parts at arm height, beside the
    body, that are neither on the drawn arms, nor hair, nor wings behind the back. A second copy of an arm
    built by the generator shows up here; the real arms, bent or straight, do not."""
    J = joints_3d(P, poses, side_facing, masks)
    need = [f"{j}_{s}" for s in "LR" for j in ("shoulder", "elbow", "wrist")]
    if any(k not in J or not J[k][3] for k in need):
        return None
    H = P[:, 1].max() - P[:, 1].min()
    sh = {s: J[f"shoulder_{s}"][0] for s in "LR"}
    chains = []
    for s in "LR":
        pts = [J[f"shoulder_{s}"][0], J[f"elbow_{s}"][0], J[f"wrist_{s}"][0]]
        if f"hand_{s}" in J and J[f"hand_{s}"][3]:
            pts.append(J[f"hand_{s}"][0])
        else:
            pts.append(pts[-1] + (pts[-1] - pts[-2]) * 0.4)
        chains.append(np.array(pts))
    top = max(sh["L"][1], sh["R"][1]) + 0.03 * H
    waist = min(J["elbow_L"][0][1], J["elbow_R"][0][1]) - 0.05 * H     # the skirt/hips below are not arms
    zc = 0.5 * (sh["L"][2] + sh["R"][2])
    half = 0.5 * abs(sh["L"][0] - sh["R"][0])

    def dist_chain(X, c):
        d = np.full(len(X), np.inf)
        for a, b in zip(c[:-1], c[1:]):
            ab = b - a; t = np.clip(((X - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(X - (a + t[:, None] * ab), axis=1))
        return d
    band = (P[:, 1] > waist) & (P[:, 1] < top) & (P[:, 2] > zc - 0.02 * H) & (np.abs(P[:, 0]) > 0.9 * half) \
        & (np.abs(P[:, 0]) < half + 0.14 * H)        # beside the body, not out on the wings
    if hair_rgb is not None:
        band &= np.linalg.norm(C - np.asarray(hair_rgb), axis=1) > 0.18
    X = P[band]
    if len(X) == 0:
        return 0.0
    near = np.minimum(dist_chain(X, chains[0]), dist_chain(X, chains[1]))
    # explained: on the drawn arms (or the hand and what it holds), or on the torso (close to the middle)
    stray = near > 0.06 * H
    # thin = a limb, not the torso or a skirt: few neighbours across
    from scipy.spatial import cKDTree
    Y = X[stray]
    if len(Y) < 50:
        return 0.0
    tree = cKDTree(P)
    cnt = np.array([len(i) for i in tree.query_ball_point(Y[::max(1, len(Y) // 4000)], 0.05 * H)])
    thin_frac = float((cnt < np.percentile([len(i) for i in tree.query_ball_point(X[::max(1, len(X) // 4000)], 0.05 * H)], 40)).mean())
    return float(len(Y) / max(len(P), 1) * thin_frac * 100)


def nose_uv(pose, min_score=0.5):
    """the drawn nose tip in a picture (0..1 of its width/height), from the face points of the pose reader"""
    if not pose:
        return None
    kp, sc = np.asarray(pose["kp"]), np.asarray(pose["sc"])
    if len(kp) < 91:
        return None
    face = 23                                  # COCO-WholeBody: 17 body + 6 feet, then 68 face points
    idx = [face + 30, face + 33]               # nose tip, nose bottom
    if min(sc[idx]) < min_score:
        return None
    x, y = kp[face + 30]
    h, w = pose["shape"][:2]
    return float(x / w), float(y / h)


def face_uv(pose, min_score=0.45):
    """eye centres (character's left/right) and nose tip in a picture, 0..1 of its size"""
    if not pose:
        return None
    kp, sc = np.asarray(pose["kp"]), np.asarray(pose["sc"])
    if len(kp) < 91:
        return None
    f = 23
    h, w = pose["shape"][:2]
    out = {}
    # (68-point face: 36-41 the eye on the picture's left = the character's right)
    for name, ids in (("eye_R", range(f + 36, f + 42)), ("eye_L", range(f + 42, f + 48))):
        ids = list(ids)
        if sc[ids].mean() < min_score:
            return None
        x, y = kp[ids].mean(0); out[name] = (float(x / w), float(y / h))
    return out

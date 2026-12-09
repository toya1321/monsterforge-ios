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
    return rig.symmetrize(rig.guess_markers(P, F, kind, wings, tail))


def skirt_masks(m, skel, n_orig):
    """skirt cloth follows the hips (thighs a little), never the shins/feet; generated legs follow only their own leg"""
    names = [b["name"] for b in skel]; masks = []
    for i, p in enumerate(m.prims):
        mk = np.ones(len(skel))
        if i < n_orig:
            for j, n in enumerate(names):
                if n.endswith(("LowerLeg", "Foot")):
                    mk[j] = 0.0
                elif n.endswith("UpperLeg"):
                    mk[j] = 0.35
        else:
            side = "Left" if p.pos[:, 0].mean() > 0 else "Right"
            for j, n in enumerate(names):
                mk[j] = 1.0 if (n == "Hips" or (n.startswith(side) and n.endswith(("UpperLeg", "LowerLeg", "Foot")))) else 0.0
        masks.append(mk)
    return masks


def build(m, markers, kind, wings, tail, out_path, height, log=print, res=96, skirt=False, n_orig=None):
    t0 = time.time()
    skel = rig.build_skeleton(markers, kind, wings, tail)
    log(f"骨 {len(skel)} 本")
    masks = skirt_masks(m, skel, n_orig if n_orig is not None else len(m.prims)) if (skirt and kind == "humanoid") else None
    W = rig.skin_weights(tris(m), skel, res=res, log=log, prim_masks=masks)
    log(f"ウェイト計算 {time.time() - t0:.1f} 秒")
    clips = anims.make_clips(skel, kind, wings, tail, height, skirt)
    glb.write_glb(out_path, m, skel, W, clips)
    log(f"書き出し完了: モーション {len(clips)} 種類 ({', '.join(c['name'] for c in clips)})")
    return skel, clips

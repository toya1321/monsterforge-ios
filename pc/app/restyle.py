"""Hair and accessories rebuilt the way 3-D game characters are made.

The generator gives the hair as one lumpy surface with a blotchy texture, and the jewellery as misshapen,
smeared blobs. Here
  - the hair surface is smoothed and painted one clean hair colour, and strands (tapered ribbons with anime
    hair shading: a soft highlight band, darker edges and tips) are laid over it, traced from the crown down
    along the surface to the tips - the generated shape decides where the hair goes, the strands how it looks;
  - every piece of jewellery (a colour region that is neither skin nor hair nor the clothes around the head and
    neck) is smoothed and given one clean colour.
"""
import io
import os

import numpy as np
from PIL import Image

from . import glb, texproj


def _dbg(log, t):
    if os.environ.get("MF_DEBUG"):
        log("DBG " + t)


def _flat_material(model, name, rgb, double=False, tex=None):
    if tex is None:
        # one colour: a colour factor, no texture (nothing later can paint into it by mistake)
        lin = np.clip(np.asarray(rgb, float), 0, 1) ** 2.2
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [float(lin[0]), float(lin[1]), float(lin[2]), 1.0],
                                                    "metallicFactor": 0.0, "roughnessFactor": 0.7}}
        if double:
            m["doubleSided"] = True
        model.materials.append(m)
        return len(model.materials) - 1
    im = tex
    b = io.BytesIO(); im.save(b, "PNG")
    model.image_bytes.append(b.getvalue()); model.images.append({"mimeType": "image/png"})
    t = {"source": len(model.images) - 1}
    if model.samplers:
        t["sampler"] = 0
    model.textures.append(t)
    m = {"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": len(model.textures) - 1},
                                                "metallicFactor": 0.0, "roughnessFactor": 0.7}}
    if double:
        m["doubleSided"] = True
    model.materials.append(m)
    return len(model.materials) - 1


def _lab2srgb(lab):
    """inverse of texproj._srgb2lab (D65)"""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    def finv(t):
        return np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)
    X = 0.95047 * finv(fx); Y = finv(fy); Z = 1.08883 * finv(fz)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    rgb = np.stack([r, g, bl], -1)
    return np.clip(np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - 0.055), 0, 1)


def _taubin(P, F, movable, it=10, lam=0.5, mu=-0.53):
    import scipy.sparse as sp
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(P), len(P))).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    m = movable & (deg > 0)
    P = P.copy()
    for _ in range(it):
        for f in (lam, mu):
            avg = (A @ P) / np.maximum(deg, 1)[:, None]
            P[m] += f * (avg[m] - P[m])
    return P


def _split(model, p, sel, name, rgb, double=False, tex=None, uvs=None):
    """move the faces `sel` of prim p into a new prim with their own material"""
    F = p.idx.reshape(-1, 3)
    Fs = F[sel]
    u = np.unique(Fs); re = -np.ones(len(p.pos), int); re[u] = np.arange(len(u))
    q = glb.Prim(); q.pos = p.pos[u].copy(); q.nrm = p.nrm[u].copy() if p.nrm is not None else None
    q.uv = (uvs[u] if uvs is not None else np.full((len(u), 2), 0.5)).astype(np.float32)
    q.idx = re[Fs].reshape(-1).astype(np.uint32)
    q.material = _flat_material(model, name, rgb, double, tex)
    p.idx = F[~sel].reshape(-1).astype(np.uint32)
    model.prims.append(q)
    return q


def _face_adj(F, nv):
    import scipy.sparse as sp
    nf = len(F)
    rows = np.repeat(np.arange(nf), 3); cols = F.reshape(-1)
    VF = sp.coo_matrix((np.ones(len(rows)), (cols, rows)), shape=(nv, nf)).tocsr()
    A = (VF.T @ VF).tocsr()
    A.data[:] = 1.0
    return A


def _majority(A, lab, it=6):
    """a face takes the label most of its neighbours have (labels as a boolean): noise in the colour reading
    would otherwise cut the hair into shards"""
    x = lab.astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(it):
        x = (A @ x) / np.maximum(deg, 1)
        x = (x > 0.5).astype(float)
    return x > 0.5


def _normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def _orient(Nn, Nold):
    """new normals turned to agree with the old ones point by point (the generator's winding is not consistent)"""
    if Nold is None:
        return Nn
    sg = np.sign(np.einsum("ij,ij->i", Nn, Nold)); sg[sg == 0] = 1
    return Nn * sg[:, None]


def _hair_texture(rgb):
    """anime hair strand: u across, v from root (0) to tip (1)"""
    W_, H_ = 64, 256
    u = np.linspace(0, 1, W_)[None, :]; v = np.linspace(0, 1, H_)[:, None]
    base = np.asarray(rgb, float)[None, None]
    edge = 1 - 0.28 * (np.abs(u - 0.5) * 2) ** 2                   # darker towards the strand's sides
    tip = 1 - 0.15 * np.clip((v - 0.5) / 0.5, 0, 1)                # and towards its tip
    band = 0.25 * np.exp(-((v - 0.11) / 0.03) ** 2)   # the soft highlight ring
    im = base * (edge * tip)[..., None] + band[..., None] * (1 - base) * 0.9
    return Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8))


def restyle(model, head_c, head_r, skin_srgb, log=print, hair=True, acc=True):
    from scipy.spatial import cKDTree
    Ps, Ns, Cs = texproj.sample_colours(model, 400000)
    Ls = texproj._srgb2lab(np.clip(Cs, 0, 1))
    tree = cKDTree(Ps)
    sk = texproj._srgb2lab(np.clip(np.asarray(skin_srgb, float)[None], 0, 1))[0]
    top = (np.linalg.norm((Ps - head_c)[:, [0, 2]], axis=1) < 0.6 * head_r) & (Ps[:, 1] > head_c[1] + 0.6 * head_r)
    if top.sum() < 30:
        return
    hl = np.median(Ls[top], 0)
    hair_rgb = np.median(np.clip(Cs[top], 0, 1), 0)
    old = [p for p in model.prims if p.material is None or not
           model.materials[p.material].get("name", "").startswith(("tmpl_", "orb", "legs_"))]
    n_acc = n_hair_f = 0
    strands = []
    for p in old:
        F = p.idx.reshape(-1, 3)
        if not len(F):
            continue
        c = p.pos[F].mean(1)
        _, nn = tree.query(c); lab = Ls[nn]
        near_head = np.linalg.norm(c - head_c, axis=1) < 3.2 * head_r
        hue_h = hl[1:] / (np.linalg.norm(hl[1:]) + 1e-6)
        cv = lab[:, 1:] / (np.linalg.norm(lab[:, 1:], axis=1, keepdims=True) + 1e-6)
        chroma = np.linalg.norm(lab[:, 1:], axis=1)
        is_hair = near_head & (np.linalg.norm(cv - hue_h, axis=1) < 0.45) & (chroma > 0.3 * np.linalg.norm(hl[1:])) & \
            (np.abs(lab[:, 0] - hl[0]) < 45)
        is_skin = (np.linalg.norm(lab[:, 1:] - sk[1:], axis=1) < 22) & (np.abs(lab[:, 0] - sk[0]) < 30)
        # ---- jewellery: saturated or metallic colours that are neither hair nor skin, round the head and neck
        if acc:
            jz = (np.linalg.norm(c - head_c, axis=1) < 2.2 * head_r) & ~is_hair & ~is_skin & \
                 ((chroma > 25) | (lab[:, 0] > 85))
            if jz.sum() > 20:
                X = lab[jz]
                # a few colour groups (gold, a gem colour, ...)
                k = min(3, max(1, int(jz.sum() // 300)))
                rng = np.random.default_rng(0)
                cen = X[rng.choice(len(X), k, replace=False)]
                for _ in range(15):
                    lb = np.argmin(((X[:, None] - cen[None]) ** 2).sum(-1), 1)
                    cen = np.array([X[lb == j].mean(0) if (lb == j).any() else cen[j] for j in range(k)])
                idx_j = np.where(jz)[0]
                labj = np.full(len(F), -1); labj[idx_j] = lb
                for j in range(k):
                    sel = labj == j
                    if sel.sum() < 10:
                        continue
                    Aj = _face_adj(F, len(p.pos))
                    sel = _majority(Aj, sel, 3) & (labj >= 0)
                    if sel.sum() < 10:
                        continue
                    # pieces, not a big held object (a ball in the hand is rebuilt elsewhere)
                    from scipy.sparse.csgraph import connected_components
                    sub = np.where(sel)[0]
                    ncomp, cl = connected_components(Aj[sub][:, sub], directed=False)
                    keep = np.zeros(len(sub), bool)
                    for ci in range(ncomp):
                        mem = sub[cl == ci]
                        ext = np.ptp(c[mem], axis=0).max()
                        if ext < 0.6 * head_r:
                            keep[cl == ci] = True
                    sel = np.zeros(len(F), bool); sel[sub[keep]] = True
                    if sel.sum() < 10:
                        continue
                    _, nnj = tree.query(c[sel]); col = np.median(np.clip(Cs[nnj], 0, 1), 0)
                    # smooth the piece (its own points only)
                    vs = np.unique(F[sel])
                    mov = np.zeros(len(p.pos), bool); mov[vs] = True
                    others = np.unique(F[~sel]); mov[others] = False
                    p.pos = _taubin(p.pos.astype(float), F[sel], mov, it=8).astype(np.float32)
                    labj = labj[~sel]
                    q = _split(model, p, sel, "tmpl_acc", col, double=True)
                    q.nrm = _orient(_normals(q.pos.astype(float), q.idx.reshape(-1, 3)), q.nrm).astype(np.float32)
                    F = p.idx.reshape(-1, 3); c = p.pos[F].mean(1)
                    _, nn = tree.query(c); lab = Ls[nn]
                    n_acc += int(sel.sum())
                # recompute masks for the remaining faces
                cv = lab[:, 1:] / (np.linalg.norm(lab[:, 1:], axis=1, keepdims=True) + 1e-6)
                chroma = np.linalg.norm(lab[:, 1:], axis=1)
                near_head = np.linalg.norm(c - head_c, axis=1) < 3.2 * head_r
                is_hair = near_head & (np.linalg.norm(cv - hue_h, axis=1) < 0.45) & (chroma > 0.3 * np.linalg.norm(hl[1:])) & \
                    (np.abs(lab[:, 0] - hl[0]) < 45)
        # ---- hair: smooth surface, clean anime colouring
        if hair and is_hair.sum() > 50:
            A_ = _face_adj(F, len(p.pos))
            is_hair = _majority(A_, is_hair) & near_head
            vs = np.unique(F[is_hair])
            mov = np.zeros(len(p.pos), bool); mov[vs] = True
            mov[np.unique(F[~is_hair])] = False
            p.pos = _taubin(p.pos.astype(float), F[is_hair], mov, it=12).astype(np.float32)
            q = _split(model, p, is_hair, "tmpl_hair", None, double=True, tex=_hair_texture(hair_rgb))
            q.nrm = _orient(_normals(q.pos.astype(float), q.idx.reshape(-1, 3)), q.nrm).astype(np.float32)
            # uv: u round the head, v down from the crown (the highlight ring sits a little below the crown)
            d_ = q.pos - head_c
            ang = (np.arctan2(d_[:, 0], d_[:, 2]) / (2 * np.pi)) % 1.0
            top_y = head_c[1] + 1.05 * head_r
            v_ = np.clip((top_y - q.pos[:, 1]) / (3.2 * head_r), 0, 1)
            q.uv = np.stack([0.5 + 0.0 * ang, v_], 1).astype(np.float32)
            n_hair_f += int(is_hair.sum())
    log(f"髪と飾りを作り直しました(髪 {n_hair_f} 面・飾り {n_acc} 面をなめらかにして、きれいな色に)")


def _strands(model, hair_prims, head_c, head_r, hair_rgb, log):
    """strands traced over the hair surface from the crown down to the tips, as tapered ribbons"""
    from scipy.spatial import cKDTree
    P = np.concatenate([q.pos[q.idx.reshape(-1, 3)].mean(1) for q in hair_prims]).astype(float)
    N = np.concatenate([_normals(q.pos.astype(float), q.idx.reshape(-1, 3))[q.idx.reshape(-1, 3)].mean(1) for q in hair_prims])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    # (outward from the head's middle)
    flip = np.einsum("ij,ij->i", N, P - head_c) < 0
    N[flip] *= -1
    t = cKDTree(P)
    step = 0.035 * head_r
    # seeds: spread over the hair, more from the upper head (every strand runs down from there)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(P))
    seeds = []
    taken = cKDTree(np.zeros((1, 3)) + 1e9)
    sp_ = 0.09 * head_r
    chosen = []
    for i in order:
        if P[i, 1] < head_c[1] - 0.2 * head_r and rng.random() > 0.35:
            continue
        if chosen and np.min(np.linalg.norm(np.array(chosen[-200:]) - P[i], axis=1)) < sp_:
            continue
        chosen.append(P[i]); seeds.append(i)
        if len(seeds) > 700:
            break
    Vs, Fs, UVs = [], [], []
    off = 0
    for si in seeds:
        p = P[si].copy(); d_prev = None
        pts = [p.copy()]; nrm = [N[si]]
        for _ in range(160):
            dd, j = t.query(p)
            if dd > 3 * step:
                break
            n = N[j]
            g = np.array([0, -1.0, 0]) - n * (-n[1])
            g = g - n * np.dot(g, n)
            if np.linalg.norm(g) < 0.15:
                break
            g /= np.linalg.norm(g)
            if d_prev is not None:
                g = 0.6 * g + 0.4 * d_prev; g /= np.linalg.norm(g)
            q = p + g * step
            dd2, j2 = t.query(q)
            if dd2 > 2.5 * step:
                break
            q = q - N[j2] * np.dot(q - P[j2], N[j2])          # back onto the surface
            if q[1] > p[1] - 0.15 * step:
                break
            d_prev = (q - p) / (np.linalg.norm(q - p) + 1e-12)
            p = q; pts.append(p.copy()); nrm.append(N[j2])
        if len(pts) < 5:
            continue
        pts = np.array(pts); nrm = np.array(nrm)
        # smooth the path a little
        for _ in range(3):
            pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        n_ = len(pts)
        s = np.linspace(0, 1, n_)
        width = 0.075 * head_r * (1 - s ** 1.5) * (0.8 + 0.4 * rng.random()) + 0.004 * head_r
        lift = (0.006 + 0.01 * rng.random()) * head_r
        tang = np.gradient(pts, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
        side = np.cross(tang, nrm); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
        base = pts + nrm * lift
        # a slight arch across the strand (round, not a flat card)
        L_ = base - side * width[:, None] - nrm * 0.3 * width[:, None]
        R_ = base + side * width[:, None] - nrm * 0.3 * width[:, None]
        M_ = base + nrm * 0.15 * width[:, None]
        V = np.concatenate([L_, M_, R_])
        uv = np.concatenate([np.stack([np.zeros(n_), s], 1), np.stack([np.full(n_, 0.5), s], 1), np.stack([np.ones(n_), s], 1)])
        f = []
        for i in range(n_ - 1):
            for a, b in ((0, 1), (1, 2)):
                p0, p1 = a * n_ + i, b * n_ + i
                f += [[p0, p0 + 1, p1], [p1, p0 + 1, p1 + 1]]
        Vs.append(V); UVs.append(uv); Fs.append(np.array(f) + off); off += len(V)
    if not Vs:
        return
    V = np.concatenate(Vs); F = np.concatenate(Fs); UV = np.concatenate(UVs)
    N2 = _normals(V, F)
    pr = glb.Prim(); pr.pos = V.astype(np.float32); pr.nrm = N2.astype(np.float32); pr.uv = UV.astype(np.float32)
    pr.idx = F.reshape(-1).astype(np.uint32)
    pr.material = _flat_material(model, "tmpl_hair", hair_rgb, double=True, tex=_hair_texture(hair_rgb))
    model.prims.append(pr)
    _dbg(log, f"strands {len(Vs)} verts {len(V)}")

"""Game-ready version of a finished model, in the way commercial mobile/console monster models are built:
one light mesh (some thousands of triangles), one small colour texture, the same skeleton and motions.

  high-poly rigged model -> welded -> reduced to N triangles -> new UV layout -> colours baked onto one
  texture -> skin weights carried over -> game.glb (+ ramp texture and a toon/outline shader for Unity)

Mesh reduction is built in (quadric edge collapse). UV layout: xatlas, installed by install.bat; without it
a plain built-in layout is used (coarser)."""
import io
import os
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from . import glb, texproj


# ---------------------------------------------------------------- merge
def _merge(model, weights):
    """all parts as one triangle list (positions welded), with per-vertex skin weights"""
    P, F, J, W = [], [], [], []
    off = 0
    for k, p in enumerate(model.prims):
        f = p.idx.reshape(-1, 3)
        if not len(f):
            continue
        P.append(p.pos.astype(np.float64)); F.append(f + off)
        if weights is not None:
            J.append(weights[k][0].astype(np.int64)); W.append(weights[k][1].astype(np.float64))
        off += len(p.pos)
    P = np.concatenate(P); F = np.concatenate(F)
    J = np.concatenate(J) if J else None; W = np.concatenate(W) if W else None
    # weld by position (parts and UV seams are separate vertices)
    q = np.round(P / 1e-5).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    Pw = P[first]; Fw = inv[F]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    return Pw, Fw[ok], P, J, W


# ---------------------------------------------------------------- reduce
def _reduce(P, F, target, log, vweight=None):
    try:
        V, Fq = qem_reduce(P, F, target, vweight=vweight)
        log(f"ゲーム用: 面を {len(F)} → {len(Fq)} 三角形に減らしました(内蔵版)")
        return V, Fq
    except Exception as ex:
        log(f"(内蔵の面減らしに失敗、簡易版で続けます: {ex})")
    # fallback: vertex clustering, the cell size searched for the target count
    lo, hi = 1e-4, 0.2
    best = None
    for _ in range(18):
        c = (lo * hi) ** 0.5
        q = np.floor(P / c).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.reshape(-1)
        f = inv[F]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f = np.unique(np.sort(f[ok], 1), axis=0) if False else f[ok]
        n = len(f)
        if best is None or abs(n - target) < abs(len(best[1]) - target):
            best = (inv, f, c)
        if n > target:
            lo = c
        else:
            hi = c
    inv, f, c = best
    nv = inv.max() + 1
    V = np.zeros((nv, 3)); cnt = np.zeros(nv)
    np.add.at(V, inv, P); np.add.at(cnt, inv, 1)
    V /= np.maximum(cnt, 1)[:, None]
    used, f2 = np.unique(f, return_inverse=True)
    log(f"ゲーム用: 面を {len(F)} → {len(f)} 三角形に減らしました(簡易版。install.bat を実行すると、より綺麗に減らせます)")
    return V[used], f2.reshape(-1, 3)


def qem_reduce(V, F, target, max_pass=200, vweight=None):
    """edge collapses by quadric error, many at once per pass (each vertex in at most one collapse), cheapest
    first; collapses that would turn a triangle over are not made. Open edges are kept in place (heavily
    weighted), so outlines and part borders stay."""
    V = V.astype(np.float64).copy(); F = F.astype(np.int64).copy()
    n = len(V)

    def planes(V, F):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        nn = np.cross(b - a, c - a); ar = np.linalg.norm(nn, axis=1)
        nn = nn / (ar[:, None] + 1e-20)
        d = -np.einsum("ij,ij->i", nn, a)
        pl = np.concatenate([nn, d[:, None]], 1)
        return pl, ar
    pl, ar = planes(V, F)
    Kf = np.einsum("fi,fj->fij", pl, pl) * ar[:, None, None]
    Q = np.zeros((n, 4, 4))
    for k in range(3):
        np.add.at(Q, F[:, k], Kf)
    # open edges: a plane through the edge, upright to the face, heavily weighted
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(len(F)), 3)
    Es = np.sort(E, 1)
    key = Es[:, 0] * (n + 1) + Es[:, 1]
    uk, cnt = np.unique(key, return_counts=True)
    border = np.isin(key, uk[cnt == 1])
    if border.any():
        e = E[border]; f = fi[border]
        ev = V[e[:, 1]] - V[e[:, 0]]
        bn = np.cross(ev, pl[f, :3]); bn /= np.linalg.norm(bn, axis=1, keepdims=True) + 1e-20
        bd = -np.einsum("ij,ij->i", bn, V[e[:, 0]])
        bp = np.concatenate([bn, bd[:, None]], 1)
        w = np.linalg.norm(ev, axis=1) ** 2 * 50.0
        Kb = np.einsum("fi,fj->fij", bp, bp) * w[:, None, None]
        np.add.at(Q, e[:, 0], Kb); np.add.at(Q, e[:, 1], Kb)
    if vweight is not None:
        Q *= vweight[:, None, None]          # (parts that must keep their shape - the face - weigh more)
    alive = np.ones(n, bool)
    rej = np.zeros(n)
    frac = 1 / 6
    for _ in range(max_pass):
        if len(F) <= target:
            break
        E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
        a, b = E[:, 0], E[:, 1]
        Qs = Q[a] + Q[b]
        cands = [V[a], V[b], 0.5 * (V[a] + V[b])]
        best = None
        for cpos in cands:
            h = np.concatenate([cpos, np.ones((len(cpos), 1))], 1)
            cost = np.einsum("ei,eij,ej->e", h, Qs, h)
            if best is None:
                best = (cost, cpos.copy())
            else:
                m = cost < best[0]
                best[0][m] = cost[m]; best[1][m] = cpos[m]
        cost, newp = best
        # (collapses refused before - they would turn a triangle over - go to the back of the queue)
        if rej.any():
            r_ = rej[a] + rej[b]
            cost = cost * (1 + 4 * r_) + r_ * (np.median(cost) + 1e-12)
        # how many to collapse this pass: each removes ~2 triangles
        need = (len(F) - target) // 2
        order = np.argsort(cost)
        take = order[: max(1, min(int(len(order) * frac), need * 2))]
        rank = np.full(len(E), np.iinfo(np.int64).max); rank[take] = np.arange(len(take))
        vmin = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(vmin, a, rank); np.minimum.at(vmin, b, rank)
        sel = take[(vmin[a[take]] == rank[take]) & (vmin[b[take]] == rank[take])]
        sel = sel[: max(1, need)]
        if not len(sel):
            break
        # tentative move, then undo the collapses that turn a triangle over
        fa, fb = a[sel], b[sel]
        Vn = V.copy(); Vn[fa] = newp[sel]; Vn[fb] = newp[sel]
        remap = np.arange(n); remap[fb] = fa
        Fn = remap[F]
        n0 = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n1 = np.cross(Vn[Fn[:, 1]] - Vn[Fn[:, 0]], Vn[Fn[:, 2]] - Vn[Fn[:, 0]])
        degen = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
        l0 = np.linalg.norm(n0, axis=1); l1 = np.linalg.norm(n1, axis=1)
        flip = (np.einsum("ij,ij->i", n0, n1) <= 0.2 * l0 * l1) & ~degen & (l0 > 1e-14) & np.any(remap[F] != F, axis=1)
        if flip.any():
            badv = np.zeros(n, bool); badv[F[flip].reshape(-1)] = True
            ok = ~(badv[fa] | badv[fb])
            rej[fa[~ok]] += 1; rej[fb[~ok]] += 1
            sel = sel[ok]; fa, fb = a[sel], b[sel]
            if not len(sel):
                frac = min(1.0, frac * 2)
                continue
            Vn = V.copy(); Vn[fa] = newp[sel]; Vn[fb] = newp[sel]
            remap = np.arange(n); remap[fb] = fa
            Fn = remap[F]
            degen = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
        if os.environ.get("MF_QDBG"): print("pass", len(F), len(take), len(sel), int(flip.sum()), frac)
        V = Vn; Q[fa] = Q[fa] + Q[fb]; alive[fb] = False
        F = Fn[~degen]
    used, inv = np.unique(F, return_inverse=True)
    return V[used], inv.reshape(-1, 3)


# ---------------------------------------------------------------- UV layout
def _layout(V, F, log, prio=None, boost=3.0, size=1024):
    """prio: triangles that get more picture (the face): laid out as if `boost` times larger"""
    try:
        import xatlas
        po = xatlas.PackOptions(); po.padding = 4; po.resolution = int(size); po.bilinear = True
        atlas = xatlas.Atlas()
        parts = []
        if prio is not None and prio.any() and (~prio).any():
            # two meshes in one atlas: the face part scaled up so it gets boost^2 times the texels
            for sel, sc in ((prio, boost), (~prio, 1.0)):
                u, i = np.unique(F[sel], return_inverse=True)
                atlas.add_mesh((V[u] * sc).astype(np.float32), i.reshape(-1, 3).astype(np.uint32))
                parts.append(u)
        else:
            u = np.arange(len(V)); atlas.add_mesh(V.astype(np.float32), F.astype(np.uint32)); parts.append(u)
        atlas.generate(pack_options=po)
        Vs, Fs, UVs = [], [], []; off = 0
        for k, u in enumerate(parts):
            vm, fi, uv = atlas[k]
            Vs.append(V[u][vm]); Fs.append(fi.astype(np.int64) + off); UVs.append(uv.astype(np.float64)); off += len(vm)
        log(f"ゲーム用: 展開図を作りました(xatlas{'、顔は ' + str(int(boost)) + ' 倍の細かさ' if len(parts) > 1 else ''})")
        return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs), None
    except Exception as ex:
        if not isinstance(ex, ImportError):
            log(f"(xatlas の展開図はスキップ: {ex})")
    # fallback: every triangle in its own cell of a grid (two per cell); the face first, in its own
    # block taking a larger share of the picture
    if prio is not None and prio.any() and (~prio).any():
        Va, Fa, UVa, _ = _layout(V, F[prio], lambda t: None)
        Vb, Fb, UVb, _ = _layout(V, F[~prio], lambda t: None)
        share = min(0.5, max(0.2, boost * boost * prio.sum() / (boost * boost * prio.sum() + (~prio).sum())))
        sa = np.sqrt(share)
        UVa = UVa * sa                                     # face block: bottom-left square
        UVb2 = UVb.copy(); UVb2[:, 0] = sa + UVb[:, 0] * (1 - sa)   # the rest: the strip to its right ...
        # (... is narrow: put half of the rest above the face block instead)
        top = (np.arange(len(Fb)) % 2 == 1)
        UVb2 = UVb2.reshape(-1, 3, 2)
        alt = UVb.reshape(-1, 3, 2).copy(); alt[..., 0] = alt[..., 0] * sa; alt[..., 1] = sa + alt[..., 1] * (1 - sa)
        UVb2[top] = alt[top]
        log("ゲーム用: 展開図を作りました(簡易版。install.bat を実行すると、より綺麗な展開図になります)")
        return np.concatenate([Va, Vb]), np.concatenate([Fa, Fb + len(Va)]), np.concatenate([UVa, UVb2.reshape(-1, 2)]), None
    n = len(F); g = int(np.ceil(np.sqrt((n + 1) / 2)))
    pad = 0.12
    Vn = V[F.reshape(-1)]; Fn = np.arange(3 * n).reshape(n, 3)
    cell = np.arange(n) // 2; half = np.arange(n) % 2
    cx = (cell % g).astype(float); cy = (cell // g).astype(float)
    a, b = pad, 1 - pad
    UV = np.zeros((n, 3, 2))
    UV[half == 0] = np.array([[a, a], [b - 0.08, a], [a, b - 0.08]])
    UV[half == 1] = np.array([[b, b], [a + 0.08, b], [b, a + 0.08]])
    UV[..., 0] = (UV[..., 0] + cx[:, None]) / g; UV[..., 1] = (UV[..., 1] + cy[:, None]) / g
    log("ゲーム用: 展開図を作りました(簡易版。install.bat を実行すると、より綺麗な展開図になります)")
    return Vn, Fn, UV.reshape(-1, 2), F.reshape(-1)


# ---------------------------------------------------------------- bake
def _closest_on_tris(X, A, B, C):
    """closest points on triangles (A,B,C) to X, all (n,3): returns point and barycentric (n,3)"""
    ab = B - A; ac = C - A; ap = X - A
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = X - B; d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = X - C; d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    n = len(X); bary = np.zeros((n, 3))
    den = va + vb + vc; den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = vb / den; w = vc / den
    bary[:] = np.stack([1 - v - w, v, w], 1)
    # regions outside the face
    m = (d1 <= 0) & (d2 <= 0); bary[m] = [1, 0, 0]
    m2 = (d3 >= 0) & (d4 <= d3); bary[m2] = [0, 1, 0]
    m3 = (d6 >= 0) & (d5 <= d6); bary[m3] = [0, 0, 1]
    e = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~(m | m2 | m3)
    t = d1 / np.where(np.abs(d1 - d3) < 1e-20, 1e-20, d1 - d3); bary[e] = np.stack([1 - t, t, 0 * t], 1)[e]
    e2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~(m | m2 | m3 | e)
    t = d2 / np.where(np.abs(d2 - d6) < 1e-20, 1e-20, d2 - d6); bary[e2] = np.stack([1 - t, 0 * t, t], 1)[e2]
    e3 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~(m | m2 | m3 | e | e2)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-20, 1e-20, (d4 - d3) + (d5 - d6))
    bary[e3] = np.stack([0 * t, 1 - t, t], 1)[e3]
    Pt = bary[:, :1] * A + bary[:, 1:2] * B + bary[:, 2:] * C
    return Pt, bary


def _bake(model, V, F, UV, size, log):
    """each texel of the new picture: the nearest point on the detailed model, its own picture there (at its full
    resolution - the drawn face is sharp)"""
    tex = texproj.textures(model)
    TA, TB, TC, TU, TP, TBIAS = [], [], [], [], [], []
    for k, p in enumerate(model.prims):
        f = p.idx.reshape(-1, 3)
        if not len(f):
            continue
        TA.append(p.pos[f[:, 0]].astype(np.float64)); TB.append(p.pos[f[:, 1]].astype(np.float64)); TC.append(p.pos[f[:, 2]].astype(np.float64))
        TU.append(p.uv[f].astype(np.float64) if p.uv is not None else np.zeros((len(f), 3, 2)))
        TP.append(np.full(len(f), k))
        nm = (model.materials[p.material].get("name") or "") if p.material is not None else ""
        TBIAS.append(np.full(len(f), 1.0 if nm == "mf_face" else 0.0))     # (the drawn face lies on the head)
    A = np.concatenate(TA); B = np.concatenate(TB); C = np.concatenate(TC)
    U = np.concatenate(TU); PI = np.concatenate(TP); BIAS = np.concatenate(TBIAS)
    cen = (A + B + C) / 3
    nrm = np.cross(B - A, C - A); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    tree = cKDTree(cen)
    didx = np.where(BIAS > 0)[0]
    dtree = cKDTree(cen[didx]) if len(didx) >= 4 else None
    edge = np.median(np.linalg.norm(B - A, axis=1))
    p = glb.Prim(); p.pos = V.astype(np.float32); p.uv = UV.astype(np.float32); p.idx = F.reshape(-1).astype(np.uint32)
    t = texproj._texels(p, size, size)
    if t is None:
        return None
    ty, tx, tri, bary = t
    X = np.einsum("ki,kij->kj", bary, V[F[tri]])
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    nX = fn[tri]
    T = np.zeros((size, size, 3), np.float32); have = np.zeros((size, size), bool)
    K = 24
    # (the light mesh lies a little off the detailed one; where layers lie close together - the drawn face on
    #  the head, hair on the cheek - the outermost one within reach is what is seen)
    ledge = np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1))
    tol = float(os.environ.get('MF_GTOL', '0.5')) * ledge
    for s0 in range(0, len(X), 200000):
        x = X[s0:s0 + 200000]; nx = nX[s0:s0 + 200000]
        _, cand = tree.query(x, k=K)
        if dtree is not None:
            # (the drawn face is a few big triangles over a dense head: its own nearest ones are looked at too)
            _, cd = dtree.query(x, k=4)
            cand = np.concatenate([cand, didx[cd]], 1)
        KK = cand.shape[1]
        D = np.zeros((len(x), KK)); Hh = np.zeros((len(x), KK)); BR = np.zeros((len(x), KK, 3))
        for k in range(KK):
            c = cand[:, k]
            Pt, br = _closest_on_tris(x, A[c], B[c], C[c])
            D[:, k] = np.linalg.norm(Pt - x, axis=1)
            agree = np.einsum("ij,ij->i", nrm[c], nx)
            # nearest wins; the drawn face wins over the head under it when it is nearly as near; faces turned
            # away from the light mesh's side lose
            Hh[:, k] = D[:, k] - BIAS[c] * tol + (agree < -0.2) * 10.0
            BR[:, k] = br
        pick = np.argmin(Hh, 1)
        rr = np.arange(len(x))
        bt = cand[rr, pick]; bb = BR[rr, pick]
        uv = np.einsum("ki,kij->kj", bb, U[bt])
        col = np.zeros((len(x), 3))
        for k in np.unique(PI[bt]):
            m = PI[bt] == k
            s_ = texproj._image_of(model, model.prims[k])
            if s_ is None:
                pr = model.prims[k]
                bc = (model.materials[pr.material].get("pbrMetallicRoughness") or {}).get("baseColorFactor", [0.8] * 4) if pr.material is not None else [0.8] * 4
                col[m] = np.asarray(bc[:3]) ** (1 / 2.2); continue
            Tm = tex[s_]; h, w = Tm.shape[:2]
            fx = np.clip((uv[m, 0] % 1) * w - 0.5, 0, w - 1.001); fy = np.clip((uv[m, 1] % 1) * h - 0.5, 0, h - 1.001)
            x0 = fx.astype(int); y0 = fy.astype(int); ax = (fx - x0)[:, None]; ay = (fy - y0)[:, None]
            col[m] = (Tm[y0, x0] * (1 - ax) * (1 - ay) + Tm[y0, x0 + 1] * ax * (1 - ay) + Tm[y0 + 1, x0] * (1 - ax) * ay
                      + Tm[y0 + 1, x0 + 1] * ax * ay)[:, :3]
        T[ty[s0:s0 + 200000], tx[s0:s0 + 200000]] = col; have[ty[s0:s0 + 200000], tx[s0:s0 + 200000]] = True
    # padding round each island, so filtering never reaches the empty space between them
    if have.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
        T = T[iy, ix]; T[dist > 12] = T[have].mean(0)
    log(f"ゲーム用: 色を {size}x{size} の画像1枚に写しました")
    return np.clip(T, 0, 1)


# ---------------------------------------------------------------- weights
def _carry_weights(Pall, J, W, Vlow, nj):
    if J is None:
        return None
    tree = cKDTree(Pall)
    d, idx = tree.query(Vlow, k=6)
    acc = np.zeros((len(Vlow), nj))
    wd = 1.0 / (d + 1e-5)
    for k in range(idx.shape[1]):
        jj = J[idx[:, k]]; ww = W[idx[:, k]] * wd[:, k:k + 1]
        for c in range(4):
            np.add.at(acc, (np.arange(len(Vlow)), jj[:, c]), ww[:, c])
    top = np.argsort(-acc, 1)[:, :4]
    tw = np.take_along_axis(acc, top, 1)
    tw /= tw.sum(1, keepdims=True) + 1e-12
    return top.astype(np.uint16), tw.astype(np.float32)


def ramp_png():
    """the light-to-shadow steps a toon shader reads (256x1): lit, one soft step, shadow"""
    x = np.linspace(0, 1, 256)
    v = np.where(x > 0.55, 1.0, np.where(x > 0.45, 0.75 + 0.25 * (x - 0.45) / 0.1, 0.75))
    im = (np.stack([v, v * 0.97, v * 0.98], 1)[None] * 255).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(im).save(b, "PNG"); return b.getvalue()


UNITY_SHADER = r'''// MonsterForge toon shader (Unity built-in pipeline): one colour texture + light ramp + outline
Shader "MonsterForge/Toon" {
  Properties {
    _MainTex ("Colour", 2D) = "white" {}
    _RampTex ("Ramp", 2D) = "white" {}
    _OutlineColor ("Outline colour", Color) = (0.15,0.1,0.1,1)
    _OutlineWidth ("Outline width", Range(0,0.01)) = 0.002
  }
  SubShader {
    Tags { "RenderType"="Opaque" }
    Pass {
      Tags { "LightMode"="ForwardBase" }
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #include "UnityCG.cginc"
      sampler2D _MainTex; sampler2D _RampTex;
      struct v2f { float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float3 n:TEXCOORD1; };
      v2f vert(appdata_base v){ v2f o; o.pos=UnityObjectToClipPos(v.vertex); o.uv=v.texcoord; o.n=UnityObjectToWorldNormal(v.normal); return o; }
      fixed4 frag(v2f i):SV_Target{
        float l = dot(normalize(i.n), normalize(_WorldSpaceLightPos0.xyz))*0.5+0.5;
        return tex2D(_MainTex,i.uv) * tex2D(_RampTex,float2(l,0.5));
      }
      ENDCG
    }
    Pass {
      Cull Front
      CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #include "UnityCG.cginc"
      float _OutlineWidth; fixed4 _OutlineColor;
      float4 vert(appdata_base v):SV_POSITION{ return UnityObjectToClipPos(v.vertex + v.normal*_OutlineWidth); }
      fixed4 frag():SV_Target{ return _OutlineColor; }
      ENDCG
    }
  }
}
'''


def _head(skel):
    hb = [b for b in (skel or []) if b["name"] == "Head"]
    if not hb:
        return None
    h0 = np.asarray(hb[0]["head"], float); h1 = np.asarray(hb[0]["tail"], float)
    # (the head bone runs from the skull's base - about eye height - to the crown: the face sits around its foot)
    L = np.linalg.norm(h1 - h0)
    return h0 + 0.1 * (h1 - h0), 0.6 * L


def make(model, skel, weights, clips, out_dir, target=10000, tex_size=1024, log=print):
    """writes out_dir/game.glb (+ ramp.png, MonsterForgeToon.shader); returns the glb path"""
    Pw, Fw, Pall, J, W = _merge(model, weights)
    hd = _head(skel)
    vw = None
    if hd is not None:
        hc, hr = hd
        # the face keeps its shape: its points count many times over in the reduction
        dd = np.linalg.norm(Pw - hc, axis=1)
        vw = 1 + float(os.environ.get("MF_FACEW", "30")) * np.clip((1.2 * hr - dd) / (0.3 * hr), 0, 1) * (Pw[:, 2] > hc[2] - 0.2 * hr)
    V, F = _reduce(Pw, Fw, target, log, vweight=vw)
    prio = None
    try:
        if hd is not None:
            hc, hr = hd
            c = V[F].mean(1)
            fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            prio = (np.linalg.norm(c - hc, axis=1) < 1.0 * hr) & (c[:, 2] > hc[2] - 0.1 * hr) & (fn[:, 2] > 0.2)
    except Exception:
        prio = None
    Vu, Fu, UV, vmap = _layout(V, F, log, prio=prio, size=tex_size)
    T = _bake(model, Vu, Fu, UV, tex_size, log)
    if T is None:
        raise RuntimeError("色の写し込みに失敗しました")
    wts = _carry_weights(Pall, J, W, Vu, len(skel)) if skel is not None else None
    g = glb.Model()
    p = glb.Prim(); p.pos = Vu.astype(np.float32); p.uv = UV.astype(np.float32)
    p.idx = Fu.reshape(-1).astype(np.uint32)
    # smooth normals from the light mesh itself, shared across UV seams (no hard edges at the seams)
    q = np.round(Vu / 1e-5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.reshape(-1)
    fn = np.cross(Vu[Fu[:, 1]] - Vu[Fu[:, 0]], Vu[Fu[:, 2]] - Vu[Fu[:, 0]])
    Nk = np.zeros((inv.max() + 1, 3))
    for c in range(3):
        np.add.at(Nk, inv[Fu[:, c]], fn)
    Nk /= np.linalg.norm(Nk, axis=1, keepdims=True) + 1e-12
    p.nrm = Nk[inv].astype(np.float32); p.material = 0
    b = io.BytesIO(); Image.fromarray((T * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
    g.image_bytes = [b.getvalue()]; g.images = [{"mimeType": "image/png"}]
    g.samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    g.textures = [{"source": 0, "sampler": 0}]
    g.materials = [{"name": "body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                            "roughnessFactor": 0.9}}]
    g.prims = [p]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "game.glb")
    glb.write_glb(path, g, skel, [wts] if wts is not None else None, clips)
    open(os.path.join(out_dir, "ramp.png"), "wb").write(ramp_png())
    open(os.path.join(out_dir, "MonsterForgeToon.shader"), "w", encoding="utf-8").write(UNITY_SHADER)
    Image.fromarray((T * 255 + 0.5).astype(np.uint8)).save(os.path.join(out_dir, "game_tex.png"))
    log(f"ゲーム用モデルを書き出しました: {len(Fu)} 三角形、画像 {tex_size}x{tex_size} 1枚、"
        f"{os.path.getsize(path) / 1e6:.1f}MB")
    return path

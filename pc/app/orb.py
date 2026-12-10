"""Held orbs / balls: the generator makes them lumpy and bakes blotchy fake reflections into the texture.
Find a big sphere next to a hand, cut it out and put a clean sphere with a smooth glossy material in its place."""
import numpy as np

from . import glb
from .legs import _ellipsoid, _srgb_to_linear


def _fit_sphere(X):  # (kept for tests)
    A = np.c_[2 * X, np.ones(len(X))]; b = (X * X).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]; r = np.sqrt(max(sol[3] + c @ c, 1e-12))
    return c, r


def _area(model):
    t = 0.0
    for p in model.prims:
        F = p.idx.reshape(-1, 3); a, b, c = p.pos[F[:, 0]], p.pos[F[:, 1]], p.pos[F[:, 2]]
        t += np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    return t


def find_sphere(X, N, H, dens):
    """Hough vote: every surface sample votes for the centre one radius behind it; a real ball is covered all
    round (coverage ~1), a chest or a cheek only on one side"""
    best = None
    for r in np.arange(0.03, 0.1, 0.004) * H:
        k = np.floor((X - N * r) / (0.012 * H)).astype(int)
        u, cnt = np.unique(k, axis=0, return_counts=True)
        for i in np.argsort(-cnt)[:4]:
            c = (u[i] + 0.5) * 0.012 * H
            for _ in range(2):
                inl = np.abs(np.linalg.norm(X - c, axis=1) - r) < 0.008 * H
                if inl.sum() < 10:
                    break
                c = (X[inl] - N[inl] * r).mean(0)
            ok = (np.abs(np.linalg.norm(X - c, axis=1) - r) < 0.008 * H) & (np.einsum("ij,ij->i", N, X - c) / r > 0.8)
            cov = ok.sum() / (4 * np.pi * r * r * dens)
            if best is None or cov > best[0]:
                best = (cov, c, r)
    return best


def replace_orbs(model, markers, samples, log=print):
    """samples: (points, normals, srgb colours) on the surface, area-uniform"""
    M = {k: np.asarray(v, float) for k, v in markers.items()}
    allP = model.all_pos; H = allP[:, 1].max() - allP[:, 1].min()
    Pc, Nc, Cc = samples
    dens = len(Pc) / max(_area(model), 1e-9)
    tol = 0.006 * H
    done = []
    for side in ("L", "R"):
        if "hand_" + side not in M:
            continue
        h = M["hand_" + side]
        sel = np.linalg.norm(Pc - h, axis=1) < 0.18 * H
        if sel.sum() < 300:
            continue
        cov, c, r = find_sphere(Pc[sel], Nc[sel], H, dens)
        if cov < 0.7 or np.linalg.norm(c - h) > r + 0.08 * H or any(np.linalg.norm(c - c2) < r for c2, _ in done):
            continue
        done.append((c, r))
        # cut out the old orb surface
        removed = 0
        for p in model.prims:
            F = p.idx.reshape(-1, 3)
            if len(F) == 0:
                continue
            fc = p.pos[F].mean(1); dd = np.linalg.norm(fc - c, axis=1)
            kill = dd < r + 2.5 * tol
            # keep the fingers wrapped round it: only faces whose normal points away from the centre and that
            # sit on the sphere, or anything inside it
            fn = np.cross(p.pos[F[:, 1]] - p.pos[F[:, 0]], p.pos[F[:, 2]] - p.pos[F[:, 0]])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            on = np.abs(dd - r) < 2.5 * tol
            kill &= ~on | (np.einsum("ij,ij->i", fn, (fc - c) / np.maximum(dd, 1e-9)[:, None]) > 0.6)
            kill &= (dd < r - 2.5 * tol) | on
            if kill.any():
                p.idx = F[~kill].reshape(-1).astype(np.uint32); removed += int(kill.sum())
        col = np.array([0.3, 0.6, 0.9])
        if True:
            near = np.abs(np.linalg.norm(Pc - c, axis=1) - r) < 2 * tol
            if near.sum() > 30:
                C = Cc[near]; lum = C @ [0.3, 0.59, 0.11]
                sat = C.max(1) - C.min(1)
                keep = (lum < np.percentile(lum, 85)) & (lum > np.percentile(lum, 10))   # drop baked highlights / dark specks
                col = np.median(C[keep] if keep.sum() > 10 else C, axis=0)
        lin = _srgb_to_linear(np.clip(col, 0, 1))
        model.materials.append({"name": "mf_orb", "pbrMetallicRoughness": {
            "baseColorFactor": [*map(float, lin), 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.12}})
        V, N, F = _ellipsoid(c, np.eye(3), [r * 1.005] * 3, nu=48, nv=28)
        pr = glb.Prim(); pr.pos = V; pr.nrm = N; pr.idx = F.reshape(-1).astype(np.uint32)
        pr.material = len(model.materials) - 1
        model.prims.append(pr)
        log(f"手に持った玉をきれいな球に置き換えました(半径 {r / H * 100:.1f}%H、{removed} 面を置換)")
    return model


def detect_in_mesh(P, F, markers, n=300000, seed=0):
    """spheres held near the hands, straight from triangles (used before the joints are final)"""
    M = {k: np.asarray(v, float) for k, v in markers.items()}
    H = P[:, 1].max() - P[:, 1].min()
    rng = np.random.default_rng(seed)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, c - a); area = np.linalg.norm(cr, axis=1) * 0.5
    if area.sum() <= 0:
        return []
    t = rng.choice(len(F), size=n, p=area / area.sum())
    u = rng.random(n); v = rng.random(n); f = u + v > 1; u[f] = 1 - u[f]; v[f] = 1 - v[f]
    X = a[t] + (b[t] - a[t]) * u[:, None] + (c[t] - a[t]) * v[:, None]
    N = cr[t] / (np.linalg.norm(cr[t], axis=1, keepdims=True) + 1e-12)
    dens = n / area.sum(); out = []
    for side in ("L", "R"):
        if "hand_" + side not in M:
            continue
        h = M["hand_" + side]
        sel = np.linalg.norm(X - h, axis=1) < 0.18 * H
        if sel.sum() < 300:
            continue
        cov, cc, r = find_sphere(X[sel], N[sel], H, dens)
        if cov >= 0.7 and np.linalg.norm(cc - h) < r + 0.08 * H and not any(np.linalg.norm(cc - c2) < r for c2, _ in out):
            out.append((cc, r))
    return out

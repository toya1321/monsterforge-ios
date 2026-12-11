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


def replace_orbs(model, markers, samples, log=print, pic_path=None, skin=None):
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
        model._held = getattr(model, "_held", set()) | {"hand_" + side}
        # round it off in place: the ball's own surface (on the sphere, facing out) is pulled onto the sphere.
        # Nothing is cut out - fingers wrapped round it and its painted colours stay as generated.
        moved = 0
        for p in model.prims:
            d = p.pos - c; dl = np.linalg.norm(d, axis=1); u = d / np.maximum(dl, 1e-9)[:, None]
            on = np.abs(dl - r) < 1.5 * tol
            if p.nrm is not None:
                on &= np.einsum("ij,ij->i", p.nrm, u) > 0.7
            if on.any():
                p.pos = p.pos.copy(); p.pos[on] = c + u[on] * r
                if p.nrm is not None:
                    p.nrm = p.nrm.copy(); p.nrm[on] = u[on]
                moved += int(on.sum())
        log(f"手に持った玉の形を整えました(半径 {r / H * 100:.1f}%H、{moved} 点)")
        if pic_path:
            from . import texproj
            try:
                def on_ball(X, fn, c=c, r=r):
                    d = X - c; dl = np.linalg.norm(d, axis=1)
                    return (np.abs(dl - r) < 0.006 * H) & (np.einsum("ij,ij->i", fn, d / np.maximum(dl, 1e-9)[:, None]) > 0.75)
                texproj.part_colour_transfer(model, on_ball, pic_path, log=log, name="手に持った玉", circle=(c, r), avoid_srgb=skin)
            except Exception as ex:
                log(f"(玉の色合わせはスキップ: {ex})")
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

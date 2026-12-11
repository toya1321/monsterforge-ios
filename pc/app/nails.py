"""Nails for the rebuilt hands and feet: a thin rounded plate on the back of each fingertip / toe tip,
a little lighter and pinker than the skin."""
import numpy as np

from . import glb
from .legs import _ellipsoid, _srgb_to_linear


def nail_colour(skin_srgb):
    s = np.asarray(skin_srgb, float)
    return np.clip(s * 0.55 + np.array([1.0, 0.86, 0.86]) * 0.45, 0, 1)


def add_nails(model, nails, skin_srgb):
    """nails: [(tip, toward_root unit, back-of-finger unit, length, width, thickness)]"""
    if not nails:
        return 0
    lin = [float(c) for c in _srgb_to_linear(nail_colour(skin_srgb))]
    mi = next((i for i, m in enumerate(model.materials) if m.get("name") == "nails"), None)
    if mi is None:
        model.materials.append({"name": "nails", "pbrMetallicRoughness": {"baseColorFactor": [*lin, 1.0],
                                                                           "metallicFactor": 0.0, "roughnessFactor": 0.35}})
        mi = len(model.materials) - 1
    Vs, Ns, Fs = [], [], []; off = 0
    for tip, back, up, ln, wd, th in nails:
        back = back / (np.linalg.norm(back) + 1e-12)
        up = up - back * (up @ back); up = up / (np.linalg.norm(up) + 1e-12)
        side = np.cross(back, up)
        c = tip + back * ln * 0.55
        V, N, F = _ellipsoid(c, [back, side, up], [ln * 0.5, wd * 0.5, th], nu=16, nv=9)
        Vs.append(V); Ns.append(N); Fs.append(F + off); off += len(V)
    pr = glb.Prim(); pr.pos = np.concatenate(Vs).astype(np.float32); pr.nrm = np.concatenate(Ns).astype(np.float32)
    pr.idx = np.concatenate(Fs).reshape(-1).astype(np.uint32); pr.material = mi
    model.prims.append(pr)
    return len(nails)

"""Hand and foot templates of an anime game model (VRoid sample by pixiv Inc., VRM Public License 1.0:
modification and redistribution allowed). Each template: vertices, faces, bone weights, UVs and its painted
skin texture (knuckles, nails, toe lines), recoloured to the character's skin."""
import io
import os
import numpy as np
from PIL import Image

from . import glb

_CACHE = {}


def load(name):
    if name not in _CACHE:
        d = np.load(os.path.join(os.path.dirname(__file__), "assets", f"{name}_template.npz"))
        _CACHE[name] = {k: d[k] for k in d.files}
    return _CACHE[name]


def tinted_texture(T, skin_srgb, cloth_srgb=None):
    """the template's skin texture moved to the character's skin colour (its painted lines and shading kept)"""
    im = np.asarray(Image.open(io.BytesIO(T["TEX"].tobytes())).convert("RGB")).astype(np.float32) / 255
    h, w = im.shape[:2]
    uv = T["UV"]
    ij = (np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1))
    # (the texture's broad skin tone - its darker painted lines left out - becomes the character's skin, so the
    #  template sits seamlessly next to plain skin-coloured parts)
    px = im[ij]; lum = px.mean(1)
    ref = px[lum >= np.percentile(lum, 30)].mean(0)
    out = np.clip(im * (np.asarray(skin_srgb, float) / np.maximum(ref, 1e-3)), 0, 1)
    if cloth_srgb is not None:
        # the template's painted underwear (black) takes the colour of the character's own clothes
        lum = im.mean(2)
        a = np.clip((0.35 - lum) / 0.2, 0, 1)[..., None]
        cl = np.asarray(cloth_srgb, float)
        shade = cl * (0.9 + 0.25 * np.clip(lum / 0.15, 0, 1))[..., None]
        out = out * (1 - a) + np.clip(shade, 0, 1) * a
    b = io.BytesIO(); Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def material(model, name, T, skin_srgb, cloth_srgb=None):
    """one textured material per template kind (shared by both sides)"""
    for i, m in enumerate(model.materials):
        if m.get("name") == name:
            return i
    model.image_bytes.append(tinted_texture(T, skin_srgb, cloth_srgb)); model.images.append({"mimeType": "image/png"})
    tex = {"source": len(model.images) - 1}
    if model.samplers:
        tex["sampler"] = 0
    model.textures.append(tex)
    model.materials.append({"name": name, "doubleSided": True,
                            "pbrMetallicRoughness": {"baseColorTexture": {"index": len(model.textures) - 1},
                                                     "metallicFactor": 0.0, "roughnessFactor": 0.75}})
    return len(model.materials) - 1


def add_prim(model, V, F, UV, mi):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    pr = glb.Prim(); pr.pos = V.astype(np.float32); pr.nrm = N.astype(np.float32)
    pr.uv = UV.astype(np.float32); pr.idx = F.reshape(-1).astype(np.uint32); pr.material = mi
    model.prims.append(pr)
    return pr


def skin_pose(V, W, heads, newheads, R):
    """linear blend skinning: bone b moves points by R[b] about its head, then to its new head"""
    out = np.zeros_like(V)
    for b in range(W.shape[1]):
        w = W[:, b]
        if not w.any():
            continue
        out += w[:, None] * ((V - heads[b]) @ R[b].T + newheads[b])
    return out

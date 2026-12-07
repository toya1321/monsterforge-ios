"""Independent GLB validator (does not import the writer). Checks the things that break
imports in Godot/Blender: chunk layout, accessor ranges, joint indices, weight sums,
inverse bind matrices vs. node hierarchy, quaternion norms, keyframe times, texture PNGs."""
import json
import struct
import sys
import numpy as np

CT = {5126: ("f", 4, np.float32), 5125: ("I", 4, np.uint32), 5123: ("H", 2, np.uint16),
      5121: ("B", 1, np.uint8)}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load(path):
    b = open(path, "rb").read()
    magic, ver, total = struct.unpack("<III", b[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(b), "bad header"
    jl, jt = struct.unpack("<II", b[12:20])
    assert jt == 0x4E4F534A
    js = json.loads(b[20:20 + jl])
    o = 20 + jl
    bl, bt = struct.unpack("<II", b[o:o + 8])
    assert bt == 0x004E4942
    return js, b[o + 8:o + 8 + bl]


def acc(js, binb, i):
    a = js["accessors"][i]
    v = js["bufferViews"][a["bufferView"]]
    _, size, dt = CT[a["componentType"]]
    n = NC[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    assert off % size == 0, "misaligned accessor"
    assert off + a["count"] * n * size <= v.get("byteOffset", 0) + v["byteLength"], "accessor overflow"
    return np.frombuffer(binb, dt, a["count"] * n, off).reshape(a["count"], n)


def verify(path):
    js, binb = load(path)
    errs = []
    prim = js["meshes"][0]["primitives"][0]
    P = acc(js, binb, prim["attributes"]["POSITION"])
    a = js["accessors"][prim["attributes"]["POSITION"]]
    if not (np.allclose(P.min(0), a["min"], atol=1e-5) and np.allclose(P.max(0), a["max"], atol=1e-5)):
        errs.append("POSITION min/max mismatch")
    N = acc(js, binb, prim["attributes"]["NORMAL"])
    if np.abs(np.linalg.norm(N, axis=1) - 1).max() > 1e-3:
        errs.append("non-unit normals")
    UV = acc(js, binb, prim["attributes"]["TEXCOORD_0"])
    if UV.min() < 0 or UV.max() > 1:
        errs.append("UV out of range")
    J = acc(js, binb, prim["attributes"]["JOINTS_0"]).astype(int)
    W = acc(js, binb, prim["attributes"]["WEIGHTS_0"])
    nj = len(js["skins"][0]["joints"])
    if J.max() >= nj:
        errs.append("joint index out of range")
    if np.abs(W.sum(1) - 1).max() > 2e-3:
        errs.append(f"weights not normalized (max err {np.abs(W.sum(1) - 1).max():.4f})")
    I = acc(js, binb, prim["indices"]).ravel()
    if I.max() >= len(P) or len(I) % 3:
        errs.append("bad indices")
    # bind pose: global(joint) @ IBM == identity
    nodes = js["nodes"]
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def glob(i):
        M = np.eye(4)
        M[:3, 3] = nodes[i].get("translation", [0, 0, 0])
        return glob(parent[i]) @ M if i in parent else M
    IBM = acc(js, binb, js["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    worst = max(np.abs(glob(j) @ IBM[k] - np.eye(4)).max() for k, j in enumerate(js["skins"][0]["joints"]))
    if worst > 1e-4:
        errs.append(f"inverse bind matrices inconsistent ({worst:.2e})")
    # watertight: after welding split (texture-seam) vertices, no boundary edges may remain
    key = np.round(P.astype(np.float64), 6)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    Fw = inv.ravel()[I.reshape(-1, 3)]
    ew = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
    _, cw = np.unique(ew, axis=0, return_counts=True)
    if (cw == 1).sum():
        errs.append(f"mesh has holes ({int((cw == 1).sum())} boundary edges)")
    # flipped faces: face winding must agree with the stored vertex normals
    Pf = P.astype(np.float64)
    Ii = I.reshape(-1, 3)
    fn = np.cross(Pf[Ii[:, 1]] - Pf[Ii[:, 0]], Pf[Ii[:, 2]] - Pf[Ii[:, 0]])
    vn = N[Ii].astype(np.float64).sum(1)
    area = np.linalg.norm(fn, axis=1)
    flipped = int(((fn * vn).sum(1) < 0)[area > 1e-10].sum())
    if flipped > 0:
        errs.append(f"{flipped} flipped faces (render as see-through specks)")
    # images are valid PNGs
    for im in js["images"]:
        v = js["bufferViews"][im["bufferView"]]
        if binb[v["byteOffset"]:v["byteOffset"] + 8] != b"\x89PNG\r\n\x1a\n":
            errs.append("image is not PNG")
    # animations
    names = []
    keys = 0
    for an in js.get("animations", []):
        names.append(an["name"])
        for ch in an["channels"]:
            s = an["samplers"][ch["sampler"]]
            t = acc(js, binb, s["input"]).ravel()
            vals = acc(js, binb, s["output"])
            keys += len(t)
            if len(t) != len(vals):
                errs.append(f"{an['name']}: key count mismatch")
            if np.any(np.diff(t) <= 0):
                errs.append(f"{an['name']}: times not increasing")
            if ch["target"]["path"] == "rotation" and np.abs(np.linalg.norm(vals, axis=1) - 1).max() > 1e-3:
                errs.append(f"{an['name']}: non-unit quaternion")
            if not np.all(np.isfinite(vals)):
                errs.append(f"{an['name']}: NaN")
    return {"file": path.split("/")[-1], "verts": len(P), "tris": len(I) // 3, "joints": nj,
            "materials": len(js["materials"]), "animations": len(names), "keyframes": keys,
            "has_spec": "monsterforge_spec" in js["scenes"][0].get("extras", {}), "errors": errs}


if __name__ == "__main__":
    ok = True
    for p in sys.argv[1:]:
        r = verify(p)
        ok &= not r["errors"]
        print(json.dumps(r, ensure_ascii=False))
    sys.exit(0 if ok else 1)

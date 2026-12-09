"""Minimal glTF binary (.glb) reader and writer (numpy only).

read_glb(path) -> Model: every mesh primitive of the scene with node transforms baked in, plus the
materials / textures / images copied as they were (so the PBR textures from the generator survive).
write_glb(path, model, skeleton, weights, clips) writes one skinned mesh with animations.
"""
import json, struct
import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=float).reshape(4, 4).T
    M = np.eye(4)
    R = _q2m(n.get("rotation", [0, 0, 0, 1]))
    S = np.diag(n.get("scale", [1, 1, 1]))
    M[:3, :3] = R @ S
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


class Prim:
    def __init__(self):
        self.pos = None; self.nrm = None; self.uv = None; self.uv1 = None; self.tan = None; self.col = None
        self.idx = None; self.material = None


class Model:
    def __init__(self):
        self.prims = []
        self.materials = []; self.textures = []; self.samplers = []; self.images = []  # json (image bufferView -> bytes)
        self.image_bytes = []

    @property
    def all_pos(self):
        return np.concatenate([p.pos for p in self.prims])

    def transform(self, M3, t=np.zeros(3), scale=1.0):
        """p' = scale * (M3 @ p) + t (M3 a rotation)"""
        flip = np.linalg.det(M3) < 0
        for p in self.prims:
            p.pos = (p.pos @ M3.T) * scale + t
            if p.nrm is not None:
                p.nrm = p.nrm @ M3.T
            if p.tan is not None:
                p.tan[:, :3] = p.tan[:, :3] @ M3.T
                if flip:
                    p.tan[:, 3] *= -1
            if flip:
                p.idx = p.idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy()


def _parse(data):
    assert data[:4] == b"glTF", "GLBファイルではありません"
    off = 12; js = None; bin_ = b""
    while off < len(data):
        ln, typ = struct.unpack("<II", data[off:off + 8]); chunk = data[off + 8:off + 8 + ln]
        if typ == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif typ == 0x004E4942:
            bin_ = chunk
        off += 8 + ln
    return js, bin_


def read_glb(path):
    data = open(path, "rb").read()
    js, b = _parse(data)
    for ext in js.get("extensionsRequired", []):
        if ext in ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization"):
            raise RuntimeError(f"圧縮されたGLB({ext})には未対応です")

    def view(i):
        v = js["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return b[o:o + v["byteLength"]], v.get("byteStride")

    def acc(i):
        a = js["accessors"][i]; n = NC[a["type"]]; dt = np.dtype(CT[a["componentType"]])
        if "bufferView" not in a:
            out = np.zeros((a["count"], n), dt)
        else:
            raw, stride = view(a["bufferView"]); o = a.get("byteOffset", 0)
            if stride and stride != n * dt.itemsize:
                out = np.ndarray((a["count"], n), dt, raw, o, (stride, dt.itemsize)).copy()
            else:
                out = np.frombuffer(raw, dt, a["count"] * n, o).reshape(a["count"], n).copy()
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out if n > 1 else out[:, 0]

    m = Model()
    m.materials = js.get("materials", [])
    m.textures = js.get("textures", [])
    m.samplers = js.get("samplers", [])
    for im in js.get("images", []):
        if "bufferView" in im:
            raw, _ = view(im["bufferView"])
            m.image_bytes.append(bytes(raw)); m.images.append({"mimeType": im.get("mimeType", "image/png")})
        else:
            m.image_bytes.append(None); m.images.append({"uri": im.get("uri")})

    nodes = js.get("nodes", [])
    scene = js.get("scenes", [{"nodes": list(range(len(nodes)))}])[js.get("scene", 0)]

    def walk(ni, parent):
        n = nodes[ni]; M = parent @ _node_matrix(n)
        if "mesh" in n:
            for pr in js["meshes"][n["mesh"]]["primitives"]:
                if pr.get("mode", 4) != 4:
                    continue
                at = pr["attributes"]; p = Prim()
                pos = acc(at["POSITION"]).astype(np.float64)
                p.pos = pos @ M[:3, :3].T + M[:3, 3]
                N3 = np.linalg.inv(M[:3, :3]).T
                if "NORMAL" in at:
                    nn = acc(at["NORMAL"]).astype(np.float64) @ N3.T
                    p.nrm = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)
                if "TEXCOORD_0" in at:
                    p.uv = acc(at["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_1" in at:
                    p.uv1 = acc(at["TEXCOORD_1"]).astype(np.float32)
                if "TANGENT" in at:
                    t = acc(at["TANGENT"]).astype(np.float64); t[:, :3] = t[:, :3] @ M[:3, :3].T
                    t[:, :3] /= np.linalg.norm(t[:, :3], axis=1, keepdims=True) + 1e-12
                    p.tan = t
                if "COLOR_0" in at:
                    c = acc(at["COLOR_0"]).astype(np.float32)
                    if c.shape[1] == 3:
                        c = np.concatenate([c, np.ones((len(c), 1), np.float32)], 1)
                    p.col = c
                p.idx = acc(pr["indices"]).astype(np.uint32) if "indices" in pr else np.arange(len(pos), dtype=np.uint32)
                if np.linalg.det(M[:3, :3]) < 0:
                    p.idx = p.idx.reshape(-1, 3)[:, ::-1].reshape(-1)
                p.material = pr.get("material")
                m.prims.append(p)
        for c in n.get("children", []):
            walk(c, M)

    for r in scene["nodes"]:
        walk(r, np.eye(4))
    if not m.prims:
        raise RuntimeError("GLBにメッシュがありません")
    return m


class _Buf:
    def __init__(self):
        self.data = bytearray(); self.views = []; self.accs = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data += b"\0"
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            v["target"] = target
        self.data += raw; self.views.append(v)
        return len(self.views) - 1

    def acc(self, arr, ctype, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        a = {"bufferView": self.view(arr.tobytes(), target), "componentType": ctype,
             "count": int(arr.shape[0]), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            r = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in r.min(0)]; a["max"] = [float(x) for x in r.max(0)]
        self.accs.append(a)
        return len(self.accs) - 1


def write_glb(path, model, skel=None, weights=None, clips=None, name="monster"):
    """skel: list of dicts {name, parent(index or -1), head(3,)}; weights: list per prim of (J (n,4) u16, W (n,4) f32);
    clips: list of {name, times (T,), rot {bone: (T,4)}, trans {bone: (T,3)}, scale {bone: (T,3)}}"""
    B = _Buf(); js = {"asset": {"version": "2.0", "generator": "MonsterForge PC"}, "scene": 0}
    prims = []
    for k, p in enumerate(model.prims):
        at = {"POSITION": B.acc(p.pos.astype(np.float32), 5126, "VEC3", 34962, minmax=True)}
        if p.nrm is not None:
            at["NORMAL"] = B.acc(p.nrm.astype(np.float32), 5126, "VEC3", 34962)
        if p.tan is not None:
            at["TANGENT"] = B.acc(p.tan.astype(np.float32), 5126, "VEC4", 34962)
        if p.uv is not None:
            at["TEXCOORD_0"] = B.acc(p.uv.astype(np.float32), 5126, "VEC2", 34962)
        if p.uv1 is not None:
            at["TEXCOORD_1"] = B.acc(p.uv1.astype(np.float32), 5126, "VEC2", 34962)
        if p.col is not None:
            at["COLOR_0"] = B.acc(p.col.astype(np.float32), 5126, "VEC4", 34962)
        if weights is not None:
            J, W = weights[k]
            at["JOINTS_0"] = B.acc(J.astype(np.uint16), 5123, "VEC4", 34962)
            at["WEIGHTS_0"] = B.acc(W.astype(np.float32), 5126, "VEC4", 34962)
        idx = p.idx.astype(np.uint32)
        pr = {"attributes": at, "indices": B.acc(idx, 5125, "SCALAR", 34963)}
        if p.material is not None:
            pr["material"] = p.material
        prims.append(pr)
    js["meshes"] = [{"name": name, "primitives": prims}]
    # images / textures / materials copied through
    if model.images:
        imgs = []
        for im, raw in zip(model.images, model.image_bytes):
            if raw is not None:
                imgs.append({"bufferView": B.view(raw), "mimeType": im["mimeType"]})
            else:
                imgs.append(dict(im))
        js["images"] = imgs
    if model.samplers:
        js["samplers"] = model.samplers
    if model.textures:
        js["textures"] = model.textures
    if model.materials:
        js["materials"] = model.materials
    nodes = []
    if skel:
        jn0 = 1  # node 0 = mesh, joints from 1
        nodes.append({"name": name, "mesh": 0, "skin": 0})
        for i, b in enumerate(skel):
            ph = skel[b["parent"]]["head"] if b["parent"] >= 0 else np.zeros(3)
            nd = {"name": b["name"], "translation": [float(x) for x in (b["head"] - ph)]}
            ch = [jn0 + j for j, c in enumerate(skel) if c["parent"] == i]
            if ch:
                nd["children"] = ch
            nodes.append(nd)
        ibm = np.zeros((len(skel), 16), np.float32)
        for i, b in enumerate(skel):
            M = np.eye(4); M[:3, 3] = -b["head"]
            ibm[i] = M.T.reshape(-1)
        roots = [jn0 + i for i, b in enumerate(skel) if b["parent"] < 0]
        js["skins"] = [{"joints": [jn0 + i for i in range(len(skel))], "skeleton": roots[0],
                        "inverseBindMatrices": B.acc(ibm, 5126, "MAT4")}]
        js["scenes"] = [{"nodes": [0] + roots}]
        bix = {b["name"]: i for i, b in enumerate(skel)}
        anims = []
        for c in clips or []:
            ch = []; sm = []
            tacc = B.acc(np.asarray(c["times"], np.float32).reshape(-1, 1), 5126, "SCALAR", minmax=True)
            for tpath, key, typ in (("rotation", "rot", "VEC4"), ("translation", "trans", "VEC3"), ("scale", "scale", "VEC3")):
                for bn, vals in (c.get(key) or {}).items():
                    if bn not in bix:
                        continue
                    vals = np.asarray(vals, np.float32)
                    if tpath == "translation":
                        vals = vals + (skel[bix[bn]]["head"] - (skel[skel[bix[bn]]["parent"]]["head"] if skel[bix[bn]]["parent"] >= 0 else 0)).astype(np.float32)
                    sm.append({"input": tacc, "output": B.acc(vals, 5126, typ), "interpolation": "LINEAR"})
                    ch.append({"sampler": len(sm) - 1, "target": {"node": jn0 + bix[bn], "path": tpath}})
            if ch:
                anims.append({"name": c["name"], "channels": ch, "samplers": sm})
        if anims:
            js["animations"] = anims
    else:
        nodes.append({"name": name, "mesh": 0})
        js["scenes"] = [{"nodes": [0]}]
    js["nodes"] = nodes
    js["bufferViews"] = B.views; js["accessors"] = B.accs
    while len(B.data) % 4:
        B.data += b"\0"
    js["buffers"] = [{"byteLength": len(B.data)}]
    jb = json.dumps(js, separators=(",", ":")).encode()
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(B.data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A)); f.write(jb)
        f.write(struct.pack("<II", len(B.data), 0x004E4942)); f.write(B.data)

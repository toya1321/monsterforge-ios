"""Runs TripoSR (MIT, ONNX export) on the test pictures: mesh + front/back depth maps for study."""
import sys, os, time, json, numpy as np
from PIL import Image
import onnxruntime as ort
from skimage import measure
mdir, out = sys.argv[1], sys.argv[2]
imgs = sys.argv[3:]
os.makedirs(out, exist_ok=True)
so = ort.SessionOptions()
enc = ort.InferenceSession(os.path.join(mdir, 'triposr_encoder_int8.onnx'), so, providers=['CPUExecutionProvider'])
dec = ort.InferenceSession(os.path.join(mdir, 'triposr_decoder.onnx'), so, providers=['CPUExecutionProvider'])
print('enc in', [(i.name, i.shape) for i in enc.get_inputs()], 'out', [(o.name, o.shape) for o in enc.get_outputs()])
print('dec in', [(i.name, i.shape) for i in dec.get_inputs()], 'out', [(o.name, o.shape) for o in dec.get_outputs()])
def prep(p):
    im = Image.open(p).convert('RGBA'); a = np.array(im).astype(np.float32) / 255
    al = a[..., 3]
    if (al < 0.5).mean() < 0.02:  # no alpha: white background
        al = (a[..., :3].min(-1) < 0.92).astype(np.float32)
    ys, xs = np.nonzero(al > 0.5); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = a[..., :3] * al[..., None] + 0.5 * (1 - al[..., None])
    crop = rgb[y0:y1, x0:x1]; h, w = crop.shape[:2]; side = int(max(h, w) / 0.85)
    can = np.full((side, side, 3), 0.5, np.float32); oy, ox = (side - h) // 2, (side - w) // 2
    can[oy:oy + h, ox:ox + w] = crop
    return np.array(Image.fromarray((can * 255).astype(np.uint8)).resize((512, 512), Image.BICUBIC)).astype(np.float32) / 255
for p in imgs:
    name = os.path.splitext(os.path.basename(p))[0]
    x = prep(p).transpose(2, 0, 1)[None]
    t0 = time.time(); codes = enc.run(None, {enc.get_inputs()[0].name: x})[0]; te = time.time() - t0
    R = 128; r = 0.87
    g = np.linspace(-r, r, R, dtype=np.float32)
    P = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    dens = np.zeros(len(P), np.float32); colr = np.zeros((len(P), 3), np.float32)
    t0 = time.time()
    for i in range(0, len(P), 65536):
        o = dec.run(None, {dec.get_inputs()[0].name: codes, dec.get_inputs()[1].name: P[None, i:i + 65536]})
        dens[i:i + 65536] = o[0].reshape(-1); colr[i:i + 65536] = o[1].reshape(-1, 3)
    td = time.time() - t0
    V = dens.reshape(R, R, R)
    np.save(os.path.join(out, name + '_density.npy'), V.astype(np.float16))
    verts, faces, _, _ = measure.marching_cubes(V, 25.0)
    verts = verts / (R - 1) * 2 * r - r
    cidx = np.clip(np.round((verts + r) / (2 * r) * (R - 1)).astype(int), 0, R - 1)
    vc = colr.reshape(R, R, R, 3)[cidx[:, 0], cidx[:, 1], cidx[:, 2]]
    with open(os.path.join(out, name + '.obj'), 'w') as f:
        for v, c in zip(verts, vc): f.write('v %.4f %.4f %.4f %.3f %.3f %.3f\n' % (*v, *np.clip(c, 0, 1)))
        for a, b, c in faces: f.write('f %d %d %d\n' % (a + 1, c + 1, b + 1))
    print(json.dumps({'name': name, 'encoder_s': round(te, 2), 'decoder_s': round(td, 2), 'verts': len(verts)}))

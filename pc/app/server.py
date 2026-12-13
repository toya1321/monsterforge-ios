"""MonsterForge PC: local web app (http://127.0.0.1:8791) that drives ComfyUI and the rigger."""
import base64, io, json, os, re, shutil, subprocess, sys, threading, time, traceback, uuid, webbrowser
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import comfy, process, rig, texproj, legs, orb, parts, tagger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
PROJ = os.path.join(ROOT, "projects")
CFG_PATH = os.path.join(ROOT, "config.json")
DEFAULT_CFG = {"port": 8791, "comfy_url": "http://127.0.0.1:8188",
               "comfy_dir": os.path.join(ROOT, "ComfyUI_windows_portable"), "comfy_args": "", "start_comfy": True}


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        try:
            cfg.update(json.load(open(CFG_PATH, encoding="utf-8")))
        except Exception:
            pass
    return cfg


CFG = load_cfg()
COMFY = comfy.Comfy(CFG["comfy_url"], os.path.join(CFG["comfy_dir"], "ComfyUI"))
GEN_LOCK = threading.Lock()
STATE = {}          # project id -> live status
STATE_LOCK = threading.Lock()
COMFY_PROC = None
RESETTING = {}


def pdir(pid):
    if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
        raise ValueError("bad id")
    return os.path.join(PROJ, pid)


def meta_path(pid): return os.path.join(pdir(pid), "project.json")


def load_meta(pid):
    with open(meta_path(pid), encoding="utf-8") as f:
        return json.load(f)


def save_meta(pid, m):
    tmp = meta_path(pid) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    os.replace(tmp, meta_path(pid))


def status(pid, stage=None, msg=None, log=None, error=None):
    with STATE_LOCK:
        s = STATE.setdefault(pid, {"stage": "idle", "msg": "", "log": [], "error": None})
        if stage is not None:
            s["stage"] = stage
        if msg is not None:
            s["msg"] = msg
        if log is not None:
            s["log"].append(time.strftime("%H:%M:%S ") + log); s["log"] = s["log"][-200:]
            print(f"[{pid[:6]}] {log}", flush=True)
        if error is not None:
            s["error"] = error
        return dict(s)


def models_status():
    base = os.path.join(CFG["comfy_dir"], "ComfyUI", "models")
    out = {}
    for group, lst in (("common", comfy.MODELS_COMMON), ("single", comfy.MODELS_SINGLE), ("multi", comfy.MODELS_MULTI),
                       ("trellis", comfy.MODELS_TRELLIS), ("upscale", [comfy.UPSCALER]), ("anime", [comfy.ANIME_CKPT, comfy.ANIME_CN])):
        out[group] = all(os.path.exists(os.path.join(base, d, f)) for d, f, _ in lst)
    return out


# ------------------------------------------------------------------ pipeline steps
def settings_of(m):
    s = m.setdefault("settings", {})
    s.setdefault("kind", "humanoid"); s.setdefault("wings", False); s.setdefault("tail", False); s.setdefault("skirt", False)
    s.setdefault("yaw", 0); s.setdefault("up", "y"); s.setdefault("height", 1.7); s.setdefault("paint", True)
    return s


VIEWS = (("front.png", (0,), 1.0), ("back.png", (2,), 0.9), ("side.png", (1, 3), 0.6), ("side2.png", (1, 3), 0.6))


def pics(pid):
    d = pdir(pid)
    out = {k: os.path.join(d, k + ".png") for k in ("front", "back", "side", "side2") if os.path.exists(os.path.join(d, k + ".png"))}
    if "side" in out and "side2" in out and looks_mirrored(out["side"], out["side2"]):
        out.pop("side2")          # a flipped copy of the other side would paint props onto the wrong hand
    return out


def model_for(pid, m, s):
    """normalised mesh at the user's orientation; colour texture repainted from the original pictures.
    The painting is always done with the model turned the way the pictures say (yaw_auto), so a manual
    turn can never paint the front picture onto the back."""
    d = pdir(pid)
    mesh = process.smooth(process.load_normalised(os.path.join(d, "raw.glb"), s["yaw"], s["up"], s["height"], s.get("mirror", False)),
                          s.get("smooth", 2))
    P = pics(pid)
    views = [(os.path.join(d, f), c, w) for f, c, w in VIEWS if f[:-4] in P]
    if not s.get("paint", True) or not views or "yaw_auto" not in s or s.get("yaw_conf", 0) < 1.08:
        return mesh
    cdir = os.path.join(d, f"paint6_{s['yaw_auto']}_{int(bool(s.get('mirror_auto')))}_{s['up'].replace('-', 'n')}_{s.get('smooth', 2)}_{s.get('paintmode', 'color')}")
    idxs = [i for i, b in enumerate(mesh.image_bytes) if b is not None]
    if not (os.path.isdir(cdir) and all(os.path.exists(os.path.join(cdir, f"{i}.png")) for i in idxs)):
        status(pid, msg="元の絵の色をテクスチャに焼き込み中", log="元の絵の色をテクスチャに焼き込み(1〜2分)")
        pm = process.smooth(process.load_normalised(os.path.join(d, "raw.glb"), s["yaw_auto"], s["up"], s["height"],
                                                    bool(s.get("mirror_auto"))), s.get("smooth", 2))
        texproj.project_views(pm, views, log=lambda t: status(pid, log=t), mode=s.get("paintmode", "color"))
        os.makedirs(cdir, exist_ok=True)
        for i in idxs:
            open(os.path.join(cdir, f"{i}.png"), "wb").write(pm.image_bytes[i])
    if bool(s.get("mirror")) != bool(s.get("mirror_auto")):
        return mesh          # the user flipped the model by hand after painting: the painted texture no longer fits
    toon = s.get("look", "toon") == "toon"
    if toon and not all(os.path.exists(os.path.join(cdir, f"{i}_toon.png")) for i in idxs):
        status(pid, msg="アニメ調の色に変換中", log="アニメ調の色に変換中")
        tm = process.load_normalised(os.path.join(d, "raw.glb"), s["yaw"], s["up"], s["height"], s.get("mirror", False))
        for i in idxs:
            tm.image_bytes[i] = open(os.path.join(cdir, f"{i}.png"), "rb").read()
        texproj.toonify_model(tm, log=lambda t: status(pid, log=t))
        for i in idxs:
            open(os.path.join(cdir, f"{i}_toon.png"), "wb").write(tm.image_bytes[i])
    for i in idxs:
        mesh.image_bytes[i] = open(os.path.join(cdir, f"{i}{'_toon' if toon else ''}.png"), "rb").read(); mesh.images[i]["mimeType"] = "image/png"
    if toon:
        texproj.strip_pbr(mesh)
    return mesh


def clean_skin_cached(pid, mesh, s, ht, nk):
    """hair-coloured specks on bare skin -> skin (cached per texture + colours)"""
    import numpy as np, hashlib
    hr = np.linalg.norm(ht - nk)
    Pc, _, Cc = texproj.sample_colours(mesh, 200000)
    sel = (np.linalg.norm(Pc - ht, axis=1) < 0.35 * hr) & (Pc[:, 1] > ht[1] - 0.25 * hr)
    if sel.sum() < 50:
        return
    hair = np.median(Cc[sel], 0); skin = np.asarray(s.get("skin") or [1.0, 0.85, 0.75])
    idxs = [i for i, b in enumerate(mesh.image_bytes) if b is not None]
    h = hashlib.sha1(b"v9" + b"".join(mesh.image_bytes[i] for i in idxs) + np.round(np.r_[hair, skin], 2).tobytes()).hexdigest()[:16]
    paths = {i: os.path.join(pdir(pid), f"clean_{h}_{i}.png") for i in idxs}
    lump_path = os.path.join(pdir(pid), f"clean_{h}.json")
    if all(os.path.exists(p) for p in paths.values()):
        for i, p in paths.items():
            mesh.image_bytes[i] = open(p, "rb").read()
        try:
            jj_ = json.load(open(lump_path))
            mesh._hair_lump = jj_.get("lump"); mesh._hair_long = jj_.get("long") or []
        except Exception:
            mesh._hair_lump = None; mesh._hair_long = []
        return
    texproj.clean_skin(mesh, skin, hair, log=lambda t: status(pid, log=t), head=(nk + (ht - nk) * 0.5, 0.68 * hr))
    try:
        P = pics(pid)
        views = [(P[n], k) for n, k in (("back", 2), ("front", 0)) if n in P]
        texproj.hair_fix(mesh, views, nk + (ht - nk) * 0.5, 0.68 * hr, hair, skin, log=lambda t: status(pid, log=t))
    except Exception as ex:
        status(pid, log=f"(髪の色直しはスキップ: {ex})")
    try:
        P = pics(pid)
        ev = [(P[n], ks) for n, ks in (("side", (1, 3)), ("side2", (1, 3)), ("back", (2,))) if n in P]
        texproj.ear_fix(mesh, ev, nk + (ht - nk) * 0.5, 0.68 * hr, skin, hair, log=lambda t: status(pid, log=t))
    except Exception as ex:
        status(pid, log=f"(耳の色直しはスキップ: {ex})")
    try:
        hc_ = nk + (ht - nk) * 0.5; rr_ = 0.68 * hr
        texproj.side_cleanup(mesh, hc_, rr_, skin, hair, log=lambda t: status(pid, log=t),
                             front_keep=(float(hc_[0]), 0.62 * rr_, float(hc_[2] + 0.3 * rr_)))
    except Exception as ex:
        status(pid, log=f"(頭の横の色直しはスキップ: {ex})")
    try:
        texproj.soften_edges(mesh, nk + (ht - nk) * 0.5, 0.68 * hr, log=lambda t: status(pid, log=t))
    except Exception as ex:
        status(pid, log=f"(境目のなめらか処理はスキップ: {ex})")
    lump = getattr(mesh, "_hair_lump", None)
    for f in os.listdir(pdir(pid)):
        if f.startswith("clean_"):
            try:
                os.remove(os.path.join(pdir(pid), f))
            except OSError:
                pass
    for i, p in paths.items():
        open(p, "wb").write(mesh.image_bytes[i])
    try:
        json.dump({"lump": lump, "long": getattr(mesh, "_hair_long", [])}, open(lump_path, "w"))
    except Exception:
        pass


def with_face(pid, mesh, m, s, markers):
    """drawn face at the picture's full resolution (its own small texture), then the user's own paint edits"""
    P = pics(pid)
    if (s.get("kind") == "humanoid" and s.get("hiface", True) and "front" in P and s.get("paint", True)
            and "head_top" in markers and "neck" in markers and s.get("yaw") == s.get("yaw_auto")
            and bool(s.get("mirror")) == bool(s.get("mirror_auto"))):
        import numpy as np
        ht = np.array(markers["head_top"]); nk = np.array(markers["neck"])
        try:
            clean_skin_cached(pid, mesh, s, ht, nk)
        except Exception as ex:
            status(pid, log=f"(肌の掃除はスキップ: {ex})")
        lump = getattr(mesh, "_hair_lump", None)
        if lump:       # the bumpy lump the generator puts on the back of the head: smoothed into the hair
            process.smooth_region(mesh, np.array(lump[0]), 1.2 * lump[1], 80)
            status(pid, log="後頭部のでこぼこをなめらかにしました")
        if getattr(mesh, "_hair_long", None):
            process.smooth_region(mesh, None, None, 250, regions=[(np.array(c_), r_) for c_, r_ in mesh._hair_long])
            status(pid, log="背中の髪のうろこ状のでこぼこをなめらかにしました")
        if s.get("look", "toon") == "toon":      # a clean, round face surface for toon shading
            process.smooth_region(mesh, nk + (ht - nk) * 0.55, 0.45 * np.linalg.norm(ht - nk), 12)
        head_c, head_r = nk + (ht - nk) * 0.5, 0.68 * np.linalg.norm(ht - nk)
        nuv = None; fuv = None; fp = {}
        try:      # where the drawing has its nose (from the pose reader's face points, cached)
            sf = (m.get("gen") or {}).get("side_facing", "right")
            fp = parts.read_pictures({"front": P["front"]}, ROOT, sf, os.path.join(pdir(pid), "poses.json"), log=lambda t: None)
            nuv = parts.nose_uv(fp.get("front"))
            fuv = parts.face_uv(fp.get("front"))
        except Exception:
            nuv = None; fuv = None
        try:      # the eyes as found in the drawing itself (the point reader puts an anime drawing's eyes too close)
            if fuv is not None and s.get("eyefix", False):   # (off: reshaping with these eyes broke the other side; see notes)
                from . import face as face_mod
                pose_ = fp.get("front")
                kq = face_mod.refined_kp(pose_, P["front"])
                if getattr(pose_, "get", None) and pose_.get("_eye_open") is not None:
                    h_, w_ = pose_["shape"][:2]
                    eR_, eL_ = kq[36:42].mean(0), kq[42:48].mean(0)
                    fuv = {"eye_R": (float(eR_[0] / w_), float(eR_[1] / h_)), "eye_L": (float(eL_[0] / w_), float(eL_[1] / h_))}
        except Exception:
            pass
        new_face = False
        if s.get("newface", False):   # (the template faces looked worse than the drawn face shaped on the generated head)
            try:
                from . import face as face_mod
                fpts = face_mod.face_points(fp.get("front") if fuv is not None or nuv is not None else fp.get("front"), P["front"], mesh)
                if fpts is not None and s.get("newhead", True):
                    from . import head as head_mod
                    try:
                        new_face = head_mod.put_head(mesh, fpts, head_c, head_r, s.get("skin") or [1, 0.85, 0.75],
                                                     log=lambda t: status(pid, log=t))
                    except Exception as ex:
                        import traceback; traceback.print_exc()
                        status(pid, log=f"(頭の作り直しはスキップ: {ex})")
                if fpts is not None and not new_face:
                    new_face = face_mod.put_face(mesh, fpts, head_c, head_r, s.get("skin") or [1, 0.85, 0.75],
                                                 log=lambda t: status(pid, log=t))
            except Exception as ex:
                status(pid, log=f"(顔の作り直しはスキップ: {ex})")
        # the generated nose bump never sits exactly under the drawn nose: pressed flat, and a small nose
        # is raised again right under the drawing's nose once the face is placed
        if not new_face:
            process.flatten_nose(mesh, head_c, head_r)
        try:
            hp = os.path.join(pdir(pid), "front_x4.png")
            if not os.path.exists(hp) and os.path.exists(os.path.join(CFG["comfy_dir"], "ComfyUI", "models", *comfy.UPSCALER[:2])) and COMFY.alive():
                try:
                    status(pid, msg="顔用に元の絵をAIで4倍に拡大中", log="顔用に元の絵をAIで4倍に拡大")
                    from PIL import Image
                    im = Image.open(P["front"]).convert("RGBA")
                    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
                    if max(bg.size) > 2048:
                        bg.thumbnail((2048, 2048), Image.LANCZOS)
                    b = io.BytesIO(); bg.convert("RGB").save(b, "PNG")
                    open(hp, "wb").write(COMFY.upscale(b.getvalue(), f"mf_{pid}_front_src.png"))
                except Exception as e:
                    status(pid, log=f"AI拡大はスキップ: {e}")
            n_img = len(mesh.images)
            enh = anime_face_fn(pid, s) if s.get("look", "toon") == "toon" else None
            if not new_face:
              texproj.face_decal(mesh, P["front"], nk + (ht - nk) * 0.5, 0.68 * np.linalg.norm(ht - nk), log=lambda t: status(pid, log=t),
                                 hires_path=hp if os.path.exists(hp) else None, enhance=enh, nose_uv=nuv, face_uvs=fuv)
            tip = getattr(mesh, "_nose_tip", None)
            shaped = False
            marks = getattr(mesh, "_face_marks", None)
            if new_face:
                shaped = True
                try:
                    face_mod.clean_decal(mesh, s.get("skin") or [1, 0.85, 0.75], log=lambda t: status(pid, log=t), pose=fp.get("front"))
                except Exception:
                    pass
            elif marks and s.get("faceshape", True):
                try:
                    shaped = process.face_shape(mesh, marks, head_r, nose_x=None if tip is None else float(tip[0]),
                                                log=lambda t: status(pid, log=t))
                except Exception as ex:
                    status(pid, log=f"(顔の形合わせはスキップ: {ex})")
            try:
                import numpy as np
                fm_ = getattr(mesh, "_face_marks", None) or {}
                if "eye_L" in fm_ and "eye_R" in fm_:
                    eL_, eR_ = np.asarray(fm_["eye_L"], float), np.asarray(fm_["eye_R"], float)
                    # (the face's middle: the nose tip; the eye marks can be off to one side)
                    # (the face's middle: the head's own middle - the nose tip of the generated face can sit off to
                    #  one side, and mirroring about it compares the wrong places)
                    mid_ = float(head_c[0])
                    try:
                        ir_ = process.drawn_iris_centres(mesh, float(0.5 * (eL_[1] + eR_[1])), head_r)
                        if os.environ.get("MF_DEBUG"):
                            status(pid, log=f"DBG irises {None if ir_ is None else [list(np.round(v, 3)) for v in ir_]} head_c {np.round(head_c, 3)} r {head_r:.3f}")
                        if ir_ is not None and abs(0.5 * (ir_[0][0] + ir_[1][0]) - head_c[0]) < 0.25 * head_r:
                            mid_ = float(0.5 * (ir_[0][0] + ir_[1][0]))      # (the drawn eyes' middle)
                            mesh._irises = ir_
                    except Exception:
                        pass
                    if os.environ.get("MF_DUMP"):
                        import pickle, copy as _cp
                        pickle.dump((mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1]))), open(os.environ["MF_DUMP"], "wb"))
                    if s.get("mirrorside", True) and not os.environ.get("MF_NOMIRROR"):
                        process.mirror_side_view(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                    elif s.get("mirrorcheek", True):
                        process.mirror_cheek(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                    elif s.get("evenside", True):
                        process.even_face_sides(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                    if s.get("sinkskin", True):
                        try:
                            process.sink_under_face(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                        except Exception as ex_:
                            status(pid, log=f"(肌の突き出し直しはスキップ: {ex_})")
                    if s.get("dropfolds", False) and not os.environ.get("MF_NOFOLD"):
                        try:
                            process.drop_folds_beside_face(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                        except Exception as ex_:
                            status(pid, log=f"(折れ込み面の除去はスキップ: {ex_})")
                    if s.get("cheeksmooth", False):
                        try:
                            process.smooth_cheek_surface(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])), log=lambda t: status(pid, log=t))
                        except Exception as ex_:
                            status(pid, log=f"(頬の凹凸ならしはスキップ: {ex_})")
                    if s.get("cheeksym", False):
                      process.symmetrize_face(mesh, head_c, head_r, mid_, float(0.5 * (eL_[1] + eR_[1])),
                                            log=lambda t: status(pid, log=t))
            except Exception as ex:
                status(pid, log=f"(顔の左右対称化はスキップ: {ex})")
            try:
                if s.get("skinsmooth", True):
                    texproj.smooth_decal_skin(mesh, s.get("skin") or [1, 0.85, 0.75], log=lambda t: status(pid, log=t))
                if s.get("skinsmooth3d", True):
                    import numpy as np
                    fm_ = getattr(mesh, "_face_marks", None) or {}
                    if "eye_L" in fm_:
                        eyz_ = float(0.5 * (fm_["eye_L"][1] + fm_["eye_R"][1]))
                        Pq_ = mesh.all_pos
                        zf_ = float(np.percentile(Pq_[(np.abs(Pq_[:, 0] - head_c[0]) < 0.3 * head_r) & (np.abs(Pq_[:, 1] - eyz_) < 0.3 * head_r), 2], 98))
                        texproj.smooth_face_skin_3d(mesh, np.array([head_c[0], eyz_, head_c[2]]), head_r, zf_,
                                                    s.get("skin") or [1, 0.85, 0.75], log=lambda t: status(pid, log=t))
                        if s.get("facenormals", True):
                            texproj.smooth_face_normals(mesh, np.array([head_c[0], eyz_, head_c[2]]), head_r, zf_,
                                                        log=lambda t: status(pid, log=t))
            except Exception as ex:
                status(pid, log=f"(肌の段差なめらか化はスキップ: {ex})")
            try:
                texproj.decal_side_fix(mesh, head_c, head_r, log=lambda t: status(pid, log=t))
            except Exception as ex:
                status(pid, log=f"(あご下の線直しはスキップ: {ex})")
            if not shaped and tip is not None and abs(tip[0] - head_c[0]) < 0.3 * head_r:
                process.add_nose(mesh, tip, head_r)
                status(pid, log="鼻の高さを絵の鼻の位置に合わせました")
            if s.get("look", "toon") == "toon" and len(mesh.images) > n_img and not getattr(mesh, "_face_enhanced", False):
                texproj.toonify_model(mesh, log=lambda t: None, only={len(mesh.images) - 1}, face=True)
            if s.get("matchskin", True):
                try:
                    import numpy as np
                    fm_ = getattr(mesh, "_face_marks", None) or {}
                    if "eye_L" in fm_:
                        eyz_ = float(0.5 * (fm_["eye_L"][1] + fm_["eye_R"][1]))
                        texproj.match_head_skin(mesh, np.array([head_c[0], eyz_ - 0.3 * head_r, head_c[2]]), head_r, log=lambda t: status(pid, log=t))
                except Exception as ex:
                    status(pid, log=f"(頭の肌の色合わせはスキップ: {ex})")
        except Exception as e:
            status(pid, log=f"顔の高精細化をスキップ: {e}")
        if locals().get("new_face") and s.get("restyle", False):   # (off: the rebuilt hair and jewellery still look worse than the generated ones)
            try:
                from . import restyle as restyle_mod
                restyle_mod.restyle(mesh, head_c, head_r, s.get("skin") or [1, 0.85, 0.75], log=lambda t: status(pid, log=t))
            except Exception as ex:
                import traceback; traceback.print_exc()
                status(pid, log=f"(髪と飾りの作り直しはスキップ: {ex})")
    return apply_edits(pid, mesh)


GAME_README = """ゲーム用モデル (MonsterForge PC)

  *.glb        軽いモデル(ボーンと全モーション入り)。色の画像は中に入っています
  *_tex.png    色の画像(GLBの中のものと同じ)
  ramp.png     アニメ調の影の段階(明るい所→影)
  MonsterForgeToon.shader  Unity 用の影と輪郭線のシェーダー

Unity での使い方:
  1. フォルダごと Assets に入れる (GLB は glTFast などで読み込み)
  2. マテリアルのシェーダーを MonsterForge/Toon にして、
     Colour に *_tex.png、Ramp に ramp.png を入れる
  3. 輪郭線の太さ・色は Outline width / Outline colour で調整
"""


def anime_models_ok():
    base = os.path.join(CFG["comfy_dir"], "ComfyUI", "models")
    return all(os.path.exists(os.path.join(base, d, f)) for d, f, _ in (comfy.ANIME_CKPT, comfy.ANIME_CN))


def colour_tags(img):
    """'pink hair, blue eyes'-style tags read from a face crop, so the redraw keeps the drawing's colours"""
    import numpy as np, colorsys
    a = np.asarray(img.convert("RGB")).astype(float) / 255
    h, w = a.shape[:2]

    def name(px):
        if len(px) < 20:
            return None
        hsv = np.array([colorsys.rgb_to_hsv(*p) for p in px[np.random.default_rng(0).choice(len(px), min(3000, len(px)), replace=False)]])
        sat = hsv[:, 1] > 0.25
        if sat.mean() < 0.3:
            v = np.median(hsv[:, 2])
            return "white" if v > 0.8 else "grey" if v > 0.45 else "black"
        hue = np.median(hsv[sat, 0]) * 360; v = np.median(hsv[sat, 2])
        if hue < 15 or hue >= 340:
            return "red" if v < 0.75 else "pink"
        for lim, n in ((40, "orange"), (65, "blonde"), (160, "green"), (200, "aqua"), (255, "blue"), (290, "purple"), (340, "pink")):
            if hue < lim:
                return "brown" if (n in ("orange", "blonde") and v < 0.5) else n
        return None
    top = a[: h // 4].reshape(-1, 3)
    top = top[(top.max(1) - top.min(1)) > 0.12]
    hair = name(top)
    mid = a[int(h * 0.35):int(h * 0.6), int(w * 0.25):int(w * 0.75)].reshape(-1, 3)
    sat = mid[(mid.max(1) - mid.min(1)) > 0.25]
    eyes = name(sat[np.abs(sat[:, 2] - sat[:, 0]) > 0.15]) if len(sat) else None
    tags = []
    if hair:
        tags.append(f"{hair} hair")
    if eyes and eyes != hair:
        tags.append(f"{eyes} eyes")
    return ", ".join(tags)


def anime_face_fn(pid, s):
    """returns a function crop-image -> anime-game face (Animagine XL img2img + lineart ControlNet), cached per crop"""
    if not s.get("animeface", True) or not anime_models_ok():
        return None

    def run(img):
        import hashlib
        from PIL import Image
        b = io.BytesIO(); img.save(b, "PNG"); raw = b.getvalue()
        den = float(s.get("face_denoise", 0.3)); seed = int(s.get("face_seed", 1))
        key = hashlib.sha1(raw + f"{den}:{seed}".encode()).hexdigest()[:16]
        cf = os.path.join(pdir(pid), f"animeface_{key}.png")
        if not os.path.exists(cf):
            if not COMFY.alive():
                status(pid, log="ComfyUIが起動していないので、アニメ顔の描き直しはスキップ")
                return None
            status(pid, msg="顔をアニメ調に描き直し中(AI、1分ほど)", log="顔をアニメ調に描き直し中(Animagine XL)")
            W, H = img.size; k = 1024 / max(W, H)
            w8, h8 = max(64, int(W * k) // 64 * 64), max(64, int(H * k) // 64 * 64)
            src = img.resize((w8, h8), Image.LANCZOS)
            sb = io.BytesIO(); src.save(sb, "PNG"); lb = io.BytesIO(); texproj.lineart(src).save(lb, "PNG")
            out = COMFY.anime_face(sb.getvalue(), lb.getvalue(), f"mf_{pid}_face_{key}", seed=seed, denoise=den,
                                   extra_tags=colour_tags(src))
            open(cf, "wb").write(out)
            status(pid, log="顔の描き直し完了")
        return Image.open(cf)
    return run


def tex_slots(mesh):
    """editable colour textures: material index -> image index"""
    out = {}
    for i, mat in enumerate(mesh.materials):
        t = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t and mesh.textures[t["index"]].get("source") is not None:
            out[i] = mesh.textures[t["index"]]["source"]
    return out


def apply_edits(pid, mesh):
    """paint edits made in the app (edit_mat<N>.png, same size as the texture) replace the colour texture"""
    d = pdir(pid)
    for mi, ii in tex_slots(mesh).items():
        f = os.path.join(d, f"edit_mat{mi}.png")
        if os.path.exists(f):
            mesh.image_bytes[ii] = open(f, "rb").read(); mesh.images[ii]["mimeType"] = "image/png"
    return mesh


def with_legs(pid, mesh, m, s, markers):
    samples = None
    if s.get("kind") == "humanoid" and s.get("skirt") and s.get("newlegs", True) and all(
            k in markers for k in ("hips", "upleg_L", "knee_L", "ankle_L", "toe_L", "upleg_R", "knee_R", "ankle_R", "toe_R")):
        import numpy as np
        lining = None
        try:
            samples = texproj.sample_colours(mesh, 400000)
            Pc, _, Cc = samples; H = Pc[:, 1].max() - Pc[:, 1].min(); h = np.array(markers["hips"])
            r = np.hypot(Pc[:, 0] - h[0], Pc[:, 2] - h[2])
            band = (Pc[:, 1] > 0.15 * H) & (Pc[:, 1] < h[1] - 0.1 * H)
            if band.sum() > 100:
                big = band & (r > np.percentile(r[band], 60))
                cb = Cc[big]; lm = cb.mean(1)
                # (the cloth's own colour, not its shadowed folds)
                lining = cb[lm >= np.percentile(lm, 60)].mean(0).tolist()
        except Exception:
            samples = None
        legs.replace_hidden_legs(mesh, markers, s.get("skin") or [1.0, 0.85, 0.75], log=lambda t: status(pid, log=t), lining=lining)
        samples = None          # the mesh changed
    # a ball held in a hand: decided automatically (replaced only when a clear sphere sits at a hand)
    if s.get("kind") == "humanoid" and any(k.startswith("hand_") for k in markers):
        try:
            orb.replace_orbs(mesh, markers, texproj.sample_colours(mesh, 400000), log=lambda t: status(pid, log=t),
                             pic_path=pics(pid).get("front"), skin=s.get("skin"),
                             rebuild=bool(s.get("newhands", True)))
        except Exception as ex:
            status(pid, log=f"玉の置き換えはスキップ: {ex}")
    # open hands whose fingers the generator melted together: rebuilt along the drawing's finger points
    # both hands rebuilt alike with a game character's hand (posed to the drawing, round a held ball, or relaxed)
    if s.get("kind") == "humanoid" and s.get("newhands", True):
        try:
            from . import hands
            fp = {}
            if "front" in pics(pid) and s.get("yaw") == s.get("yaw_auto"):
                try:
                    sf = (m.get("gen") or {}).get("side_facing", "right")
                    fp = parts.read_pictures({"front": pics(pid)["front"]}, ROOT, sf, os.path.join(pdir(pid), "poses.json"), log=lambda t: None)
                except Exception:
                    fp = {}
            hands.rebuild_hands(mesh, fp, pics(pid).get("front"), markers, s.get("skin") or [1.0, 0.85, 0.75],
                                log=lambda t: status(pid, log=t), held=getattr(mesh, "_held", set()),
                                orbs=getattr(mesh, "_orbs", {}))
        except Exception as ex:
            status(pid, log=f"(手の作り直しはスキップ: {ex})")
    return mesh


def prepare(pid, regrab=True):
    m = load_meta(pid); s = settings_of(m); d = pdir(pid)
    status(pid, "prepare", "形を整えています", log="向きと大きさを整え、関節を自動配置")
    P = pics(pid)
    if "front" in P and s.get("orient_v") != 3:
        status(pid, msg="絵と見比べて正面の向きを判定中(1〜2分)")
        m0 = process.load_normalised(os.path.join(d, "raw.glb"), 0, s["up"], s["height"])
        k, mir, conf = texproj.detect_yaw(m0, P, log=lambda t: status(pid, log=t), side_facing=(m.get("gen") or {}).get("side_facing"))
        s["yaw_auto"] = k; s["mirror_auto"] = mir; s["yaw_conf"] = conf; s["yaw"] = k; s["mirror"] = mir; s["orient_v"] = 3
        s.pop("skin", None)
        if conf < 1.08:
            status(pid, log="向きの判定に自信がないので、絵の色の焼き込みはしません(向きボタンで合わせてください)")
        save_meta(pid, m)
    mesh = model_for(pid, m, s)
    if regrab or not m.get("markers"):
        m["markers"] = process.guess(mesh, s["kind"], s["wings"], s["tail"])
        s.pop("skin", None)
        # joints read from the drawings themselves (head, arms, legs...), where the reading is confident
        if (s["kind"] == "humanoid" and "front" in P and s.get("parts", True) and s["yaw"] == s.get("yaw_auto")
                and bool(s.get("mirror")) == bool(s.get("mirror_auto"))):
            try:
                sf = (m.get("gen") or {}).get("side_facing", "right")
                poses = parts.read_pictures(P, ROOT, sf, os.path.join(d, "poses.json"), log=lambda t: status(pid, log=t))
                if poses:
                    m["markers"], _ = parts.markers_from_pose(mesh, m["markers"], poses, sf, P, log=lambda t: status(pid, log=t),
                                                              skip=("upleg", "knee", "ankle", "toe") if s.get("skirt") else ())
            except Exception as ex:
                status(pid, log=f"部位認識はスキップ(形から推測した関節を使います): {ex}")
    if "front" in P and s.get("kind") == "humanoid" and "skin" not in s:
        mk = m["markers"]
        s["skin"] = texproj.skin_colour(mesh, P["front"], mk.get("head_top", [0, 1, 0])[1], mk.get("neck", [0, 0.8, 0])[1],
                                        log=lambda t: status(pid, log=t)) if (s["yaw"] == s.get("yaw_auto") and bool(s.get("mirror")) == bool(s.get("mirror_auto"))) else [1.0, 0.85, 0.75]
    from . import glb
    glb.write_glb(os.path.join(d, "norm.glb"), with_legs(pid, with_face(pid, mesh, m, s, m["markers"]), m, s, m["markers"]))
    m["stage"] = "markers"; m.pop("rigged", None); m["rev"] = m.get("rev", 0) + 1
    save_meta(pid, m)
    status(pid, "markers", "関節の位置を確認してください", log="関節を配置しました")


def build_rig(pid):
    m = load_meta(pid); s = settings_of(m); d = pdir(pid)
    status(pid, "rigging", "ボーンとモーションを作成中", log="ボーン・ウェイト・モーションを作成")
    mesh = model_for(pid, m, s)
    need = rig.all_markers(s["kind"], s["wings"], s["tail"])
    mk = {k: v for k, v in (m.get("markers") or {}).items()}
    if any(k not in mk for k in need):
        guess = process.guess(mesh, s["kind"], s["wings"], s["tail"])
        for k in need:
            mk.setdefault(k, guess[k])
    mesh = with_face(pid, mesh, m, s, mk)
    n_orig = len(mesh.prims)
    mesh = with_legs(pid, mesh, m, s, mk)
    out = os.path.join(d, "rigged.glb")
    skel, clips = process.build(mesh, mk, s["kind"], s["wings"], s["tail"], out, s["height"],
                                log=lambda t: status(pid, log=t), skirt=s["skirt"], n_orig=n_orig,
                                game={"tris": s.get("game_tris", 10000), "tex": s.get("game_tex", 1024)} if s.get("game", True) else None)
    m["markers"] = mk; m["rigged"] = True; m["clips"] = [c["name"] for c in clips]; m["stage"] = "done"
    save_meta(pid, m)
    status(pid, "done", "完成しました", log="完成")


def generate(pid):
    m = load_meta(pid); d = pdir(pid); g = m["gen"]
    try:
        with GEN_LOCK:
            status(pid, "generate", "ComfyUIに接続中", log="3D生成を開始")
            if not COMFY.alive():
                raise comfy.ComfyError("ComfyUIに接続できません。ComfyUIが起動しているか確認してください")
            from PIL import Image, ImageOps
            names = {}
            views = {k: os.path.join(d, k + ".png") for k in ("front", "side", "back", "side2") if os.path.exists(os.path.join(d, k + ".png"))}
            for k, p in views.items():
                names[k] = COMFY.upload(open(p, "rb").read(), f"mf_{pid}_{k}.png")

            def mirrored(path, tag):
                im = ImageOps.mirror(Image.open(path)); b = io.BytesIO(); im.save(b, "PNG")
                return COMFY.upload(b.getvalue(), f"mf_{pid}_{tag}_mirror.png")
            # pictures in the wrong slot (a side view as the back...) would wreck the generation: check and fix
            try:
                from . import viewcheck
                fixed, facing, msgs, kinds_ = viewcheck.check_slots(views, g.get("side_facing", "right"))
                if msgs:
                    for t in msgs:
                        status(pid, log=t)
                    status(pid, log="→ 絵の欄を自動で入れ替えて生成します")
                    tmp = {k: open(p_, "rb").read() for k, p_ in fixed.items()}
                    for k in list(views):
                        if k not in fixed:
                            os.remove(views[k])
                    for k, data in tmp.items():
                        open(os.path.join(d, k + ".png"), "wb").write(data)
                    views = {k: os.path.join(d, k + ".png") for k in tmp}
                    names = {k: COMFY.upload(open(p_, "rb").read(), f"mf_{pid}_{k}_fixed.png") for k, p_ in views.items()}
                    g["side_facing"] = facing; m["gen"] = g; save_meta(pid, m)
            except Exception as e:
                status(pid, log=f"絵の向きチェックをスキップ: {e}")
            if "side" in names and "side2" in names and looks_mirrored(views["side"], views["side2"]):
                status(pid, log="「反対の横」は「横」を左右反転しただけの絵のようなので使いません(持ち物が両手に生えるのを防ぐため)")
                names.pop("side2")
            if "side" in names or "back" in names or "side2" in names:
                # Pixal3D multi-view slots (ComfyUI nodes_trellis2.py): 'left' = the creature faces LEFT in the
                # picture, 'right' = it faces RIGHT. Only real drawings are used, never a mirrored copy.
                facing_right = g.get("side_facing", "right") == "right"
                use = {"front": "front"}
                if "back" in names:
                    use["back"] = "back"
                if "side" in names:
                    use["right" if facing_right else "left"] = "side"
                if "side2" in names:
                    use["left" if facing_right else "right"] = "side2"
                # masks: the picture's own transparency, otherwise BiRefNet through ComfyUI
                from PIL import Image
                import numpy as np
                masks = {}
                for slot, k in use.items():
                    al = np.asarray(Image.open(views[k]).convert("RGBA"))[..., 3]
                    if al.min() < 128:
                        masks[slot] = al > 127
                    else:
                        status(pid, msg=f"{k} の背景を切り抜き中")
                        mk = COMFY.remove_background(open(views[k], "rb").read(), f"mf_{pid}_{k}_src.png")
                        mm = np.asarray(Image.open(io.BytesIO(mk)).convert("L").resize(Image.open(views[k]).size)) > 127
                        masks[slot] = mm
                framed = frame_views({slot: views[k] for slot, k in use.items()}, masks)
                # keep the cut-out as transparency in the project pictures: painting and the face step use it later
                for slot, k in use.items():
                    im = Image.open(views[k]).convert("RGBA"); a = np.asarray(im).copy()
                    if a[..., 3].min() >= 128:
                        a[..., 3] = (masks[slot] * 255).astype(np.uint8)
                        Image.fromarray(a).save(views[k])
                # hand-drawn views never agree exactly: line the side/back joints up with the front picture
                try:
                    mf = parts.ensure_model(ROOT, log=lambda t: status(pid, log=t))
                    # warping the pictures distorted held objects and limbs read on the wrong side - only warn now
                    if g.get("harmonise"):
                        status(pid, msg="絵どうしのずれを補正中")
                        framed, _ = parts.harmonise(framed, mf, log=lambda t: status(pid, log=t))
                except Exception as ex:
                    status(pid, log=f"絵のずれ補正はスキップ: {ex}")
                for slot, data in framed.items():
                    open(os.path.join(d, f"framed_{slot}.png"), "wb").write(data)
                v = {slot: COMFY.upload(data, f"mf_{pid}_{slot}_framed.png") for slot, data in framed.items()}
                api = COMFY.graph_multi(v, g["faces"], g["texres"], g.get("seed"), g.get("quality", "careful")); multi = True
                status(pid, log=f"多視点モード({', '.join(sorted(v))})")
            else:
                api = COMFY.graph_single(names["front"], g.get("engine", "pixal3d"), g["faces"], g["texres"], g.get("seed"), g.get("quality", "careful")); multi = False
                try:      # cut-out for the later painting steps when the picture has a plain background
                    from PIL import Image
                    import numpy as np
                    im = Image.open(views["front"]).convert("RGBA"); a = np.asarray(im).copy()
                    if a[..., 3].min() >= 128:
                        mk = COMFY.remove_background(open(views["front"], "rb").read(), f"mf_{pid}_front_src.png")
                        a[..., 3] = (np.asarray(Image.open(io.BytesIO(mk)).convert("L").resize(im.size)) > 127).astype(np.uint8) * 255
                        Image.fromarray(a).save(views["front"])
                except Exception as e:
                    status(pid, log=f"切り抜きをスキップ: {e}")
                status(pid, log=f"1枚モード({g.get('engine', 'pixal3d')})")
            try:
                miss = COMFY.missing_nodes(api)
            except Exception:
                miss = []
            if miss:
                raise comfy.ComfyError("ComfyUIにノードがありません: " + ", ".join(miss) +
                                       "\nComfyUIを最新版に更新してください(update_comfyui.bat をダブルクリック)")
            t0 = time.time()
            # careful by default: several candidates (different seeds), keep the one that matches the drawings best
            ncand = max(1, int(g.get("candidates", 3)))
            base_seed = int(g.get("seed") or 0)
            pics_for_score = {k: views[k] for k in ("front", "back", "side", "side2") if k in views}
            if "side2" in pics_for_score and "side2" not in names:
                pics_for_score.pop("side2")
            # what anyone sees in the picture: humanoid? wings? a long skirt? two arms? something in the hand?
            understood = None
            try:
                tg = tagger.tags(pics_for_score["front"], ROOT, log=lambda t: status(pid, log=t))
                understood = tagger.understand(tg)
                m = load_meta(pid); s_ = settings_of(m)
                m["tags"] = sorted(tg, key=lambda k: -tg[k])[:40]; m["understood"] = understood
                changed = []
                for k in ("kind", "wings", "tail", "skirt"):
                    if understood.get(k) is not None and k not in s_.get("user_set", []) and s_.get(k) != understood[k]:
                        s_[k] = understood[k]; changed.append(k)
                save_meta(pid, m)
                status(pid, log="絵から認識: " + tagger.describe(understood) +
                       (f"(設定を合わせました: {', '.join({'kind': '体のタイプ', 'wings': '翼', 'tail': '尻尾', 'skirt': 'スカート'}[c] for c in changed)})" if changed else ""))
            except Exception as ex:
                status(pid, log=f"絵の内容の認識はスキップ: {ex}")
            poses = None; hair_rgb = None; view_warnings = []
            try:
                poses = parts.read_pictures(pics_for_score, ROOT, g.get("side_facing", "right"), os.path.join(d, "poses.json"),
                                            log=lambda t: status(pid, log=t))
                masks_ = {n: texproj.picture(pics_for_score[n], 512)[1] for n in poses}
                for t in parts.consistency_warnings(poses, g.get("side_facing", "right"), masks_):
                    status(pid, log="⚠ " + t); view_warnings.append(t)
                exp = parts.expected_limbs(poses)
                if understood and understood.get("kind") == "humanoid":
                    exp = {"arms": understood["arms"], "legs": understood["legs"]}
                if exp:
                    status(pid, log=f"腕 {exp['arms']} 本・足 {exp['legs']} 本として、候補を確かめます")
                # hair colour (top of the head in the front picture) - hair locks are not arms
                try:
                    import numpy as np
                    rgbf, mf_ = texproj.picture(pics_for_score["front"], 512)
                    ys_ = np.nonzero(mf_.any(1))[0]; top_ = mf_[ys_.min():ys_.min() + max(3, (ys_.max() - ys_.min()) // 25)]
                    hair_rgb = np.median(rgbf[ys_.min():ys_.min() + top_.shape[0]][top_], 0)
                except Exception:
                    hair_rgb = None
            except Exception as ex:
                status(pid, log=f"部位認識はスキップ: {ex}"); poses = None
            best = None
            for ci in range(ncand):
                seed_i = base_seed + ci * 7919
                if multi and ncand >= 3 and ci == ncand - 1 and "front" in names and view_warnings:
                    # a hedge: one candidate from the front picture alone (no disagreement between views possible)
                    api = COMFY.graph_single(names["front"], "pixal3d", g["faces"], g["texres"], seed_i, g.get("quality", "careful"))
                    status(pid, log=f"候補 {ci + 1} は絵どうしのずれがあるので、正面の絵1枚だけから作ります")
                elif ci:
                    api = (COMFY.graph_multi(v, g["faces"], g["texres"], seed_i, g.get("quality", "careful")) if multi
                           else COMFY.graph_single(names["front"], g.get("engine", "pixal3d"), g["faces"], g["texres"], seed_i, g.get("quality", "careful")))
                tag = f"候補 {ci + 1}/{ncand} " if ncand > 1 else ""
                data = COMFY.run(api, on_status=lambda t, tag=tag: status(pid, msg="3Dモデル " + tag + t))
                cpath = os.path.join(d, f"cand_{ci}.glb")
                open(cpath, "wb").write(data)
                if ncand == 1:
                    best = (0, ci, data); break
                try:
                    cm = process.load_normalised(cpath, 0, "y", 1.7)
                    sc = texproj.match_score(cm, pics_for_score, g.get("side_facing", "right"))
                    status(pid, log=f"候補 {ci + 1}: 絵との一致 " + ", ".join(f"{k} {v:.2f}" for k, v in sc[2].items()) + f"(ずれ {sc[0]:.3f})")
                    score = sc[0]
                    if poses:
                        import numpy as np
                        Pm = np.concatenate([p_.pos for p_ in cm.prims])
                        if sc[1]:
                            Pm, _ = texproj._yaw(Pm, sc[1])
                        pe = parts.pose_score(Pm, poses, g.get("side_facing", "right"), masks_, Pm[:, 1].max() - Pm[:, 1].min())
                        if pe is not None:
                            status(pid, log=f"候補 {ci + 1}: 絵の関節とのずれ {pe * 100:.1f}%")
                            score += 8.0 * pe
                        # common sense: the drawing shows two arms - an arm the drawings do not explain costs a lot
                        try:
                            Ps_, _, Cs_ = texproj.sample_colours(cm, 200000)
                            if sc[1]:
                                Ps_, _ = texproj._yaw(Ps_, sc[1])
                            ex = (parts.extra_arm_score(Ps_, Cs_, poses, g.get("side_facing", "right"), masks_, hair_rgb)
                                  if not (understood and understood.get("arms", 2) != 2) else None)
                            if ex is not None:
                                status(pid, log=f"候補 {ci + 1}: 絵にない腕らしき部分 {ex:.2f}")
                                score += 3.0 * ex
                        except Exception as ex_:
                            status(pid, log=f"(腕の本数チェックはスキップ: {ex_})")
                except Exception as ex:
                    status(pid, log=f"候補 {ci + 1} の採点をスキップ: {ex}"); score = 1e9
                if best is None or score < best[0]:
                    best = (score, ci, data)
            data = best[2]
            if ncand > 1:
                status(pid, log=f"→ 絵に一番近い 候補 {best[1] + 1} を使います")
            with open(os.path.join(d, "raw.glb"), "wb") as f:
                f.write(data)
            for ci in range(ncand):
                try:
                    os.remove(os.path.join(d, f"cand_{ci}.glb"))
                except OSError:
                    pass
            # a new model: forget the old orientation, painting and skin colour
            m = load_meta(pid); s = settings_of(m)
            for k in ("orient_v", "yaw_auto", "mirror_auto", "yaw_conf", "skin"):
                s.pop(k, None)
            s["yaw"] = 0; s["mirror"] = False; m.pop("markers", None); save_meta(pid, m)
            for f in os.listdir(d):
                if f.startswith("paint"):
                    shutil.rmtree(os.path.join(d, f), ignore_errors=True)
            status(pid, log=f"3Dモデル完成 ({len(data) // 1024} KB, {int(time.time() - t0)} 秒)")
        prepare(pid)
    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        if "out of memory" in msg.lower() or "allocation" in msg.lower():
            msg += "\n→ VRAM不足です。詳細設定でテクスチャを1024、ポリゴン数を5万〜10万にして再実行するか、config.json の comfy_args に --lowvram を入れてください"
        status(pid, "error", "失敗しました", log=f"エラー: {msg}", error=msg)


def frame_views(paths, masks):
    """Put every view in one shared 1024x1024 frame, the way Pixal3D's multi-view rig expects:
    the creature has the SAME height in every picture, the body axis (centre of the lowest quarter: feet/skirt)
    is in the middle, and the widest view fills 1/1.1 of the frame. Black background.
    paths/masks: {view: path} / {view: bool array or None}"""
    from PIL import Image
    import numpy as np
    info = {}
    for k, p in paths.items():
        im = Image.open(p).convert("RGBA"); a = np.asarray(im).astype(np.float32) / 255
        m = masks.get(k)
        if m is None:
            m = a[..., 3] > 0.5
        ys, xs = np.nonzero(m)
        y0, y1 = ys.min(), ys.max() + 1
        low = m[y1 - max(1, (y1 - y0) // 4):y1]
        lx = np.nonzero(low.any(0))[0]
        cx = (lx.min() + lx.max() + 1) / 2 if len(lx) else (xs.min() + xs.max() + 1) / 2
        hw = max(cx - xs.min(), xs.max() + 1 - cx)
        info[k] = dict(a=a, m=m, y0=y0, y1=y1, cx=cx, hw=hw, h=y1 - y0)
    span = max(max(1.0, 2 * v["hw"] / v["h"]) for v in info.values())     # widest view, in heights
    Hn = 1024 / 1.1 / span                                               # creature height in the frame
    out = {}
    for k, v in info.items():
        s = Hn / v["h"]
        rgb = v["a"][..., :3] * v["m"][..., None]
        im = Image.fromarray((rgb * 255).astype(np.uint8))
        W, H = im.size
        im = im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        canvas = Image.new("RGB", (1024, 1024), (0, 0, 0))
        ox = round(512 - v["cx"] * s); oy = round(512 - (v["y0"] + v["y1"]) / 2 * s)
        canvas.paste(im, (ox, oy))
        b = io.BytesIO(); canvas.save(b, "PNG"); out[k] = b.getvalue()
    return out


def looks_mirrored(pa, pb):
    """is picture b just picture a flipped left-right?"""
    from PIL import Image, ImageOps
    import numpy as np
    def prep(im):
        im = im.convert("RGBA"); bb = im.getchannel("A").getbbox() if im.getchannel("A").getextrema()[0] < 128 else None
        if bb:
            im = im.crop(bb)
        return np.asarray(im.convert("RGB").resize((192, 256))).astype(float) / 255
    A = prep(ImageOps.mirror(Image.open(pa))); B = prep(Image.open(pb))
    # a real flipped copy differs only by resampling (~0.01); a genuine drawing of the other side differs far more
    return float(np.abs(A - B).mean()) < 0.025


def run_bg(pid, fn, *a):
    def w():
        try:
            fn(pid, *a)
        except Exception as e:
            traceback.print_exc()
            status(pid, "error", "失敗しました", log=f"エラー: {e}", error=str(e))
    status(pid, error="")
    threading.Thread(target=w, daemon=True).start()


def new_project(name):
    pid = uuid.uuid4().hex[:12]
    os.makedirs(pdir(pid), exist_ok=True)
    m = {"id": pid, "name": name or "monster", "created": time.time(), "stage": "new"}
    save_meta(pid, m)
    return pid, m


def decode_image(data_url):
    from PIL import Image
    raw = base64.b64decode(data_url.split(",", 1)[1] if "," in data_url else data_url)
    im = Image.open(io.BytesIO(raw))
    im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
    if max(im.size) > 2048:
        im.thumbnail((2048, 2048))
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


# ------------------------------------------------------------------ http
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        try:
            u = urllib.parse.urlparse(self.path); p = u.path
            if p == "/" or p == "/index.html":
                return self.send(200, open(os.path.join(WEB, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if p in ("/icon.png", "/favicon.ico"):
                return self.send(200, open(os.path.join(WEB, "icon.png"), "rb").read(), "image/png")
            if p.startswith("/vendor/") or p.startswith("/utils/"):
                fp = os.path.normpath(os.path.join(WEB, p.lstrip("/")))
                if fp.startswith(WEB) and os.path.isfile(fp):
                    return self.send(200, open(fp, "rb").read(), "text/javascript; charset=utf-8")
                return self.send(404, {"error": "not found"})
            if p == "/api/status":
                gpu = None
                alive = COMFY.alive()
                if alive:
                    try:
                        st = COMFY.stats(); dv = (st.get("devices") or [{}])[0]
                        gpu = {"name": dv.get("name"), "vram": dv.get("vram_total")}
                    except Exception:
                        pass
                return self.send(200, {"comfy": alive, "gpu": gpu, "models": models_status(), "comfy_dir": CFG["comfy_dir"],
                                       "templates": {k: {"label": v["label"]} for k, v in rig.TEMPLATES.items()}})
            if p == "/api/projects":
                out = []
                if os.path.isdir(PROJ):
                    for pid in os.listdir(PROJ):
                        try:
                            m = load_meta(pid)
                            out.append({"id": pid, "name": m.get("name"), "created": m.get("created"), "stage": m.get("stage"),
                                        "thumb": os.path.exists(os.path.join(pdir(pid), "front.png"))})
                        except Exception:
                            pass
                out.sort(key=lambda x: -(x["created"] or 0))
                return self.send(200, out)
            m_ = re.fullmatch(r"/api/project/([0-9a-f]{12})(?:/(.*))?", p)
            if m_:
                pid, rest = m_.group(1), m_.group(2) or ""
                if rest == "":
                    m = load_meta(pid); s = settings_of(m)
                    st = status(pid)
                    if st["stage"] == "idle":
                        st["stage"] = m.get("stage", "new")
                    files = {f: os.path.exists(os.path.join(pdir(pid), f)) for f in
                             ("front.png", "side.png", "back.png", "side2.png", "raw.glb", "norm.glb", "rigged.glb")}
                    bones = [(h, t) for _, _, h, t in rig.bone_defs(s["kind"], s["wings"], s["tail"])]
                    labels = {k: rig.LABELS.get(re.sub(r"_[LR]$", "", k), k) + ("(左)" if k.endswith("_L") else "(右)" if k.endswith("_R") else "")
                              for k in rig.all_markers(s["kind"], s["wings"], s["tail"])}
                    return self.send(200, {"meta": m, "status": st, "files": files, "bones": bones, "labels": labels,
                                           "marker_names": rig.all_markers(s["kind"], s["wings"], s["tail"])})
                if rest == "gamezip":
                    gd = os.path.join(pdir(pid), "game")
                    if not os.path.exists(os.path.join(gd, "game.glb")):
                        return self.send(404, {"error": "not found"})
                    import zipfile
                    m = load_meta(pid); nice = re.sub(r"[^0-9A-Za-z_\-]+", "_", m.get("name") or "monster") or "monster"
                    zb = io.BytesIO()
                    with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as z:
                        for fn in ("game.glb", "game_tex.png", "ramp.png", "MonsterForgeToon.shader"):
                            if os.path.exists(os.path.join(gd, fn)):
                                z.write(os.path.join(gd, fn), f"{nice}/{nice}{fn[4:] if fn.startswith('game') else '_' + fn}" if fn.startswith("game") else f"{nice}/{fn}")
                        z.writestr(f"{nice}/README.txt", GAME_README)
                    return self.send(200, zb.getvalue(), "application/zip",
                                     {"Content-Disposition": f"attachment; filename=\"{nice}_game.zip\""})
                if rest == "game.glb":
                    fp = os.path.join(pdir(pid), "game", "game.glb")
                    if not os.path.exists(fp):
                        return self.send(404, {"error": "not found"})
                    return self.send(200, open(fp, "rb").read(), "model/gltf-binary")
                if rest.startswith("file/"):
                    fn = os.path.basename(rest[5:])
                    fp = os.path.join(pdir(pid), fn)
                    if not os.path.exists(fp):
                        return self.send(404, {"error": "not found"})
                    ct = "model/gltf-binary" if fn.endswith(".glb") else "image/png"
                    extra = {}
                    if "download" in urllib.parse.parse_qs(u.query):
                        m = load_meta(pid)
                        nice = re.sub(r"[^0-9A-Za-z_\-]+", "_", m.get("name") or "monster") or "monster"
                        extra["Content-Disposition"] = f"attachment; filename=\"{nice}_rigged.glb\"; filename*=UTF-8''{urllib.parse.quote((m.get('name') or 'monster') + '_rigged.glb')}"
                    return self.send(200, open(fp, "rb").read(), ct, extra)
            self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc(); self.send(500, {"error": str(e)})

    def do_POST(self):
        try:
            p = urllib.parse.urlparse(self.path).path
            if p == "/api/generate":
                j = json.loads(self.body())
                if not j.get("front"):
                    return self.send(400, {"error": "正面の画像が必要です"})
                pid, m = new_project(j.get("name"))
                for k in ("front", "side", "back", "side2"):
                    if j.get(k):
                        open(os.path.join(pdir(pid), k + ".png"), "wb").write(decode_image(j[k]))
                m["gen"] = {"engine": j.get("engine", "pixal3d"), "faces": int(j.get("faces", 200000)), "texres": int(j.get("texres", 2048)),
                            "side_facing": j.get("side_facing", "right"), "seed": j.get("seed"),
                            "candidates": int(j.get("candidates", 3)), "quality": j.get("quality", "careful")}
                m["settings"] = {"kind": j.get("kind", "humanoid"), "wings": bool(j.get("wings")), "tail": bool(j.get("tail")),
                                 "skirt": bool(j.get("skirt")), "yaw": 0, "up": "y", "height": float(j.get("height", 1.7))}
                m["stage"] = "generate"; save_meta(pid, m)
                status(pid, "generate", "順番待ち")
                threading.Thread(target=generate, args=(pid,), daemon=True).start()
                return self.send(200, {"id": pid})
            if p == "/api/import":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                data = self.body()
                if data[:4] != b"glTF":
                    return self.send(400, {"error": "GLB(.glb)ファイルを選んでください"})
                pid, m = new_project(q.get("name", ["imported"])[0])
                open(os.path.join(pdir(pid), "raw.glb"), "wb").write(data)
                m["settings"] = {"kind": q.get("kind", ["humanoid"])[0], "wings": False, "tail": False, "skirt": False, "yaw": 0, "up": "y",
                                 "height": 1.7}
                save_meta(pid, m)
                run_bg(pid, prepare)
                return self.send(200, {"id": pid})
            m_ = re.fullmatch(r"/api/project/([0-9a-f]{12})/texture", p)
            if m_:
                pid = m_.group(1); q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                mi = int(q.get("mat", ["0"])[0]); data = self.body()
                f = os.path.join(pdir(pid), f"edit_mat{mi}.png")
                if q.get("reset"):
                    if os.path.exists(f):
                        os.remove(f)
                    if not RESETTING.get(pid):
                        RESETTING[pid] = True
                        def _re(pid_=pid):
                            time.sleep(1.5)          # let the other texture resets arrive first
                            RESETTING.pop(pid_, None); prepare(pid_, False)
                        run_bg(pid, lambda p_: _re())
                elif data[:8] == b"\x89PNG\r\n\x1a\n":
                    open(f, "wb").write(data)
                else:
                    return self.send(400, {"error": "PNG ではありません"})
                nf = os.path.join(pdir(pid), "norm.glb")
                if os.path.exists(nf):
                    from . import glb as _g
                    nm = _g.read_glb(nf)
                    if q.get("reset"):
                        pass
                    else:
                        sl = tex_slots(nm)
                        if mi in sl:
                            nm.image_bytes[sl[mi]] = data; nm.images[sl[mi]]["mimeType"] = "image/png"
                            _g.write_glb(nf, nm)
                m = load_meta(pid); m["rev_tex"] = m.get("rev_tex", 0) + 1; m.pop("rigged", None)
                if m.get("stage") == "done":
                    m["stage"] = "markers"
                save_meta(pid, m)
                return self.send(200, {"ok": True})
            m_ = re.fullmatch(r"/api/project/([0-9a-f]{12})/(\w+)", p)
            if m_:
                pid, act = m_.groups(); j = json.loads(self.body() or b"{}")
                m = load_meta(pid); s = settings_of(m)
                if act == "settings":
                    regrab = False; reprep = False
                    for k in ("kind", "wings", "tail", "skirt", "yaw", "up", "height", "paint", "newlegs", "mirror", "smooth", "hiface", "look",
                              "animeface", "face_denoise", "face_seed", "paintmode"):
                        if k in j and j[k] != s.get(k):
                            if k in ("paint", "newlegs", "skirt", "smooth", "hiface", "look", "animeface", "face_denoise", "face_seed", "paintmode"):
                                reprep = True
                            else:
                                regrab = True
                            s[k] = j[k]
                            if k in ("kind", "wings", "tail", "skirt"):     # the user's own choice beats the picture reading
                                s.setdefault("user_set", [])
                                if k not in s["user_set"]:
                                    s["user_set"].append(k)
                    if "yaw" in j or "mirror" in j:      # the user turned / flipped the model by hand: trust it for painting too
                        s["yaw_auto"] = s["yaw"]; s["mirror_auto"] = bool(s.get("mirror")); s["yaw_conf"] = 9.0; s.pop("skin", None)
                    if "name" in j:
                        m["name"] = j["name"]
                    save_meta(pid, m)
                    if (regrab or reprep) and os.path.exists(os.path.join(pdir(pid), "raw.glb")):
                        run_bg(pid, prepare, regrab)
                    return self.send(200, {"ok": True, "regrab": regrab})
                if act == "markers":
                    m["markers"] = j["markers"]; save_meta(pid, m); return self.send(200, {"ok": True})
                if act == "autoplace":
                    run_bg(pid, prepare, True); return self.send(200, {"ok": True})
                if act == "rig":
                    if "markers" in j:
                        m["markers"] = j["markers"]; save_meta(pid, m)
                    run_bg(pid, build_rig); return self.send(200, {"ok": True})
                if act == "regenerate":
                    m["gen"]["seed"] = int(time.time()) % 100000; m["stage"] = "generate"; save_meta(pid, m)
                    status(pid, "generate", "順番待ち")
                    threading.Thread(target=generate, args=(pid,), daemon=True).start()
                    return self.send(200, {"ok": True})
                if act == "delete":
                    shutil.rmtree(pdir(pid), ignore_errors=True); return self.send(200, {"ok": True})
            self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc(); self.send(500, {"error": str(e)})


# ------------------------------------------------------------------ comfy process
def start_comfy():
    global COMFY_PROC
    if COMFY.alive() or not CFG.get("start_comfy", True):
        return
    cd = CFG["comfy_dir"]; py = os.path.join(cd, "python_embeded", "python.exe"); main = os.path.join(cd, "ComfyUI", "main.py")
    if not os.path.exists(main):
        print("!! ComfyUI が見つかりません:", cd, "(install.bat を実行してください)")
        return
    if not os.path.exists(py):
        py = sys.executable
    port = urllib.parse.urlparse(CFG["comfy_url"]).port or 8188
    args = [py, "-s", main, "--windows-standalone-build", "--disable-auto-launch", "--port", str(port)] + CFG.get("comfy_args", "").split()
    log = open(os.path.join(ROOT, "comfyui.log"), "ab")
    flags = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW
    COMFY_PROC = subprocess.Popen(args, cwd=cd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    print("ComfyUI を起動しています(ログ: comfyui.log)...")


def _app_browser():
    pf = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    cands = []
    for base in pf:
        if base:
            cands += [os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                      os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")]
    return next((c for c in cands if os.path.exists(c)), None)


def main(window=False):
    os.makedirs(PROJ, exist_ok=True)
    port = int(CFG["port"])
    url = f"http://127.0.0.1:{port}/"
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    except OSError:
        srv = None          # already running: just open another window
    if srv:
        start_comfy()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print("MonsterForge PC:", url)
    exe = _app_browser() if window else None
    try:
        if exe:
            # a window of its own (no address bar / tabs); the app ends when it is closed
            prof = os.path.join(ROOT, ".window")
            w = subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={prof}", "--window-size=1440,920",
                                  "--no-first-run", "--no-default-browser-check", "--disable-features=Translate"])
            w.wait()
            # Edge may hand the window to a helper process: keep running while our profile is in use
            lock = os.path.join(prof, "lockfile")
            while os.path.exists(lock):
                try:
                    os.remove(lock)
                    break
                except OSError:
                    time.sleep(2)
        else:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
            print("(このウィンドウを閉じると終了します)")
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        if COMFY_PROC:
            COMFY_PROC.terminate()
        os._exit(0)


if __name__ == "__main__":
    main()

"""ComfyUI client: builds the official Pixal3D / TRELLIS.2 graphs in API format and runs them."""
import json, os, time, uuid, urllib.request, urllib.parse, urllib.error

# models each workflow needs: (folder, file, url)
HF = "https://huggingface.co/Comfy-Org"
MODELS_COMMON = [
    ("vae", "trellis_2_texture_vae_bf16.safetensors", f"{HF}/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors"),
    ("vae", "trellis_2_shape_vae_bf16.safetensors", f"{HF}/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors"),
    ("clip_vision", "dino_v3_L_naf_fp32.safetensors", f"{HF}/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors"),
    ("background_removal", "birefnet.safetensors", f"{HF}/BiRefNet/resolve/main/background_removal/birefnet.safetensors"),
]
MODELS_SINGLE = [
    ("geometry_estimation", "moge_2_vitl_normal_fp16.safetensors", f"{HF}/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors"),
    ("diffusion_models", "pixal3d_int8_convrot.safetensors", f"{HF}/Pixal3D/resolve/main/diffusion_models/pixal3d_int8_convrot.safetensors"),
]
UPSCALER = ("upscale_models", "RealESRGAN_x4plus_anime_6B.pth",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth")
ANIME_CKPT = ("checkpoints", "animagine-xl-4.0-opt.safetensors",
              "https://huggingface.co/cagliostrolab/animagine-xl-4.0/resolve/main/animagine-xl-4.0-opt.safetensors")
ANIME_CN = ("controlnet", "xinsir_union_promax.safetensors",
            "https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model_promax.safetensors")
FACE_POS = ("solo, portrait, face focus, looking at viewer, anime screenshot, anime coloring, cel shading, flat color, "
            "clean lineart, 3d game character, game cg, smooth skin, simple shading, sharp eyes, detailed eyes, "
            "masterpiece, high score, great score, absurdres")
FACE_NEG = ("lowres, sketch, pencil, colored pencil, traditional media, watercolor, painting, paper texture, grain, noise, "
            "hatching, blurry, jpeg artifacts, bad anatomy, extra eyes, deformed, worst quality, low quality, signature, text")
MODELS_TRELLIS = [
    ("diffusion_models", "trellis_2_int8_convrot.safetensors", f"{HF}/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors"),
]
MODELS_MULTI = [
    ("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors", f"{HF}/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors"),
]


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, base="http://127.0.0.1:8188", root=None):
        self.base = base.rstrip("/"); self.root = root; self._info = None

    def _req(self, path, data=None, ctype="application/json", timeout=60):
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": ctype} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise ComfyError(f"ComfyUI {e.code}: {body[:1500]}")

    def alive(self):
        try:
            self._req("/system_stats", timeout=3); return True
        except Exception:
            return False

    def stats(self):
        return json.loads(self._req("/system_stats", timeout=5))

    def missing_nodes(self, api):
        info = json.loads(self._req("/object_info", timeout=120))
        return sorted({n["class_type"] for n in api.values() if n["class_type"] not in info})

    def upload(self, png_bytes, name):
        b = "----mf" + uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + png_bytes + \
            f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{b}--\r\n".encode()
        r = json.loads(self._req("/upload/image", body, f"multipart/form-data; boundary={b}"))
        return (r["subfolder"] + "/" + r["name"]) if r.get("subfolder") else r["name"]

    # ------------------------------------------------------------ graphs (API format of the official templates
    #   "Pixal3D & TRELLIS.2: Image to Model" and "Pixal3D: Multi Views to 3D", Comfy-Org/workflow_templates, MIT)
    # sampling steps: (structure, shape, upsample, texture). The templates use the fast set; the default here
    # is the careful one (more steps = cleaner, more stable shapes - limbs in the right place - at ~2x the time)
    STEPS = {"fast": (12, 20, 12, 12), "careful": (24, 32, 20, 20)}

    @staticmethod
    def _shared(cond_pos, cond_neg, model_for_tex, faces, texres, seed, quality="careful"):
        def L(n, s=0):
            return [str(n), s]
        sd = int(seed or 0)
        st_struct, st_shape, st_up, st_tex = Comfy.STEPS.get(quality, Comfy.STEPS["careful"])
        g = {
            "3": ("KSampler", dict(cfg=7.5, denoise=1, latent_image=L(87), model=L(108), negative=cond_neg, positive=cond_pos,
                                   sampler_name="euler", scheduler="normal", seed=56 + sd, steps=st_struct)),
            "12": ("KSampler", dict(cfg=1, denoise=1, latent_image=L(98, 2), model=model_for_tex, negative=L(98, 1), positive=L(98, 0),
                                    sampler_name="euler", scheduler="normal", seed=43 + sd, steps=st_tex)),
            "15": ("CLIPVisionLoader", dict(clip_name="dino_v3_L_naf_fp32.safetensors")),
            "18": ("KSampler", dict(cfg=7.5, denoise=1, latent_image=L(91, 2), model=L(126), negative=L(91, 1), positive=L(91, 0),
                                    sampler_name="euler", scheduler="normal", seed=42 + sd, steps=st_shape)),
            "23": ("KSampler", dict(cfg=7.5, denoise=1, latent_image=L(94, 2), model=L(126), negative=L(94, 1), positive=L(94, 0),
                                    sampler_name="euler", scheduler="simple", seed=42 + sd, steps=st_up)),
            "87": ("EmptyTrellis2LatentStructure", dict(batch_size=1)),
            "91": ("Trellis2ShapeStage", dict(negative=cond_neg, positive=cond_pos, voxel=L(119))),
            "92": ("VaeDecodeShapeTrellis", dict(samples=L(23), vae=L(117))),
            "93": ("VaeDecodeTextureTrellis", dict(samples=L(12), shape_subdivides=L(92, 1), vae=L(118))),
            "94": ("Trellis2UpsampleStage", dict(negative=L(91, 1), positive=L(91, 0), shape_latent=L(18), target_resolution=1536, vae=L(117))),
            "98": ("Trellis2TextureStage", dict(negative=L(94, 1), positive=L(94, 0), shape_latent=L(23))),
            "108": ("ModelSamplingSD3", dict(model=L(125), shift=5)),
            "117": ("VAELoader", dict(vae_name="trellis_2_shape_vae_bf16.safetensors")),
            "118": ("VAELoader", dict(vae_name="trellis_2_texture_vae_bf16.safetensors")),
            "119": ("VaeDecodeStructureTrellis2", dict(resolution="32", samples=L(3), vae=L(117))),
            "125": ("RescaleCFG", dict(model=L(199), multiplier=0.7)),
            "126": ("RescaleCFG", dict(model=L(279), multiplier=0.5)),
            "147": ("BakeTextureFromVoxel", dict(mesh=L(196), reference_mesh=L(92), texture_size=L(288), voxel_colors=L(93))),
            "164": ("PreviewImage", dict(images=L(147, 0))),
            "186": ("DecimateMesh", dict(mesh=L(241), placement_mode="midpoint", target_face_count=int(faces))),
            "193": ("LoadBackgroundRemovalModel", dict(bg_removal_name="birefnet.safetensors")),
            "196": ("UnwrapMesh", dict(mesh=L(238), padding=1, resolution=L(288), segmenter="pec", weld_distance=0.0002)),
            "199": ("CFGOverride", dict(cfg=1, end_percent=1, model=model_for_tex, start_percent=0.667)),
            "202": ("GetMeshInfo", dict(mesh=L(92))),
            "207": ("PreviewImage", dict(images=L(147, 1))),
            "208": ("PreviewImage", dict(images=L(147, 2))),
            "210": ("ApplyTextureToMesh", dict(base_color=L(164), mesh=L(196), metallic=L(207), normal_map=L(226), occlusion=L(235), roughness=L(208))),
            "224": ("BakeNormalMapFromMesh", dict(cage_distance=0.05, high_poly=L(241), ignore_backfaces=True, low_poly=L(196), resolution=min(2048, int(texres)))),
            "226": ("PreviewImage", dict(images=L(224))),
            "233": ("BakeAmbientOcclusion", dict(bias=0.01, high_poly=L(241), low_poly=L(196), max_distance=0.71, resolution=1024, samples=64, strength=1)),
            "235": ("PreviewImage", dict(images=L(233))),
            "238": ("MeshSmoothNormals", dict(crease_angle=180, mesh=L(186))),
            "241": ("RemeshMesh", {"band": 1, "drop_small_components": 0.01, "fix_poles": False, "mesh": L(202), "precluster_max_verts": 20000000,
                                   "project_back": 0, "resolution": 768, "sign_mode": "solid", "sign_mode.fill": 20, "sign_mode.qef": False,
                                   "smooth_iters": 20}),
            "260": ("MeshSmoothNormals", dict(crease_angle=180, mesh=L(210))),
            "279": ("CFGOverride", dict(cfg=1, end_percent=1, model=model_for_tex, start_percent=0.769)),
            "285": ("MeshToFile3D", dict(mesh=L(260))),
            "288": ("PrimitiveInt", dict(value=int(texres))),
            "322": ("Save3DAdvanced", dict(filename_prefix="3d/MonsterForge", height=1024, model_3d=L(285), viewport_state="", width=1024)),
        }
        return g

    @staticmethod
    def _api(g):
        return {k: {"class_type": c, "inputs": ins, "_meta": {"title": c}} for k, (c, ins) in g.items()}

    def graph_single(self, image_name, engine="pixal3d", faces=150000, texres=2048, seed=None, quality="careful"):
        L = lambda n, s=0: [str(n), s]
        g = self._shared(L(314), L(315), L(318), faces, texres, seed, quality)
        g.update({
            "40": ("UNETLoader", dict(unet_name="trellis_2_int8_convrot.safetensors", weight_dtype="default")),
            "55": ("LoadMoGeModel", dict(model_name="moge_2_vitl_normal_fp16.safetensors")),
            "56": ("MoGeInference", dict(apply_mask=True, batch_size=4, force_projection=True, fov_x_degrees=0, image=L(302), moge_model=L(55),
                                         refine_steps=3, resolution_level=9)),
            "122": ("LoadImage", dict(image=image_name)),
            "192": ("RemoveBackground", dict(bg_removal_model=L(193), image=L(122))),
            "242": ("MoGeGeometryToFOV", dict(axis="horizontal", moge_geometry=L(56), unit="degrees")),
            "248": ("ComfySwitchNode", dict(on_false=L(122, 1), on_true=L(192), switch=True)),
            "298": ("Pixal3DConditioning", dict(camera_angle_x=L(242), clip_vision_model=L(15), image=L(302))),
            "299": ("Trellis2Conditioning", dict(clip_vision_model=L(15), image=L(302))),
            "302": ("PreviewImage", dict(images=L(312))),
            "303": ("MaskPreview", dict(mask=L(248))),
            "312": ("ImageCropToMask", dict(background="#000000", grow_mask=0, height=1024, images=L(122), masks=L(303), pad_factor=1.1, width=1024)),
            "314": ("ComfySwitchNode", dict(on_false=L(298, 0), on_true=L(299, 0), switch=L(316))),
            "315": ("ComfySwitchNode", dict(on_false=L(298, 1), on_true=L(299, 1), switch=L(316))),
            "316": ("PrimitiveBoolean", dict(value=(engine == "trellis2"))),
            "318": ("ComfySwitchNode", dict(on_false=L(319), on_true=L(40), switch=L(316))),
            "319": ("UNETLoader", dict(unet_name="pixal3d_int8_convrot.safetensors", weight_dtype="default")),
        })
        return self._api(g)

    def graph_multi(self, views, faces=150000, texres=2048, seed=None, quality="careful"):
        """views: {'front','left','back','right'} -> uploaded names of pictures that are ALREADY framed together
        (frame_views: same scale and the same body axis in every view, black background).
        Slot convention of Pixal3DMultiViewConditioning (ComfyUI nodes_trellis2.py, Z-up orbit rig):
        'left' = camera on the creature's left (it faces LEFT in the picture), 'right' = it faces RIGHT.
        The views must not be cropped one by one: the node needs the same scale in every view."""
        L = lambda n, s=0: [str(n), s]
        g = self._shared(L(324, 0), L(324, 1), L(319), faces, texres, seed, quality)
        g["319"] = ("UNETLoader", dict(unet_name="pixal3d_multiview_int8_convrot.safetensors", weight_dtype="default"))
        cond = {"clip_vision_model": L(15), "fov": 20}
        nid = 400
        for v in ("front", "left", "back", "right"):
            if not views.get(v):
                continue
            g[str(nid)] = ("LoadImage", dict(image=views[v]))
            cond[v] = L(nid); nid += 1
        g["324"] = ("Pixal3DMultiViewConditioning", cond)
        return self._api(g)

    def _run_image(self, api, timeout=900):
        r = json.loads(self._req("/prompt", json.dumps({"prompt": api, "client_id": uuid.uuid4().hex}).encode()))
        pid = r["prompt_id"]; t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(1)
            h = json.loads(self._req(f"/history/{pid}"))
            if pid not in h:
                continue
            if h[pid].get("status", {}).get("status_str") == "error":
                raise ComfyError("ComfyUIで失敗しました")
            for out in h[pid].get("outputs", {}).values():
                for it in out.get("images", []):
                    qs = urllib.parse.urlencode({"filename": it["filename"], "subfolder": it.get("subfolder", ""), "type": it.get("type", "output")})
                    return self._req("/view?" + qs, timeout=300)
        raise ComfyError("時間切れ")

    def upscale(self, png_bytes, name):
        """x4 anime upscaler (Real-ESRGAN) -> PNG bytes"""
        up = self.upload(png_bytes, name)
        api = {"1": {"class_type": "LoadImage", "inputs": {"image": up}},
               "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": UPSCALER[1]}},
               "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
               "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "mf_x4"}}}
        return self._run_image(api)

    def anime_face(self, face_png, line_png, name, seed=1, denoise=0.5, extra_tags=""):
        """img2img of the face crop with Animagine XL + anime-lineart ControlNet: same face, clean anime-game finish"""
        a = self.upload(face_png, name + "_src.png"); b = self.upload(line_png, name + "_line.png")
        pos = (extra_tags + ", " if extra_tags else "") + FACE_POS
        api = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ANIME_CKPT[1]}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": pos}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": FACE_NEG}},
            "4": {"class_type": "LoadImage", "inputs": {"image": a}},
            "5": {"class_type": "LoadImage", "inputs": {"image": b}},
            "6": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": ANIME_CN[1]}},
            "7": {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["6", 0], "type": "canny/lineart/anime_lineart/mlsd"}},
            "8": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["2", 0], "negative": ["3", 0], "control_net": ["7", 0],
                                                                       "image": ["5", 0], "strength": 1.0, "start_percent": 0.0,
                                                                       "end_percent": 1.0, "vae": ["1", 2]}},
            "9": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
            "10": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["9", 0],
                                                        "seed": int(seed), "steps": 26, "cfg": 5.0, "sampler_name": "euler_ancestral",
                                                        "scheduler": "normal", "denoise": float(denoise)}},
            "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}},
            "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "mf_animeface"}},
        }
        return self._run_image(api, timeout=1800)

    def remove_background(self, png_bytes, name, on_status=print):
        """BiRefNet foreground mask for a picture without transparency -> PNG (white = creature)"""
        up = self.upload(png_bytes, name)
        api = {"1": {"class_type": "LoadImage", "inputs": {"image": up}},
               "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
               "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
               "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
               "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "mf_mask"}}}
        r = json.loads(self._req("/prompt", json.dumps({"prompt": api, "client_id": uuid.uuid4().hex}).encode()))
        pid = r["prompt_id"]; t0 = time.time()
        while time.time() - t0 < 600:
            time.sleep(1)
            h = json.loads(self._req(f"/history/{pid}"))
            if pid not in h:
                continue
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise ComfyError("背景の切り抜きに失敗しました")
            for out in h[pid].get("outputs", {}).values():
                for it in out.get("images", []):
                    qs = urllib.parse.urlencode({"filename": it["filename"], "subfolder": it.get("subfolder", ""), "type": it.get("type", "output")})
                    return self._req("/view?" + qs, timeout=120)
        raise ComfyError("背景の切り抜きが時間切れ")

    # ------------------------------------------------------------ run
    def run(self, api, on_status=print, timeout=3600):
        t0 = time.time()
        cid = uuid.uuid4().hex
        r = json.loads(self._req("/prompt", json.dumps({"prompt": api, "client_id": cid}).encode()))
        if r.get("node_errors"):
            raise ComfyError("ワークフローのエラー: " + json.dumps(r["node_errors"], ensure_ascii=False)[:1500])
        pid = r["prompt_id"]
        while time.time() - t0 < timeout:
            time.sleep(2)
            q = json.loads(self._req("/queue"))
            running = any(x[1] == pid for x in q.get("queue_running", []))
            on_status(f"{'生成中' if running else '順番待ち'} {int(time.time() - t0)} 秒")
            h = json.loads(self._req(f"/history/{pid}"))
            if pid not in h:
                continue
            h = h[pid]; st = h.get("status", {})
            if st.get("status_str") == "error":
                msg = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                d = msg[-1][1] if msg else {}
                raise ComfyError(f"ComfyUIで失敗: {d.get('node_type', '')} {d.get('exception_message', '')}".strip())
            if not st.get("completed", True) and "outputs" not in h:
                continue
            files = []

            def scan(x):
                if isinstance(x, dict):
                    fn = x.get("filename") or x.get("file") or ""
                    if isinstance(fn, str) and fn.lower().endswith(".glb"):
                        files.append(x)
                    for v in x.values():
                        scan(v)
                elif isinstance(x, list):
                    for v in x:
                        scan(v)
                elif isinstance(x, str) and x.lower().endswith(".glb"):
                    files.append({"filename": os.path.basename(x.replace("\\", "/")), "subfolder": os.path.dirname(x.replace("\\", "/")), "type": "output"})
            scan(h.get("outputs", {}))
            for it in files[::-1]:
                try:
                    qs = urllib.parse.urlencode({"filename": it.get("filename") or it.get("file"), "subfolder": it.get("subfolder", ""),
                                                 "type": it.get("type", "output")})
                    return self._req("/view?" + qs, timeout=300)
                except Exception:
                    pass
            # fall back to the newest .glb in ComfyUI/output
            if self.root:
                best = None
                for dp, _, fs in os.walk(os.path.join(self.root, "output")):
                    for f in fs:
                        if f.lower().endswith(".glb"):
                            p = os.path.join(dp, f); mt = os.path.getmtime(p)
                            if mt >= t0 - 5 and (best is None or mt > best[0]):
                                best = (mt, p)
                if best:
                    return open(best[1], "rb").read()
            raise ComfyError("生成は終わりましたが .glb が見つかりません")
        raise ComfyError("時間切れ")

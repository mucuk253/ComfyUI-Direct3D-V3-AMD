import gc
import os

import numpy as np
import torch
import trimesh
from PIL import Image, ImageOps

import comfy.model_management as mm
import folder_paths
from comfy_api.latest import Types

from . import back_detail

CATEGORY = "Direct3D-V3 AMD"
NONE = "(none)"


def free():
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()


def to_trimesh(mesh):
    m = trimesh.Trimesh(mesh.vertices[0].cpu().numpy(), mesh.faces[0].cpu().numpy(), process=False)
    m.merge_vertices()
    return m


class A3DOptionalImage:
    CATEGORY, FUNCTION = CATEGORY, "load"
    RETURN_TYPES = ("IMAGE", "MASK")

    @classmethod
    def INPUT_TYPES(s):
        root = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(root) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
        return {"required": {"image": ([NONE] + files, {"image_upload": True}), "bg_model": ("BACKGROUND_REMOVAL",)}}

    @classmethod
    def IS_CHANGED(s, image, bg_model=None):
        return NONE if image == NONE else os.path.getmtime(folder_paths.get_annotated_filepath(image))

    @classmethod
    def VALIDATE_INPUTS(s, image):
        return True

    def load(self, image, bg_model):
        if image == NONE:
            return (None, None)
        im = ImageOps.exif_transpose(Image.open(folder_paths.get_annotated_filepath(image))).convert("RGB")
        t = torch.from_numpy(np.asarray(im, np.float32) / 255.0)[None]
        return (t, bg_model.encode_image(t, image_size=1024))


class A3DFreeVRAM:
    CATEGORY, FUNCTION = CATEGORY, "run"
    RETURN_TYPES = ("MESH",)

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"mesh": ("MESH",)}}

    def run(self, mesh):
        mm.unload_all_models()
        free()
        return (mesh,)


class A3DBackDetail:
    CATEGORY, FUNCTION = CATEGORY, "run"
    RETURN_TYPES = ("MESH",)

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "coarse": ("MESH",), "refined": ("MESH",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1}),
            "sharpness": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.1})}}

    def run(self, coarse, refined, strength, sharpness):
        out, info = back_detail.merge(to_trimesh(coarse), to_trimesh(refined), strength, sharpness=sharpness)
        print(f"[BackDetail] alignment error {info['fit_error'] * 100:.2f}%, vertices changed {info['processed']:,}")
        if info["fit_error"] > 0.01:
            print("[BackDetail] WARNING: the two meshes do not align well")
        return (Types.MESH(torch.from_numpy(np.array(out.vertices, np.float32))[None],
                           torch.from_numpy(np.array(out.faces, np.int64))[None]),)


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (A3DOptionalImage, A3DFreeVRAM, A3DBackDetail)}
NODE_DISPLAY_NAME_MAPPINGS = {"A3DOptionalImage": "Optional Image + Mask", "A3DFreeVRAM": "Free VRAM",
                              "A3DBackDetail": "Back Detail Merge"}

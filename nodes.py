import gc
import os

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_management as mm
import folder_paths

CATEGORY = "Direct3D-V3 AMD"
NONE = "(none)"


def free():
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()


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


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (A3DOptionalImage, A3DFreeVRAM)}
NODE_DISPLAY_NAME_MAPPINGS = {"A3DOptionalImage": "Optional Image + Mask", "A3DFreeVRAM": "Free VRAM"}

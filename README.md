# ComfyUI Direct3D-V3 AMD

Image to 3D (geometry only) on AMD GPUs: **VecShape → Direct3D-V3**.

![VecShape vs Direct3D-V3 comparison](comparison.jpg)

*Same input image. Right: VecShape coarse mesh. Left: after Direct3D-V3 refinement (normal view).*

## Status

Developed on a single machine: RX 9070 XT 16 GB, Windows 11, PyTorch 2.14.0+rocm10.1.0. Other hardware is untested. This packaged, English version has not yet been run end to end inside ComfyUI. Treat it as experimental.

## Default settings and more detail

The workflow uses VecShape at 70 steps and Direct3D-V3 at 1024 resolution with 15 steps.

For finer detail, set resolution to 1536 in the Direct3D-V3 refine node. It takes much longer (on the RX 9070 XT the 1536 stage alone took about 5.5 minutes even at 8 steps) and needs more VRAM.

## Nodes

- **Optional Image + Mask:** reference views that may stay (none).
- **Free VRAM:** unloads models between stages.

## Install

1. Install ROCm PyTorch and ComfyUI in a venv.
2. In `custom_nodes`:

```
git clone https://github.com/mucuk253/ComfyUI-Direct3D-V3-AMD
git clone https://github.com/DohmBoy64Bit/VecShape-ComfyUI-nodes-AMD ComfyUI-VecShape
git clone https://github.com/visualbruno/ComfyUI-Direct3D-V3
```

3. Follow the VecShape README to prepare the `VecShape_int8` weights.
4. Patch and build Direct3D-V3 (needs Visual Studio Build Tools; use an "x64 Native Tools Command Prompt" with the venv activated):

```
cd ComfyUI-Direct3D-V3
git checkout e83a652b2301052b7113f83fd037c57f883fed78
git apply ..\ComfyUI-Direct3D-V3-AMD\patches\direct3d-v3-amd.patch
pip install -r requirements.txt
..\ComfyUI-Direct3D-V3-AMD\patches\build_windows.bat
```

5. Put `birefnet.safetensors` in `models/background_removal`.
6. Drag `workflows/direct3d-v3_image_to_3d.json` onto the canvas.

## Credits

VecShape (DreamTech) and its AMD nodes (DohmBoy64Bit); Direct3D-V3 (DreamTech) and its ComfyUI nodes (visualbruno). The patch modifies MIT-licensed code; keep the upstream license notices.

## Model licenses

No weights are included. DINOv3, BiRefNet and the other models have their own terms. Check them before commercial use.

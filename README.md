# GTNodes for ComfyUI
A bundle of nodes with different purposes. More info below. Some of those nodes (`SamplerCustomAdvancedEfficient`, `MultiLoraLoader`, ...) exist as an alternative to comfyui's subgraphs, where sometimes the widget values are not passed correctly inside. Some nodes use parts of other auhors nodes, more info below/in the credits.

### Updates:
- 22/12/2026:
  - Add `SigmaSync LoraLoaderModelOnly (GTNodes)` (same as `Multi Lora Loader Advanced` but for a single lora);
  - Fix: save vram by merging calls to same lora into a single call;
  - Add console message with scheduled lora's strenghts;
  - Add `sigma_sync_lora.py` from Sigma-Sync-Lora since it's repo is no longer available;
  - Add commented out original sigma_sync_lora node in `models.py`'s nodes list (to use it uncomment it);
  - Add console error message for sigma_sync_lora's unsopported loras.
- 11/12/2026: Added support for flux2's [taef2](https://huggingface.co/madebyollin/taef2/blob/main/taef2.safetensors), using ComfyUI's merged [13496](https://github.com/Comfy-Org/ComfyUI/pull/13496).
- 4/12026:
  - Merged `taeh3` in the native [`taehv`](https://github.com/Comfy-Org/ComfyUI/blob/46cae1dcdc9aa948ab48af9a894005fb48956f70/comfy/taesd/taehv.py#L125) preview method based on [madebyollin](https://github.com/madebyollin/taehv);
  - Added support for madebyollin's [taes](https://github.com/madebyollin/taehv/tree/main/safetensors);
  - Added `CustomTaeHVPreviewMethod` node to set preview variables, based on the model/tae used;
  - Copied videohelpersuite animated preview interface method. Videohelpersuite is no longer required.
- 17/11/2026: Added `taeh3_image` preview method.
- 13/11/2026: Added standalone `Pad Image GT` node from ComfyUI-Diffusers-Image-Outpaint.
- 10/11/2026: Converted `H3 Tiled Sampler Custom Advanced` into `H3 Tiled Sampler Custom Advanced (Efficient)`.
- 8/11/2026: Added `taeh3` preview method and `H3 Tiled Sampler Custom Advanced` node.
- 31/08/2026: Added `MultiLoraLoader` and `MultiLoraLoaderAdvanced`.
- 26/08/2026:
  - Updated `SamplerCustomAdvancedEfficient`: model input is now optional. Added audio decode option. Added option to disable cfg and negative inputs to slightly slim down the ui.
  - Linked `ScheduledCfgGuiderClass` to `CFGGuider`, and removed now redundant functions.
- Updated `SamplerCustomAdvancedEfficient` to work through comfyui `Sampler Custom Advanced` to support LTXV combined latent and future comfyui updates.
- Added `ScheduledCfgGuider`, `CFGFloatListScheduler` (taken from my Wan-TimeToMove) to support higher cfg values at first steps without needing Wan-TimeToMove.
- Removed redundant nodes.

### Download
To install ComfyUI-GTNodes, follow these steps:
- Go in the ComfyUI `custom_nodes` folder, then download the repository or clone it here: `git clone https://github.com/GiusTex/ComfyUI-GTNodes`.
- Optional: install [ComfyUI-SigmaSync](https://github.com/capitan01R/ComfyUI-SigmaSync-LoRA#installation) if you want to use `Multi Lora Loader Advanced`.
- Optional: download kijai's [taeh3 tiny vae](https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3.safetensors) in `models/vae_approx` to use `taehv` video/image preview method with MiniMax-H3;
- Optional: download kijai's [taeh3 image tiny vae](https://huggingface.co/Kijai/MiniMax-H3-TAE/blob/main/vae_approx/taeh3_image.safetensors) in `models/vae_approx` to use `taeh3_image` single image preview method with MiniMax-H3-Image;
- Optional: download one of madebyollin's [taes](https://github.com/madebyollin/taehv/tree/main/safetensors) in `models/vae_approx` to use it/them with `taehv` preview method with most of the image/video models;
- Restart ComfyUI.

### Nodes:
**Multi Lora Loader**

<img width="209" height="139" alt="Multi Lora Loader" src="https://github.com/user-attachments/assets/8f33a184-d276-49f3-ad15-8a4f58e959ea" />

- A simple wrapper around comfyui's `Load Lora` node to load multiple LoRAs.
- **Warning**: changing number of loras resets the values, I suggest to start with 3-4 loras and leave `None` in the unused slots.
- As mentioned above, widgets with `None` are skipped.

**Multi Lora Loader Advanced**

<img width="747" height="243" alt="Multi Lora Loader Advanced" src="https://github.com/user-attachments/assets/dd658b8b-d4c7-4538-9845-bd9d1f3debcb" />

- A wrapper around `Multi Lora Loader` and a simpler version of [`ComfyUI-SigmaSync-LoRA`](https://github.com/capitan01R/ComfyUI-SigmaSync-LoRA#installation), to specify just when to start or end the use of each lora. As you may imagine, the node requires [ComfyUI-SigmaSync](https://github.com/capitan01R/ComfyUI-SigmaSync-LoRA#installation).
- Leave `end_at_step`: `-1` to apply the lora's strength until the last step.
- The sigmas required are the same ones you pass to `SamplerCustomAdvanced`.
- As for `Multi Lora Loader`, widgets with `None` are skipped, and changing number of loras **resets the values**. I suggest to start with number of loras: 3 and leave `None` in the unused slots.
- If one same lora is called more times and has strenghts on one (or more) overlapping step(s), they get summed; example:
  | lora name | start_step | end_step | strength |
  | ----- | ----- | ----- | ----- |
  | lora1 | 0 | 1 | 1.0 |
  | lora1 | 0 | -1 | 0.6 |
  
   Result: At step 1, lora1 has strenght 1.6

_How it works_:

- Instead of specifying different strengths at different steps or setting manually their list manually, the node forces the [`explicit curve`](https://github.com/GiusTex/ComfyUI-GTNodes/blob/add-multiloraloader-and-multiloraloaderadvanced/nodes/models.py#L138) and builds the `strengths_list` with a list of zeros, then it applies the lora's strength at the specified steps.
- If no sigmas are provided the node falls back to the `Multi Lora Loader` node, otherwise it applies each strenght at specified steps to the corresponding loras.

**Custom TaeHV Preview Method**:

<img width="252" height="189" alt="image" src="https://github.com/user-attachments/assets/3013a896-3e30-4334-905d-dcc6a68ff983" />

You can set here:
- `max_preview_res`: 1024;
- `fps`: default at 8;
- `tae_to_use`: auto/select_manually, default: auto. With "select_manually", `tae_name` widget shows up (to tell the truth, "auto" seems to work only with kijai, while when ComfyUI needs to detect madebyollin's taes it struggles). When auto detection fails (before the generation starts) an error message is printed in the console;
- `source`: madebyollin/kijai, default: kijai.

**Sampler Custom Advanced (Efficient)**:

<img width="294" height="472" alt="image" src="https://github.com/user-attachments/assets/372b3a56-4eec-4922-869e-1a1f90345f69" />

An edit of efficiency-nodes's `ksampler adv. (eff.)` to let it accept custom samplers, schedulers (sigmas) and guiders through comfyui `Sampler Custom Advanced` and other native nodes.
Supports:
- internal slicing of the sigmas, useful for multi-stage sampling;
- use of only positive, useful when sampling with cfg 1 and/or the negative isn't required;
- use of optional custom samplers, schedulers and guiders. Connect and use them, or bypass/leave their input slots empty to use the corresponding default widgets. Default guiders: `CFG Guider` when `use_cfg` is `True`, `Basic Guider` when `False`.
- Decoding of images/audio, when one or both are available (the node auto-checks what is available in the latent).
- Embedded animated preview for most image/video models, using `taehv` preview method. You can set `max_preview_res` (only greater inputs will be resized), `fps`, `tae_to_use` (auto/manual), `source` in `CustomTaeHVPreviewMethod` node.

  Requires at least one of kijai/madebyollin's taes in `models/vae_approx`, you can find them in the download info [here](https://github.com/GiusTex/ComfyUI-GTNodes#download).

  Decoding the preview stops the sampler for some seconds. Decode tests (on a rtx 3060 12gb):

  - video of 8 seconds, size of 448x704: the sampler stopped each step for 1.3 seconds;
  - video of 8 seconds, size of 576x832: the sampler stopped each step for 2.1 seconds.

  TIP: kijai's taeh3_image tae is built supporting decoding of large previews, but preview decode time is actually saved only when the image's resolution is one of the following values: 2048, 4096, 8192. Above/under those, the 3 tae's exit-heads do not activate, so setting `max_preview_res` as one the above values is suggested.
  
**H3 Tiled Sampler Custom Advanced (Efficient)**:

<img width="282" height="427" alt="image" src="https://github.com/user-attachments/assets/dbedca5e-7fb4-4e01-bcae-35ea8ee3d962" />

An edit of was-node-suite-comfyui's `H3 Tiled Sampler`, to let it accept custom sigmas, useful if you have lightx loras that require custom sigmas, like MiniMax H3 HyperFlow model/lora.

Requires an H3 latent dict (image/video + audio), and works both with a single image or a video, check `Sampler Custom Advanced (Efficient)` for more info.

To use `taehv` preview method, as said in the previous node, one of kijai's taes is required in `models/vae_approx`; more info above.

This tiled sampler is useful if you upscaled an image/video, for example with the ComfyUI's native `MiniMax H3 Latent Upscale With Model` node (example upscale model in "Suggested resources"), the sampler then returns a dict, so you have to use `Separate AV Latent` node to get the video.

**Pad Image GT**:

<img width="293" height="364" alt="image" src="https://github.com/user-attachments/assets/e38b6fd1-b40a-4dd0-b25b-a5278605e897" />

Standalone node to pad images from my other repository ComfyUI-Diffusers-Image-Outpaint based on fffiloni.

**Scheduled CFG Guider** (with its **CFG Float List Scheduler**):

<img width="378" height="221" alt="Scheduled Cfg Guider" src="https://github.com/user-attachments/assets/821528e5-49b3-4016-bce9-b6d49f885136" />

(*Deprecated*, although they still work; I advice to use comfyui's native `CFG Override`). Scheduled CFG Guider, anyway, let you decide what cfg to apply at each step through a list of floats connected to the cfg input. Based on kijai nodes.

### Suggested resources:
- [`flowmatch scheduler`](https://github.com/BigStationW/flowmatch_scheduler-comfyui): useful with video models using lightx loras;
- P-H3-Image-Comfy's [image vae](https://huggingface.co/PrunaAI/P-H3-Image-Comfy/blob/main/vae/p-h3-image_vae_int8_convrot.safetensors);
- custom MiniMax H3 [image vae](https://huggingface.co/Mamad8/MiniMax-H3-Image-VAE/blob/main/minimax_h3_t1_image_vae_step1597.safetensors);
- [minimax_h3_latent_upscaler_3d](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/09592c6221ec95cc8e0fae67842e34926c4e668b/minimax_h3_latent_upscaler_3d_bf16.safetensors).

### Credits:
- jags111/efficiency-nodes-comfyui, whose [`KSampler Adv (Efficient)`](https://github.com/jags111/efficiency-nodes-comfyui/blob/main/efficiency_nodes.py#L2208) was the base for the `Sampler Custom Advanced (Efficient)`;
- WASasquatch/was-node-suite-comfyui, for his [`H3TiledSampler`](https://github.com/WASasquatch/was-node-suite-comfyui/blob/cc9e1fb34155086c094209b8c7793c382b4f8d0a/nodes/sampling/h3_tiled_sampler.py#L78) and his 3 modules (h3_low_vram.py, h3_tiles.py, preview.py) which still fills most of the `H3 Tiled Sampler Custom Advanced`;
- jlucasmcrell/ComfyUI-H3-Multishot, whose [`_build_decoder`](https://github.com/jlucasmcrell/ComfyUI-H3-Multishot/blob/d7d197709fc93c1afb125e3db1dfd4ac0ae28c60/h3_tae_decode.py#L20) is used to build the taeh3 decoder;
- Kosinkadink/ComfyUI-VideoHelperSuite, whose `decode_latent_to_preview_image` and `process_previews` are patched from ([link](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite/blob/main/videohelpersuite/latent_preview.py#L18));
- capitan01R/[ComfyUI-SigmaSync-LoRA](https://github.com/capitan01R/ComfyUI-SigmaSync-LoRA) for his lora weight scheduling method based on sigmas;
- Claude for helping creating and debugging the code.

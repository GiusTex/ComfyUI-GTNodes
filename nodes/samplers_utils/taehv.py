import os
import io
import torch
import torch.nn.functional as F

import comfy.utils
import folder_paths
from comfy.taesd.taehv import TAEHV
from comfy.taesd.taesd import DecoderFlux2, TAESD
import comfy.model_management as mm
from latent_preview import preview_to_image, LatentPreviewer, TAESDPreviewerImpl

import struct
from server import PromptServer, BinaryEventTypes
from threading import Thread

from ..samplers_utils.taeh3 import _TaeH3Net
from ..samplers_utils.config import TAEHV_PREVIEW_CONFIG

serv = PromptServer.instance

class TaeHVPreviewer(TAESDPreviewerImpl):
    def decode_latent_to_preview(self, x0):
        if TAEHV_PREVIEW_CONFIG["length"] > 1: # video with T
            x_sample = self.taesd.decode(x0)[0, :, 0] # C,H,W
        else:
            x_sample = self.taesd.decode(x0)[0] # C,H,W

        x_sample = x_sample.movedim(0, -1) # H,W,C
        return preview_to_image(x_sample)
    
    def decode_latent_to_preview_image(self, preview_format, x0):
        if x0.ndim == 5:
            #Keep batch major
            x0 = x0.movedim(2,1)
            x0 = x0.reshape((-1,)+x0.shape[-3:]) # [B*T,C,H,W]

        # Set activation params and save vram
        if TAEHV_PREVIEW_CONFIG["source"] == "kijai":
            p = next(self.taesd.parameters())
            x0 = x0.to(device=p.device, dtype=p.dtype)

        return ("JPEG", self.decode_latent_to_preview(x0), TAEHV_PREVIEW_CONFIG["max_preview_res"])


# WrappedPreviewer from Kosinkadink/ComfyUI-VideoHelperSuite
# patched to support taehv decoding and custom preview_size
class AnimatedTAEHVPreviewer(LatentPreviewer):
    def __init__(self, taehv, rate=8, max_res=1024, num_frames=1, source="kijai"):
        self.first_preview = True
        self.last_time = 0
        self.c_index = 0
        self.taehv = taehv
        self.rate = rate
        self.max_res = max_res
        self.num_frames = num_frames
        self.source = source

    def decode_latent_to_preview(self, x0):
        if self.source == "madebyollin":
            # B,,,, -> C,T,H,W -> T,H,W,C
            return self.taehv.decode(x0)[0].movedim(0, -1)
        else: # T,C,H,W -> T,H,W,C
            return self.taehv.decode(x0).movedim(1, -1)
    
    def process_previews(self, x0, ind, leng):
        image_tensor = self.decode_latent_to_preview(x0)

        if image_tensor.size(1) > self.max_res or image_tensor.size(2) > self.max_res:
            image_tensor = image_tensor.movedim(-1, 0)
            if image_tensor.size(2) < image_tensor.size(3):
                height = (self.max_res * image_tensor.size(2)) // image_tensor.size(3)
                image_tensor = F.interpolate(image_tensor, (height, self.max_res), mode='bilinear')
            else:
                width = (self.max_res * image_tensor.size(3)) // image_tensor.size(2)
                image_tensor = F.interpolate(image_tensor, (self.max_res, width), mode='bilinear')
            image_tensor = image_tensor.movedim(0, -1)

        # Convert to PIL Image and move to cpu with dtype uint8
        images = [preview_to_image(i) for i in image_tensor]

        for img in images:
            message = io.BytesIO()
            message.write((1).to_bytes(4, 'big')*2)
            message.write(ind.to_bytes(4, 'big'))
            message.write(struct.pack('16p', serv.last_node_id.encode('ascii')))
            img.save(message, format="JPEG", quality=95, compress_level=1)
            # Note: send sync already uses call_soon_threadsafe
            serv.send_sync(BinaryEventTypes.PREVIEW_IMAGE, 
                            message.getvalue(), serv.client_id)
            ind = (ind + 1) % leng

    def decode_latent_to_preview_image(self, preview_format, x0):
        if x0.ndim == 5:
            #Keep batch major
            x0 = x0.movedim(2,1)
            x0 = x0.reshape((-1,)+x0.shape[-3:]) # [B*T,C,H,W]

        if self.first_preview:
            self.first_preview = False
            serv.send_sync('gtnodes_latentpreview',
                           {'length':self.num_frames, 'rate':self.rate, 'id':serv.last_node_id})

        # Set activation params and save vram
        if self.source == "kijai":
            p = next(self.taehv.parameters())
            x0 = x0.to(device=p.device, dtype=p.dtype)
        
        Thread(target=self.process_previews, args=(x0, self.c_index, self.num_frames)
            ).run()
        self.c_index = (self.c_index + self.num_frames) % self.num_frames
        return None


class TAEF2(TAESD):
    def __init__(self, decoder_path=None, latent_channels=128):
        """Initialize pretrained TAEF2 on the given device from the given checkpoints."""
        super().__init__()        
        self.taesd_decoder = DecoderFlux2(latent_channels=latent_channels)

        # the 64 channel latents are normalized per channel
        shape = (latent_channels, 1, 1) if latent_channels == 64 else ()
        self.vae_scale = torch.nn.Parameter(torch.ones(shape))
        self.vae_shift = torch.nn.Parameter(torch.zeros(shape))

        sd = comfy.utils.load_torch_file(decoder_path, safe_load=True)
        # Keep only decoder, strip "decoder.layers." prefix, remap keys and scale indexes by +1
        if any(k.startswith("decoder.layers.") for k in sd.keys()):
            new_sd = {}
            for k, v in sd.items():
                if k.startswith("decoder.layers."):
                    rest = k[len("decoder.layers."):]
                    idx, subkey = rest.split(".", 1)
                    new_sd[f"{int(idx) + 1}.{subkey}"] = v
            sd = new_sd
        self.taesd_decoder.load_state_dict(sd)


def build_taehv_decoder(tae_name, device, tae_channels, source):
    taehv_decoder_path = None
    if tae_name is not None:
        taehv_decoder_path = next(
            (fn for fn in folder_paths.get_filename_list("vae_approx")
                if fn.startswith(tae_name)),
            ""
        )
        taehv_decoder_path = folder_paths.get_full_path("vae_approx", taehv_decoder_path)

    if taehv_decoder_path:
        sd = comfy.utils.load_torch_file(taehv_decoder_path)
    else:
        raise ValueError("[ComfyUI-GTNodes] ComfyUI can not auto-detect the tae to use, please input it manually")

    name_plus_extension = os.path.basename(taehv_decoder_path)
    tae_name = os.path.splitext(name_plus_extension)[0]

    # We use tae_channels because latent_format.latent_channels passes a wrong value in case of nested latent
    if source == "madebyollin":
        if "taef2" in tae_name and tae_channels == 128:
            taehv = TAEF2(decoder_path=taehv_decoder_path, latent_channels=tae_channels).to(device)
        else:
            taehv = TAEHV(latent_channels=tae_channels).to(device)
            missing, unexpected = taehv.load_state_dict(sd)
            if missing or unexpected:
                print(f"Missing {len(missing)} keys in {tae_name}: ", missing[:5])
                print(f"Unexpected {len(unexpected)} keys in {tae_name}: ", unexpected[:5])
    else:
        taehv = _TaeH3Net(sd)
        dtype = mm.vae_dtype(device, [torch.float16, torch.bfloat16])
        taehv.to(device=device, dtype=dtype)
        if tae_name.startswith("taeh3"):
            if TAEHV_PREVIEW_CONFIG["length"] > 1:
                taehv.decode = taehv.decode_video
            else:
                taehv.decode = taehv.decode_image

    print(f"[ComfyUI-GTNodes]: {tae_name} loaded")
    return taehv


# Video
def get_wrapped_TaeHV_previewer(device, latent_format):
    tae_name = TAEHV_PREVIEW_CONFIG["tae_name"]
    tae_channels = TAEHV_PREVIEW_CONFIG["tae_channels"]
    source = TAEHV_PREVIEW_CONFIG["source"]
    rate = TAEHV_PREVIEW_CONFIG["rate"]
    max_preview_res = TAEHV_PREVIEW_CONFIG["max_preview_res"]
    length = TAEHV_PREVIEW_CONFIG["length"]
    taehv = build_taehv_decoder(tae_name, device, tae_channels, source)
    return AnimatedTAEHVPreviewer(taehv, rate, max_preview_res, length, source)

# Image
def get_TaeHV_Previewer(device, latent_format):
    tae_name = TAEHV_PREVIEW_CONFIG["tae_name"]
    tae_channels = TAEHV_PREVIEW_CONFIG["tae_channels"]
    source = TAEHV_PREVIEW_CONFIG["source"]
    taehv = build_taehv_decoder(tae_name, device, tae_channels, source)
    return TaeHVPreviewer(taehv)

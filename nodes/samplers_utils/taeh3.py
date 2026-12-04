import torch
import torch.nn as nn

from comfy.taesd.taesd import Block, Clamp

from ..samplers_utils.config import TAEHV_PREVIEW_CONFIG

PREVIEW_CHUNK = 8
# latent scale based on exit heads
SCALE = {5: 1, 10: 2, 15: 4}

# Taken from: https://github.com/jlucasmcrell/ComfyUI-H3-Multishot/blob/d7d197709fc93c1afb125e3db1dfd4ac0ae28c60/h3_tae_decode.py#L20
def _build_net(sd):
    idxs = sorted({int(k.split(".")[0]) for k in sd})
    mods, last_was_stem = [], False
    for i in range(idxs[-1] + 1):
        wk, bk = "%d.weight" % i, "%d.conv.0.weight" % i
        if wk in sd and sd[wk].ndim == 4:
            o, c, kh, kw = sd[wk].shape
            mods.append(nn.Conv2d(c, o, (kh, kw), padding=(kh // 2, kw // 2),
                                  bias=("%d.bias" % i) in sd))
            last_was_stem = (i == idxs[0])
        elif bk in sd:
            n_in = sd[bk].shape[1]
            n_out = sd["%d.conv.4.weight" % i].shape[0]
            mods.append(Block(n_in, n_out))
            last_was_stem = False
        else:
            if i == 0:
                mods.append(Clamp())
            elif last_was_stem:
                mods.append(nn.ReLU())
                last_was_stem = False
            else:
                mods.append(nn.Upsample(scale_factor=2, mode="nearest"))
    return nn.Sequential(*mods)

def _pick_exit(h, w):
    side = max(h, w)
    target = min(TAEHV_PREVIEW_CONFIG["max_preview_res"], side * PREVIEW_CHUNK)
    for n in (5, 10, 15):
        if side * SCALE[n] >= target:
            return n
    return None # full decoder

# Process taeh3_image tiny vae's 3 exit heads
class _TaeH3Net(nn.Module):
    def __init__(self, sd):
        super().__init__()
        main = {k: v for k, v in sd.items() if k.split(".")[0].isdigit()}
        self.body = _build_net(main)
        self.body.load_state_dict(main, strict=True)

        self.exits = nn.ModuleDict()
        for k, w in sd.items():
            if k.startswith("exit.") and k.endswith(".weight"):
                n = k.split(".")[1]
                conv = nn.Conv2d(w.shape[1], w.shape[0], tuple(w.shape[2:]),
                                 padding=w.shape[2] // 2)
                conv.weight.data.copy_(w)
                conv.bias.data.copy_(sd[f"exit.{n}.bias"])
                self.exits[n] = conv

    # For MiniMax-H3, and MiniMax-H3-Image with exit_at (5, 10, 15)
    def forward(self, x, exit_at=None):
        if exit_at is None or str(exit_at) not in self.exits:
            return self.body(x) # No exit heads found: full decoder
        for m in self.body[:exit_at + 1]: # Modules 0..exit_at included
            x = m(x)
        return self.exits[str(exit_at)](x)

    def decode_video(self, x0):
        outs = []
        with torch.no_grad():
            for i in range(0, x0.shape[0], PREVIEW_CHUNK):
                chunk = x0[i:i + PREVIEW_CHUNK]
                out = self.forward(
                    chunk, exit_at=_pick_exit(chunk.shape[-2], chunk.shape[-1])
                )
                outs.append(out.float())
        return torch.cat(outs, dim=0)

    def decode_image(self, x0):
        with torch.no_grad():
            return self.forward(
                x0, exit_at=_pick_exit(x0.shape[-2], x0.shape[-1])
            )

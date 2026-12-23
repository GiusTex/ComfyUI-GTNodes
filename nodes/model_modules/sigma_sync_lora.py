from __future__ import annotations

from bisect import bisect_left
import math
import re
import threading

import torch

import folder_paths
import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter


INJECTION_KEY = "sigmasync_lora_composite"
ATTACHMENT_KEY = "sigmasync_lora_specs"


def _strength_at_sigma(group, sigma):
    anchors = group["sigma_anchors"]
    strengths = group["strength_anchors"]
    if sigma >= anchors[0]:
        return strengths[0]
    if sigma <= anchors[-1]:
        return strengths[-1]

    lower_index = bisect_left(group["negative_sigma_anchors"], -sigma)
    upper_index = lower_index - 1
    sigma_high = anchors[upper_index]
    sigma_low = anchors[lower_index]
    alpha = (sigma_high - sigma) / (sigma_high - sigma_low)
    return strengths[upper_index] + alpha * (
        strengths[lower_index] - strengths[upper_index]
    )


class SigmaSyncWrapper:
    def __init__(self, base_wrapper, specs, groups):
        self.base_wrapper = base_wrapper
        self.specs = tuple(specs)
        self.groups = tuple(groups)
        self.call_lock = threading.RLock()

    def _invoke(self, apply_model, args):
        if self.base_wrapper is not None:
            return self.base_wrapper(apply_model, args)
        return apply_model(args["input"], args["timestep"], **args["c"])

    def __call__(self, apply_model, args):
        sigma_tensor = torch.as_tensor(args["timestep"]).detach().float()
        sigma = float(sigma_tensor.max().cpu().item())
        with self.call_lock:
            for group in self.groups:
                multiplier = _strength_at_sigma(group, sigma)
                for hook in group["hooks"]:
                    hook.adapter.multiplier = multiplier
            try:
                return self._invoke(apply_model, args)
            finally:
                for group in self.groups:
                    for hook in group["hooks"]:
                        hook.adapter.multiplier = 0.0


def _sigma_anchors(sigmas):
    values = torch.as_tensor(sigmas).detach().to(device="cpu", dtype=torch.float64).flatten()
    if values.numel() < 2:
        raise ValueError("SIGMAS must contain at least one model-call sigma and one endpoint")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("SIGMAS contains a NaN or infinite value")
    if bool((values < 0.0).any()):
        raise ValueError("SIGMAS must be non-negative")
    if bool((values[1:] > values[:-1]).any()):
        raise ValueError("SIGMAS must be monotonically descending")

    anchors = values[:-1]
    if anchors.numel() > 1 and bool((anchors[1:] >= anchors[:-1]).any()):
        raise ValueError(
            "Model-call SIGMAS must be strictly descending; repeated values cannot "
            "identify separate calls from sigma alone"
        )
    return tuple(float(value) for value in anchors.tolist())


def _explicit_strengths(text, count):
    cleaned = re.sub(r"[\[\](){}]", " ", text.strip())
    tokens = [token for token in re.split(r"[,;\s]+", cleaned) if token]
    if len(tokens) != count:
        raise ValueError(
            f"explicit_strengths requires exactly {count} values for this SIGMAS tensor; "
            f"received {len(tokens)}"
        )
    try:
        values = tuple(float(token) for token in tokens)
    except ValueError as error:
        raise ValueError("explicit_strengths contains a non-numeric value") from error
    if not all(math.isfinite(value) for value in values):
        raise ValueError("explicit_strengths contains a NaN or infinite value")
    return values


def _curve_strengths(count, start_strength, end_strength, curve, curve_power, exact):
    if curve == "explicit":
        return _explicit_strengths(exact, count)
    if not math.isfinite(start_strength) or not math.isfinite(end_strength):
        raise ValueError("LoRA strengths must be finite")
    if not math.isfinite(curve_power) or curve_power <= 0.0:
        raise ValueError("curve_power must be finite and greater than zero")
    if count == 1:
        return (float(start_strength),)

    values = []
    for index in range(count):
        progress = index / (count - 1)
        if curve == "linear":
            shaped = progress
        elif curve == "cosine":
            shaped = 0.5 - 0.5 * math.cos(math.pi * progress)
        elif curve == "smoothstep":
            shaped = progress * progress * (3.0 - 2.0 * progress)
        elif curve == "power":
            shaped = progress ** curve_power
        else:
            raise ValueError(f"Unknown strength curve: {curve}")
        values.append(start_strength + shaped * (end_strength - start_strength))
    return tuple(float(value) for value in values)


def _create_group(model, spec):
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    converted = comfy.lora_convert.convert_lora(spec["state"])
    loaded = comfy.lora.load_lora(converted, key_map)

    adapters = {}
    unsupported = []
    for key, patch in loaded.items():
        if isinstance(patch, comfy.weight_adapter.WeightAdapterBase):
            adapters[key] = patch
        else:
            unsupported.append((key, type(patch).__name__))
    if unsupported:
        details = ", ".join(f"{key}:{kind}" for key, kind in unsupported[:8])
        raise TypeError(
            "SigmaSync LoRA supports bypass-compatible adapters only; "
            f"unsupported patches: {details}"
        )
    if not adapters:
        raise ValueError(f"No model LoRA adapters from {spec['lora_path']} matched this MODEL")

    manager = comfy.weight_adapter.BypassInjectionManager()
    model_keys = set(model.model.state_dict().keys())
    matched = 0
    for key, adapter in adapters.items():
        if key in model_keys:
            manager.add_adapter(key, adapter, strength=0.0)
            matched += 1
    manager.create_injections(model.model)

    # Save original weights
    for hook in manager.hooks:
        hook.adapter._orig_weights = hook.adapter.weights

    if matched != len(adapters) or manager.get_hook_count() != matched:
        raise RuntimeError(
            f"SigmaSync LoRA matched {manager.get_hook_count()} of {len(adapters)} adapters; "
            "partial loading is disabled"
        )
    for hook in manager.hooks:
        hook.adapter.multiplier = 0.0

    anchors = spec["sigma_anchors"]
    return {
        "hooks": tuple(manager.hooks),
        "sigma_anchors": anchors,
        "negative_sigma_anchors": tuple(-value for value in anchors),
        "strength_anchors": spec["strength_anchors"],
    }


def _release_hook(hook):
    hook.eject()
    adapter = hook.adapter
    orig = getattr(adapter, "_orig_weights", None)
    if orig is not None:
        adapter.weights = orig # CPU tensors; GPU copy not referenced anymore
    if hasattr(adapter, "_cache"): # DiffBypassAdapter
        adapter._cache.clear()

def _extend_model(model, spec):
    old_wrapper = model.model_options.get("model_function_wrapper")
    if isinstance(old_wrapper, SigmaSyncWrapper):
        base_wrapper = old_wrapper.base_wrapper
        existing_specs = old_wrapper.specs
    else:
        if model.get_attachment(ATTACHMENT_KEY) is not None:
            raise RuntimeError(
                "SigmaSync LoRA nodes must be adjacent. Place other MODEL patch nodes "
                "before the first or after the last SigmaSync loader."
            )
        base_wrapper = old_wrapper
        existing_specs = ()

    specs = (*existing_specs, spec)
    patched_model = model.clone()
    patched_model.remove_injections(INJECTION_KEY)
    groups = [_create_group(patched_model, item) for item in specs]
    hooks = [hook for group in groups for hook in group["hooks"]]

    def inject_all(_model_patcher):
        for hook in hooks:
            hook.inject()

    def eject_all(_model_patcher):
        for hook in reversed(hooks):
            _release_hook(hook)

    injection = comfy.patcher_extension.PatcherInjection(
        inject=inject_all,
        eject=eject_all,
    )
    patched_model.set_injections(INJECTION_KEY, [injection])
    patched_model.set_model_unet_function_wrapper(
        SigmaSyncWrapper(base_wrapper, specs, groups)
    )
    patched_model.set_attachments(
        ATTACHMENT_KEY,
        tuple(
            {
                "lora_path": item["lora_path"],
                "sigma_anchors": item["sigma_anchors"],
                "strength_anchors": item["strength_anchors"],
                "curve": item["curve"],
            }
            for item in specs
        ),
    )
    return patched_model


# Original node
class SigmaSyncLoraLoaderModelOnly:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sigmas": ("SIGMAS",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "start_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01},
                ),
                "end_strength": (
                    "FLOAT",
                    {"default": 0.1, "min": -20.0, "max": 20.0, "step": 0.01},
                ),
                "curve": (["linear", "cosine", "smoothstep", "power", "explicit"],),
                "curve_power": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.05, "max": 20.0, "step": 0.05},
                ),
                "explicit_strengths": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "dynamicPrompts": False,
                        "tooltip": "Explicit mode requires one value per sigmas[:-1] call.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "Loads a model-only LoRA and schedules its runtime strength against the "
        "exact SIGMAS tensor supplied to the sampler."
    )

    def _load_state(self, lora_name):
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        if self.loaded_lora is None or self.loaded_lora[0] != lora_path:
            state = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, state)
        return self.loaded_lora

    def load_lora(
        self,
        model,
        sigmas,
        lora_name,
        start_strength,
        end_strength,
        curve,
        curve_power,
        explicit_strengths,
    ):
        anchors = _sigma_anchors(sigmas)
        strengths = _curve_strengths(
            len(anchors),
            float(start_strength),
            float(end_strength),
            curve,
            float(curve_power),
            explicit_strengths,
        )
        if all(strength == 0.0 for strength in strengths):
            return (model.clone(),)

        lora_path, state = self._load_state(lora_name)
        spec = {
            "lora_path": lora_path,
            "state": state,
            "sigma_anchors": anchors,
            "strength_anchors": strengths,
            "curve": curve,
        }
        return (_extend_model(model, spec),)


NODE_CLASS_MAPPINGS = {
    "SigmaSyncLoraLoaderModelOnly": SigmaSyncLoraLoaderModelOnly,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SigmaSyncLoraLoaderModelOnly": "SigmaSync LoRA",
}

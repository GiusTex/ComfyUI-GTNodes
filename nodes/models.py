import os

import comfy.utils
import folder_paths
from comfy_api.latest import io

from nodes import LoraLoader

from .model_modules.sigma_sync_lora import _sigma_anchors, _extend_model, SigmaSyncLoraLoaderModelOnly


class MultiLoraLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = []
        for num_loras in range(1, 21):  # 1 to 20 loras
            lora_inputs = []
            for i in range(1, num_loras + 1):
                lora_inputs.extend([
                    io.Combo.Input(f"lora_name_{i}", ["None"] + folder_paths.get_filename_list("loras"), default="None"),
                    io.Float.Input(f"strength_model_{i}", default=1.0, min=0.0, max=10.0, step=0.01, tooltip=f"Strength for lora {i}."),
                ])
            options.append(io.DynamicCombo.Option(
                key=str(num_loras),
                inputs=lora_inputs
            ))

        return io.Schema(
            node_id="MultiLoraLoader",
            display_name="Multi Lora Loader",
            category="ComfyUI-GTNodes/models",
            description="Add multiple loras to the model with strengths, uses DynamicCombo which requires ComfyUI 0.8.1 and frontend 1.33.4 or later.",
            inputs=[
                io.Model.Input("model"),
                io.DynamicCombo.Input("num_loras", options=options, display_name="Number of Loras", tooltip="Select how many loras to use"),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="Model with added loras"),
            ],
        )

    @classmethod
    def execute(cls, model, num_loras) -> io.NodeOutput:

        lora_keys = sorted([k for k in num_loras.keys() if k.startswith('lora_name_')])

        for lora_key in lora_keys:
            i = lora_key.split('_')[2]

            lora_name = num_loras[f"lora_name_{i}"]
            if lora_name != "None":
                strength_model = num_loras[f"strength_model_{i}"]
    
                model = LoraLoader().load_lora(
                    model, None, lora_name, strength_model, 0
                )[0]

        return io.NodeOutput(model)


# Based on the lora loader from Sigma-Sync-Lora
class SigmaSyncLoraLoaderModelOnlyGTNodes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmaSyncLoraLoaderModelOnlyGTNodes",
            display_name="SigmaSync LoraLoaderModelOnly (GTNodes)",
            category="ComfyUI-GTNodes/models",
            description="Loads a model-only LoRA and schedules its runtime strength against the exact SIGMAS tensor supplied to the sampler",
            inputs=[
                io.Model.Input("model"),
                io.Sigmas.Input("sigmas", tooltip="Sigmas used for the generation, connect them to specify at which step start and/or end to apply the LoRAs"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Float.Input("strength", default=1.0, min=0.0, max=100.0, step=0.01),
                io.Int.Input("start_at_step", default=0, min=0),
                io.Int.Input("end_at_step", default=-1, min=-1, tooltip="Leave -1 to use same strength accross all steps, otherwise specify the step where this lora's strength becomes 0 (the lora will keep strength 0 until end of generation"),
            ],
            outputs=[io.Model.Output("model")],
        )

    def _build_strengths(n_steps, windows):
        # Initialize strength list with zeros
        strengths = [0.0] * n_steps

        # windows: list of (start, end, strength); end < 0 = to the end. Overlapping windows add up
        for start, end, s in windows:
            end = n_steps if end < 0 else min(end, n_steps)
            for i in range(max(start, 0), end):
                strengths[i] += s
        return strengths
    
    @classmethod
    def _apply_scheduled_lora(cls, model, sigmas, lora_name, windows):
        anchors = _sigma_anchors(sigmas)
        strengths = cls._build_strengths(len(anchors), windows)

        if all(s == 0.0 for s in strengths):
            return model

        true_lora_name = os.path.splitext(os.path.basename(lora_name))[0]
        print(f"GTNodes: Applying {true_lora_name} with strengths: ", strengths)

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        state = comfy.utils.load_torch_file(lora_path, safe_load=True)
        spec = {
            "lora_path": lora_path,
            "state": state,
            "sigma_anchors": anchors,
            "strength_anchors": strengths,
            "curve": "explicit",
        }
        try:
            return _extend_model(model, spec)
        except (TypeError, ValueError, RuntimeError) as e:
            raise RuntimeError(
                f"GTNodes: SigmaSync does not support {true_lora_name}:\n{e}"
            ) from None

    @classmethod
    def execute(cls, model, sigmas, lora_name, strength, start_at_step, end_at_step):
        window = [(start_at_step, end_at_step, strength)]
        updated_m = cls._apply_scheduled_lora(model, sigmas, lora_name, window)
        return io.NodeOutput(updated_m)


class MultiLoraLoaderAdvanced(SigmaSyncLoraLoaderModelOnlyGTNodes):
    @classmethod
    def define_schema(cls):
        options = []
        for num_loras in range(1, 21):  # 1 to 20 loras
            lora_inputs = []
            for i in range(1, num_loras + 1):
                lora_inputs.extend([
                    io.Combo.Input(f"lora_name_{i}", ["None"] + folder_paths.get_filename_list("loras"), default="None"),
                    io.Float.Input(f"strength_model_{i}", default=1.0, min=0.0, max=10.0, step=0.01, tooltip=f"Strength for lora {i}."),
                    io.Int.Input(f"start_lora_{i}_at_step", default=0, min=0, tooltip="Requires sigmas"),
                    io.Int.Input(f"end_lora_{i}_at_step", default=-1, min=-1, tooltip="Requires sigmas. Leave -1 to use same strength accross all steps, otherwise specify at which step to stop applying this LoRA"),
                ])
            options.append(io.DynamicCombo.Option(
                key=str(num_loras),
                inputs=lora_inputs
            ))

        return io.Schema(
            node_id="MultiLoraLoaderAdvanced",
            display_name="Multi Lora Loader Advanced",
            category="ComfyUI-GTNodes/models",
            description="Add multiple loras to the model with strengths using lora scheduling, uses DynamicCombo which requires ComfyUI 0.8.1 and frontend 1.33.4 or later",
            inputs=[
                io.Model.Input("model"),
                io.Sigmas.Input("sigmas", optional=True, tooltip="Sigmas used for the generation, connect them to specify at which step start and/or end to apply the LoRAs"),
                io.DynamicCombo.Input("num_loras", options=options, display_name="Number of LoRAs", tooltip="Select how many loras to use"),
            ],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(cls, model, num_loras, sigmas=None):
        lora_keys = sorted([k for k in num_loras.keys() if k.startswith('lora_name_')])

        # Retrieve all settings based on lora name
        # Same lora with different weights at different steps ends up in the
        # same place in "groups";
        # Different loras end up in their own place in "groups"
        groups = {} # lora_name -> [(start, end, strength)]
        for lora_key in lora_keys:
            i = lora_key.split('_')[2]

            lora_name = num_loras[f"lora_name_{i}"]
            if lora_name == "None":
                continue  
            strength = num_loras[f"strength_model_{i}"]
            start = num_loras[f"start_lora_{i}_at_step"]
            end = num_loras[f"end_lora_{i}_at_step"]

            if (start > 0 or end > -1) and sigmas is None:
                raise ValueError("Sigmas required to set custom start/end step(s)!")
            groups.setdefault(lora_name, []).append((start, end, strength))


        for lora_name, windows in groups.items():
            if sigmas is not None:
                model = cls._apply_scheduled_lora(model, sigmas, lora_name, windows)
            else:
                # no scheduling: sum weights, one loading
                total = sum(w[2] for w in windows)
                model = LoraLoader().load_lora(model, None, lora_name, total, 0)[0]

        return io.NodeOutput(model)


MODELS_CLASS_MAPPINGS = {
    "MultiLoraLoader": MultiLoraLoader,
    #"SigmaSyncLoraLoaderModelOnly": SigmaSyncLoraLoaderModelOnly,
    "SigmaSyncLoraLoaderModelOnlyGTNodes": SigmaSyncLoraLoaderModelOnlyGTNodes,
    "MultiLoraLoaderAdvanced": MultiLoraLoaderAdvanced,
}

MODELS_NAME_MAPPINGS = {
    "MultiLoraLoader": "Multi Lora Loader",
    #"SigmaSyncLoraLoaderModelOnly": "SigmaSync LoraLoaderModelOnly",
    "SigmaSyncLoraLoaderModelOnlyGTNodes": "SigmaSync LoraLoaderModelOnly (GTNodes)",
    "MultiLoraLoaderAdvanced": "Multi Lora Loader Advanced",
}

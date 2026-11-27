"""Eyeline conditioning nodes for native ComfyUI workflows."""
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from safetensors.torch import load_file

import comfy.sd
import folder_paths


# Keep the template and tokenizer call in sync with Eyeline run.py's
# --match-stock-template path.
STOCK_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
PROJECTOR_FOLDER = "eyeline"
PROJECTOR_PATH = Path(__file__).resolve().parent / "projectors"
CONDITIONING_WIDTH = 2560

folder_paths.folder_names_and_paths.setdefault(PROJECTOR_FOLDER, ([], {".pt", ".safetensors"}))
folder_paths.add_model_folder_path(PROJECTOR_FOLDER, str(PROJECTOR_PATH))
folder_paths.add_model_folder_path(PROJECTOR_FOLDER, str(Path(folder_paths.models_dir) / "eyeline"))


class EyelineEncoder(NamedTuple):
    clip: object
    projection: nn.Module


class ResidualMLPProjection(nn.Module):
    """The residual projector used by Eyeline's MLP alignment runs."""

    def __init__(self, input_width, output_width, hidden_width):
        super().__init__()
        self.norm = nn.RMSNorm(input_width)
        self.linear = nn.Linear(input_width, output_width, bias=False)
        self.mlp_in = nn.Linear(input_width, hidden_width, bias=False)
        self.mlp_out = nn.Linear(hidden_width, output_width, bias=False)

    def forward(self, tokens):
        hidden = self.norm(tokens)
        return self.linear(hidden) + self.mlp_out(torch.nn.functional.silu(self.mlp_in(hidden)))


def load_projection(path):
    if Path(path).suffix.lower() == ".safetensors":
        weights = load_file(path, device="cpu")
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint["projection"]
    if weights.keys() == {"0.weight", "1.weight"}:
        output_width, input_width = weights["1.weight"].shape
        projection = nn.Sequential(
            nn.RMSNorm(input_width),
            nn.Linear(input_width, output_width, bias=False),
        )
    elif weights.keys() == {"norm.weight", "linear.weight", "mlp_in.weight", "mlp_out.weight"}:
        output_width, input_width = weights["linear.weight"].shape
        hidden_width = weights["mlp_in.weight"].shape[0]
        projection = ResidualMLPProjection(input_width, output_width, hidden_width)
    else:
        raise ValueError(f"Unrecognized Eyeline projection weights in {Path(path).name}.")
    if output_width != CONDITIONING_WIDTH or input_width not in (2560, 4096):
        raise ValueError(f"Unexpected Eyeline projector shape: {output_width} × {input_width}")
    projection.load_state_dict(weights)
    return projection.requires_grad_(False).eval()


class EyelineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder": (folder_paths.get_filename_list("text_encoders"),),
                "projector": (folder_paths.get_filename_list(PROJECTOR_FOLDER),),
            },
            "optional": {
                "device": (["default", "cpu"], {"advanced": True}),
            },
        }

    RETURN_TYPES = ("EYELINE_ENCODER",)
    RETURN_NAMES = ("eyeline",)
    FUNCTION = "load"
    CATEGORY = "model/loaders"
    DESCRIPTION = "Load a Qwen3.5 text encoder and its trained Eyeline projector for Z-Image Base."

    def load(self, text_encoder, projector, device="default"):
        encoder_path = folder_paths.get_full_path_or_raise("text_encoders", text_encoder)
        projector_path = folder_paths.get_full_path_or_raise(PROJECTOR_FOLDER, projector)
        projection = load_projection(projector_path)
        options = {}
        if device == "cpu":
            options = {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")}
        clip = comfy.sd.load_clip(
            [encoder_path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
            model_options=options,
        )
        from comfy.text_encoders.qwen35 import Qwen35ImageTokenizer
        if not isinstance(clip.tokenizer, Qwen35ImageTokenizer):
            raise ValueError("Eyeline requires a Qwen3.5 text encoder. Select Qwen3.5-4B or Qwen3.5-9B.")
        return (EyelineEncoder(clip, projection),)


class EyelineTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eyeline": ("EYELINE_ENCODER",),
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "match_stock_template": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "model/conditioning"
    DESCRIPTION = "Project per-token Qwen3.5 features into the native Z-Image conditioning space."

    @torch.no_grad()
    def encode(self, eyeline, text, match_stock_template):
        clip, projection = eyeline
        template = {"llama_template": STOCK_TEMPLATE} if match_stock_template else {}
        tokens = clip.tokenize(text, **template)
        encoded = clip.encode_from_tokens(tokens, return_dict=True)
        # Follow run.py: strip padding, then project the valid token sequence.
        tokens = encoded["cond"].to(device="cpu", dtype=torch.float32)
        mask = encoded.get("attention_mask")
        if mask is not None:
            tokens = tokens[:, mask[0].to(device="cpu", dtype=torch.bool)]
        if tokens.ndim != 3 or not tokens.shape[1]:
            raise ValueError("Eyeline received an empty or invalid token sequence.")
        norm = projection.norm if isinstance(projection, ResidualMLPProjection) else projection[0]
        expected = norm.normalized_shape[0]
        if tokens.shape[-1] != expected:
            raise ValueError(
                f"Encoder returned {tokens.shape[-1]} features, but this projector expects {expected}. "
                "Select a projector trained for the selected Qwen3.5 encoder size."
            )
        conditioning = projection(tokens)
        if not torch.isfinite(conditioning).all():
            raise ValueError("Eyeline produced non-finite conditioning.")
        return ([[conditioning, {}]],)


NODE_CLASS_MAPPINGS = {
    "EyelineLoader": EyelineLoader,
    "EyelineTextEncode": EyelineTextEncode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "EyelineLoader": "Load Eyeline Encoder",
    "EyelineTextEncode": "Eyeline Text Encode",
}

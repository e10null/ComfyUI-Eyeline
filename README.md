# ComfyUI-Eyeline

Eyeline lets **Z-Image Base and Z-Image Turbo** use Qwen3.5-4B or Qwen3.5-9B text conditioning in ComfyUI. It projects per-token hidden states into the native Z-Image conditioning space. The denoiser stays frozen.

Get the trained projectors, comparison images, and benchmark details from the [Eyeline model card on Hugging Face](https://huggingface.co/E10Null/eyeline-zimage-projector).

## Install

1. From `ComfyUI/custom_nodes/`, run:

   ```bash
   git clone https://github.com/E10Null/ComfyUI-Eyeline.git
   ```

2. Put your Qwen3.5 encoder in `ComfyUI/models/text_encoders/` and its matching projector in `ComfyUI/models/eyeline/`. No extra Python dependencies are required beyond a ComfyUI build with native Qwen3.5 support.

   | Encoder | Download projector |
   | --- | --- |
   | `qwen3.5_4b_int8_convrot.safetensors` | [projector-4b-5k.safetensors](https://huggingface.co/E10Null/eyeline-zimage-projector/resolve/main/projector-4b-5k.safetensors) |
   | `qwen3.5_9b_int8_convrot.safetensors` | [projector-9b-5k.safetensors](https://huggingface.co/E10Null/eyeline-zimage-projector/resolve/main/projector-9b-5k.safetensors) |

3. Restart ComfyUI, then open the [Z-Image Base example workflow](example_workflows/eyeline-z-image-base.json). Select your installed Base checkpoint and VAE in the corresponding loaders. The example defaults to the 4B pair at 896 × 1152 with 25 steps, CFG 4, res_multistep, simple, and shift 3.

## Use

- Select an encoder and its projector in **Load Eyeline Encoder**, then connect the loader to **Eyeline Text Encode**. Leave `match_stock_template` enabled for the released weights.
- **Base** uses separate positive and negative encode nodes. An empty negative prompt works.
- **Turbo** can use the projected positive conditioning and a **ConditioningZeroOut** node for the negative input. Keep your Turbo sampler settings.
- ComfyUI manages the encoder’s device and offloading. The projector runs once per encoded prompt on CPU and outputs standard `CONDITIONING` for the sampler.

The loader supports the original 5k projectors and the 50k-caption Qwen3.5-9B linear and MLP1024 projectors. Pair either 50k projector with `qwen3.5_9b_int8_convrot.safetensors` and keep `match_stock_template` enabled.

Both architectures accept Eyeline `.pt` checkpoints with a `projection` state dict or flat `.safetensors` exports. The linear export uses `0.weight` and `1.weight`. The residual MLP export uses `norm.weight`, `linear.weight`, `mlp_in.weight`, and `mlp_out.weight`. An optional `projectors/` directory in the custom node is also scanned.

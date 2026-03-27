# Thund Modular Blocks

This folder contains a minimal local starter pack of custom Modular Diffusers blocks.

These blocks are intentionally simple:

- no remote model downloads
- no GPU requirement
- easy to read and adapt
- valid custom block layout for Modular Diffusers

Each block follows the Hugging Face custom block structure:

```text
block-name/
  block.py
  modular_config.json
```

## Included Blocks

### `prompt-template-block`

Expands a prompt using a style preset and optional extra details.

Useful as a lightweight stand-in for prompt-expansion style blocks.

### `image-resize-block`

Resizes one or more input images.

Useful as a preprocessing block before generation, editing, or control workflows.

### `threshold-mask-block`

Creates a mask image from an input image by converting to grayscale and applying a threshold.

Useful as a simple inpainting or region-selection helper.

## Source Inspiration

These local blocks borrow structure and conventions from the official Hugging Face Modular Diffusers docs and example repos:

- Custom block project layout from the Diffusers custom block guide:
  https://huggingface.co/docs/diffusers/en/modular_diffusers/custom_blocks
- Custom block collection:
  https://huggingface.co/collections/diffusers/modular-diffusers-custom-blocks
- Florence image annotator example:
  https://huggingface.co/diffusers/Florence2-image-Annotator
- Depth processor example:
  https://huggingface.co/diffusers/depth-processor-custom-block
- `modular_config.json` shape as seen in Gemini prompt expander:
  https://huggingface.co/diffusers-internal-dev/gemini-prompt-expander/blob/main/modular_config.json

## Notes

These are local starter blocks for Thund, not production-ready runtime integrations.

The next step after this is to wire one of these blocks into a minimal headless runtime test path.

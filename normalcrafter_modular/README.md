# NormalCrafter Modular Block (Thund)

This package defines a custom Modular Diffusers block that wraps NormalCrafter inference.

It is intentionally designed with lazy runtime loading:

- Building/loading the modular pipeline does not force model downloads.
- The underlying NormalCrafter model stack is created only when `__call__` runs.

The block accepts either:

- `video`: local video path (`str`)
- `video`: list of PIL frames (`List[PIL.Image.Image]`)
- `frames_dir`: folder path containing ordered image frames (`.png/.jpg/.jpeg/.webp/.bmp/.exr`)

and outputs:

- `normal_frames`: generated normal frames (`List[PIL.Image.Image]`)
- `fps`: inferred/target FPS used for processing

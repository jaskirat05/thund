from __future__ import annotations

from typing import List, Sequence, Union

from PIL import Image, ImageFilter, ImageOps

from diffusers.modular_pipelines import InputParam, ModularPipelineBlocks, OutputParam, PipelineState


class ThresholdMaskBlock(ModularPipelineBlocks):
    @property
    def description(self) -> str:
        return "Generate a binary mask from an image using grayscale thresholding."

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "image",
                type_hint=Union[Image.Image, List[Image.Image]],
                required=True,
                description="Input image or list of images.",
            ),
            InputParam(
                "threshold",
                type_hint=int,
                default=128,
                description="Threshold from 0 to 255.",
            ),
            InputParam(
                "invert",
                type_hint=bool,
                default=False,
                description="Invert the final mask.",
            ),
            InputParam(
                "blur_radius",
                type_hint=float,
                default=0.0,
                description="Optional Gaussian blur before thresholding.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam(
                "mask_image",
                type_hint=List[Image.Image],
                description="Thresholded mask image(s).",
            ),
            OutputParam(
                "image",
                type_hint=List[Image.Image],
                description="Alias of the generated mask for easy pipeline chaining.",
            ),
        ]

    def _as_list(self, image: Union[Image.Image, Sequence[Image.Image]]) -> List[Image.Image]:
        if isinstance(image, Image.Image):
            return [image]
        return list(image)

    def _to_mask(self, image: Image.Image, threshold: int, invert: bool, blur_radius: float) -> Image.Image:
        grayscale = image.convert("L")
        if blur_radius > 0:
            grayscale = grayscale.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        mask = grayscale.point(lambda px: 255 if px >= threshold else 0, mode="L")
        if invert:
            mask = ImageOps.invert(mask)
        return mask

    def __call__(self, components, state: PipelineState):
        block_state = self.get_block_state(state)

        threshold = int(block_state.threshold)
        if threshold < 0 or threshold > 255:
            raise ValueError("`threshold` must be between 0 and 255.")

        images = self._as_list(block_state.image)
        masks = [
            self._to_mask(
                image=image,
                threshold=threshold,
                invert=bool(block_state.invert),
                blur_radius=float(block_state.blur_radius),
            )
            for image in images
        ]
        block_state.mask_image = masks
        block_state.image = masks
        self.set_block_state(state, block_state)
        return components, state

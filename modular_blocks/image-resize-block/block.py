from __future__ import annotations

from typing import List, Sequence, Union

from PIL import Image, ImageOps

from diffusers.modular_pipelines import InputParam, ModularPipelineBlocks, OutputParam, PipelineState


PIL_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


class ImageResizeBlock(ModularPipelineBlocks):
    @property
    def description(self) -> str:
        return "Resize one or more images using a selected fit mode."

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
                "width",
                type_hint=int,
                required=True,
                description="Target width.",
            ),
            InputParam(
                "height",
                type_hint=int,
                required=True,
                description="Target height.",
            ),
            InputParam(
                "fit",
                type_hint=str,
                default="contain",
                description="One of: contain, cover, stretch.",
            ),
            InputParam(
                "resample",
                type_hint=str,
                default="lanczos",
                description="One of: nearest, bilinear, bicubic, lanczos.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam(
                "image",
                type_hint=List[Image.Image],
                description="Resized images.",
            ),
        ]

    def _as_list(self, image: Union[Image.Image, Sequence[Image.Image]]) -> List[Image.Image]:
        if isinstance(image, Image.Image):
            return [image]
        return list(image)

    def _resize_one(self, image: Image.Image, width: int, height: int, fit: str, resample: str) -> Image.Image:
        target = (width, height)
        method = PIL_RESAMPLING[resample]

        if fit == "stretch":
            return image.resize(target, method)
        if fit == "contain":
            return ImageOps.contain(image, target, method)
        if fit == "cover":
            return ImageOps.fit(image, target, method)
        raise ValueError(f"Unsupported fit mode: {fit}")

    def __call__(self, components, state: PipelineState):
        block_state = self.get_block_state(state)

        fit = (block_state.fit or "contain").strip().lower()
        resample = (block_state.resample or "lanczos").strip().lower()
        if fit not in {"contain", "cover", "stretch"}:
            raise ValueError(f"Unsupported fit mode: {fit}")
        if resample not in PIL_RESAMPLING:
            raise ValueError(f"Unsupported resample mode: {resample}")

        images = self._as_list(block_state.image)
        block_state.image = [
            self._resize_one(image, int(block_state.width), int(block_state.height), fit, resample)
            for image in images
        ]
        self.set_block_state(state, block_state)
        return components, state

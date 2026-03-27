from typing import List, Union

import numpy as np
import torch
from diffusers.modular_pipelines import (
    ComponentSpec,
    InputParam,
    ModularPipelineBlocks,
    OutputParam,
    PipelineState,
)
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Florence2ForConditionalGeneration


class Florence2ImageAnnotatorBlock(ModularPipelineBlocks):
    @property
    def expected_components(self):
        return [
            ComponentSpec(
                name="image_annotator",
                type_hint=Florence2ForConditionalGeneration,
                repo="florence-community/Florence-2-base-ft",
            ),
            ComponentSpec(
                name="image_annotator_processor",
                type_hint=AutoProcessor,
                repo="florence-community/Florence-2-base-ft",
            ),
        ]

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "image",
                type_hint=Union[Image.Image, List[Image.Image]],
                required=True,
                description="Image(s) to annotate",
                metadata={"thund": {"control": "image"}},
            ),
            InputParam(
                "annotation_task",
                type_hint=Union[str, List[str]],
                default="<REFERRING_EXPRESSION_SEGMENTATION>",
                description="""Annotation Task to perform on the image.
                Supported Tasks:

                <OD>
                <REFERRING_EXPRESSION_SEGMENTATION>
                <CAPTION>
                <DETAILED_CAPTION>
                <MORE_DETAILED_CAPTION>
                <DENSE_REGION_CAPTION>
                <REGION_PROPOSAL>
                <CAPTION_TO_PHRASE_GROUNDING>
                <OPEN_VOCABULARY_DETECTION>
                <OCR>
                <OCR_WITH_REGION>

                """,
                metadata={
                    "thund": {
                        "control": "select",
                        "options": [
                            "<CAPTION_TO_PHRASE_GROUNDING>",
                            "<REFERRING_EXPRESSION_SEGMENTATION>",
                            "<OPEN_VOCABULARY_DETECTION>",
                        ],
                    }
                },
            ),
            InputParam(
                "annotation_prompt",
                type_hint=Union[str, List[str]],
                required=True,
                description="""Annotation Prompt to provide more context to the task.
                Can be used to detect or segment out specific elements in the image
                """,
                metadata={
                    "thund": {
                        "control": "textarea",
                        "multiline": True,
                        "placeholder": "Describe what to detect or segment",
                    }
                },
            ),
            InputParam(
                "annotation_output_type",
                type_hint=str,
                default="mask_image",
                description="""Output type from annotation predictions. Availabe options are
                annotation:
                    - raw annotation predictions from the model based on task type.
                mask_image:
                    - black and white mask image for the given image based on the task type
                mask_overlay:
                    - white mask overlayed on the original image
                bounding_box:
                    - bounding boxes drawn on the original image
                """,
                metadata={
                    "thund": {
                        "control": "select",
                        "options": [
                            "bounding_box",
                            "mask_overlay",
                            "mask_image",
                        ],
                    }
                },
            ),
            InputParam(
                "annotation_overlay",
                type_hint=bool,
                required=True,
                default=False,
                description="Whether to overlay the annotation on the original image.",
                metadata={"thund": {"control": "checkbox"}},
            ),
            InputParam(
                "fill",
                type_hint=str,
                default="white",
                description="Mask fill color.",
                metadata={"thund": {"control": "text"}},
            ),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam(
                "annotations",
                type_hint=dict,
                description="Annotations predictions for input image(s)",
                metadata={"thund": {"display": "json"}},
            ),
            OutputParam(
                "images",
                type_hint=Image,
                description="Annotated input image(s)",
                metadata={"thund": {"display": "image", "preview": True}},
            ),
        ]

    def get_annotations(self, components, images, prompts, task):
        task_prompts = [task + prompt for prompt in prompts]

        inputs = components.image_annotator_processor(
            text=task_prompts, images=images, return_tensors="pt"
        ).to(components.image_annotator.device, components.image_annotator.dtype)

        generated_ids = components.image_annotator.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            early_stopping=False,
            do_sample=False,
            num_beams=3,
        )
        annotations = components.image_annotator_processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )

        outputs = []
        for image, annotation in zip(images, annotations):
            outputs.append(
                components.image_annotator_processor.post_process_generation(
                    annotation, task=task, image_size=(image.width, image.height)
                )
            )

        return outputs

    def _iter_polygon_point_sets(self, poly):
        if poly is None:
            return

        def is_num(v):
            return isinstance(v, (int, float, np.number))

        if isinstance(poly, dict) and "x" in poly and "y" in poly:
            xs, ys = poly["x"], poly["y"]
            if (
                isinstance(xs, (list, tuple))
                and isinstance(ys, (list, tuple))
                and len(xs) == len(ys)
            ):
                pts = list(zip(xs, ys))
                if len(pts) >= 3:
                    yield pts
            return

        if isinstance(poly, (list, tuple)):
            if all(is_num(v) for v in poly):
                coords = list(poly)
                if len(coords) >= 6 and len(coords) % 2 == 0:
                    yield list(zip(coords[0::2], coords[1::2]))
                return

            if all(
                isinstance(v, (list, tuple))
                and len(v) == 2
                and all(is_num(n) for n in v)
                for v in poly
            ):
                if len(poly) >= 3:
                    yield [tuple(v) for v in poly]
                return

            if len(poly) == 2 and all(isinstance(v, (list, tuple)) for v in poly):
                xs, ys = poly
                try:
                    if len(xs) == len(ys) and len(xs) >= 3:
                        yield list(zip(xs, ys))
                        return
                except TypeError:
                    pass

            for part in poly:
                yield from self._iter_polygon_point_sets(part)

    def prepare_mask(self, images, annotations, overlay=False, fill="white"):
        masks = []
        for image, annotation in zip(images, annotations):
            mask_image = image.copy() if overlay else Image.new("L", image.size, 0)
            draw = ImageDraw.Draw(mask_image)

            mask_fill = fill
            if not overlay and isinstance(fill, str):
                mask_fill = 255

            for _, _annotation in annotation.items():
                if "polygons" in _annotation:
                    for poly in _annotation["polygons"]:
                        for pts in self._iter_polygon_point_sets(poly):
                            if len(pts) < 3:
                                continue
                            flat = []
                            for x, y in pts:
                                xi = int(round(max(0, min(image.width - 1, x))))
                                yi = int(round(max(0, min(image.height - 1, y))))
                                flat.extend([xi, yi])
                            draw.polygon(flat, fill=mask_fill)

                elif "bboxes" in _annotation:
                    for bbox in _annotation["bboxes"]:
                        flat = np.array(bbox).flatten().tolist()
                        if len(flat) == 4:
                            x0, y0, x1, y1 = flat
                            draw.rectangle(
                                (
                                    int(round(x0)),
                                    int(round(y0)),
                                    int(round(x1)),
                                    int(round(y1)),
                                ),
                                fill=mask_fill,
                            )

                elif "quad_boxes" in _annotation:
                    for quad in _annotation["quad_boxes"]:
                        for pts in self._iter_polygon_point_sets(quad):
                            if len(pts) < 3:
                                continue
                            flat = []
                            for x, y in pts:
                                xi = int(round(max(0, min(image.width - 1, x))))
                                yi = int(round(max(0, min(image.height - 1, y))))
                                flat.extend([xi, yi])
                            draw.polygon(flat, fill=mask_fill)

            masks.append(mask_image)

        return masks

    def prepare_bounding_boxes(self, images, annotations):
        outputs = []
        for image, annotation in zip(images, annotations):
            image_copy = image.copy()
            draw = ImageDraw.Draw(image_copy)
            for _, _annotation in annotation.items():
                bboxes = _annotation.get("bboxes", [])
                labels = _annotation.get("labels", [])

                if len(labels) == 0:
                    labels = [""] * len(bboxes)

                for bbox, label in zip(bboxes, labels):
                    flat = np.array(bbox).flatten().tolist()
                    if len(flat) == 4:
                        x0, y0, x1, y1 = flat
                        draw.rectangle(
                            (
                                int(round(x0)),
                                int(round(y0)),
                                int(round(x1)),
                                int(round(y1)),
                            ),
                            outline="red",
                            width=3,
                        )
                        if label:
                            draw.text((int(round(x0)), int(round(y0))), str(label), fill="red")
            outputs.append(image_copy)
        return outputs

    def __call__(self, components, state: PipelineState):
        block_state = self.get_block_state(state)

        images = block_state.image
        if not isinstance(images, list):
            images = [images]

        prompts = block_state.annotation_prompt
        if not isinstance(prompts, list):
            prompts = [prompts] * len(images)

        task = block_state.annotation_task
        if isinstance(task, list):
            task = task[0]

        annotations = self.get_annotations(components, images, prompts, task)

        output_type = block_state.annotation_output_type
        if output_type == "mask_image":
            rendered = self.prepare_mask(
                images,
                annotations,
                overlay=False,
                fill=block_state.fill,
            )
        elif output_type == "mask_overlay":
            rendered = self.prepare_mask(
                images,
                annotations,
                overlay=True,
                fill=block_state.fill,
            )
        elif output_type == "bounding_box":
            rendered = self.prepare_bounding_boxes(images, annotations)
        else:
            rendered = images

        block_state.annotations = annotations
        block_state.images = rendered
        self.set_block_state(state, block_state)
        return components, state

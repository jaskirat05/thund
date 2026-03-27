from __future__ import annotations

from typing import List, Optional

from diffusers.modular_pipelines import InputParam, ModularPipelineBlocks, OutputParam, PipelineState


STYLE_PRESETS = {
    "none": "",
    "cinematic": "cinematic lighting, dramatic composition, high detail",
    "editorial": "editorial photography, clean framing, refined styling",
    "illustration": "illustrated style, rich colors, polished rendering",
    "product": "product photography, studio lighting, ultra clean background",
}


class PromptTemplateBlock(ModularPipelineBlocks):
    @property
    def description(self) -> str:
        return "Expand a prompt using a small preset library and optional extra details."

    @property
    def inputs(self) -> List[InputParam]:
        return [
            InputParam(
                "prompt",
                type_hint=str,
                required=True,
                description="Base prompt text.",
            ),
            InputParam(
                "style_preset",
                type_hint=str,
                default="none",
                description="One of: none, cinematic, editorial, illustration, product.",
            ),
            InputParam(
                "extra_details",
                type_hint=Optional[str],
                default="",
                description="Optional extra details appended to the final prompt.",
            ),
            InputParam(
                "prefix",
                type_hint=Optional[str],
                default="",
                description="Optional prefix prepended to the prompt.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> List[OutputParam]:
        return [
            OutputParam(
                "prompt",
                type_hint=str,
                description="Expanded prompt text.",
            ),
            OutputParam(
                "style_summary",
                type_hint=str,
                description="Resolved style preset text.",
            ),
        ]

    def __call__(self, components, state: PipelineState):
        block_state = self.get_block_state(state)

        prompt = (block_state.prompt or "").strip()
        if not prompt:
            raise ValueError("`prompt` is required.")

        style_key = (block_state.style_preset or "none").strip().lower()
        style_summary = STYLE_PRESETS.get(style_key)
        if style_summary is None:
            raise ValueError(f"Unsupported style_preset: {style_key}")

        parts = []
        prefix = (block_state.prefix or "").strip()
        extra_details = (block_state.extra_details or "").strip()

        if prefix:
            parts.append(prefix)
        parts.append(prompt)
        if style_summary:
            parts.append(style_summary)
        if extra_details:
            parts.append(extra_details)

        block_state.prompt = ", ".join(parts)
        block_state.style_summary = style_summary
        self.set_block_state(state, block_state)
        return components, state

from __future__ import annotations

from pathlib import Path
from typing import Any

from diffusers import ModularPipeline
from diffusers.modular_pipelines import ModularPipelineBlocks

from .models import BlockDefinition, ComponentDefinition, RegistryAdapter


class LocalAdapter(RegistryAdapter):
    def validate(self, source: Any) -> None:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Source must be a directory: {path}")

        required_files = ("block.py", "modular_config.json", "modular_model_index.json")
        missing = [name for name in required_files if not (path / name).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required files in {path}: {', '.join(missing)}")

    def load(self, source: Any) -> ModularPipeline:
        path = Path(source)
        blocks = ModularPipelineBlocks.from_pretrained(str(path), trust_remote_code=True)
        pipe = ModularPipeline(blocks=blocks, pretrained_model_name_or_path=str(path))
        pipe._thund_source_path = str(path)
        return pipe

    def normalize(self, pipe: ModularPipeline) -> BlockDefinition:
        blocks = pipe.blocks

        inputs = []
        for param in getattr(blocks, "inputs", []) or []:
            metadata = getattr(param, "metadata", None) or {}
            thund_ui = metadata.get("thund", {}) if isinstance(metadata, dict) else {}
            type_hint = getattr(param, "type_hint", None)

            inputs.append(
                {
                    "name": getattr(param, "name", None),
                    "python_type": getattr(type_hint, "__name__", str(type_hint)) if type_hint is not None else None,
                    "required": getattr(param, "required", False),
                    "default": getattr(param, "default", None),
                    "description": getattr(param, "description", None),
                    "ui": thund_ui if isinstance(thund_ui, dict) else {},
                }
            )

        outputs = []
        for param in getattr(blocks, "intermediate_outputs", []) or []:
            metadata = getattr(param, "metadata", None) or {}
            thund_ui = metadata.get("thund", {}) if isinstance(metadata, dict) else {}
            type_hint = getattr(param, "type_hint", None)

            outputs.append(
                {
                    "name": getattr(param, "name", None),
                    "python_type": getattr(type_hint, "__name__", str(type_hint)) if type_hint is not None else None,
                    "description": getattr(param, "description", None),
                    "ui": thund_ui if isinstance(thund_ui, dict) else {},
                }
            )

        components: list[ComponentDefinition] = []
        for spec in getattr(blocks, "expected_components", []) or []:
            name = getattr(spec, "name", None)
            python_type = None
            type_hint = getattr(spec, "type_hint", None)
            if type_hint is not None:
                python_type = getattr(type_hint, "__name__", str(type_hint))

            components.append(
                ComponentDefinition(
                    name=name,
                    repo_id=getattr(spec, "repo", None),
                    subfolder=getattr(spec, "subfolder", None),
                    variant=getattr(spec, "variant", None),
                    python_type=python_type,
                )
            )

        return BlockDefinition(
            id=f"local:{Path(getattr(pipe, '_thund_source_path', 'unknown')).name}",
            class_name=pipe.__class__.__name__,
            diffusers_version=getattr(pipe, "_diffusers_version", None),
            source_path=getattr(pipe, "_thund_source_path", ""),
            description=getattr(blocks, "description", None),
            blocks_class_name=blocks.__class__.__name__,
            inputs=inputs,
            outputs=outputs,
            components=components,
        )

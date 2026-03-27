from __future__ import annotations

import ast
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .events import InMemoryEventHub
from .models import FieldSchema, RegisteredBlock, RegistryCatalog, RegistryEvent


class RegistryCatalogService:
    def __init__(self, blocks_root: str | Path, runtime: str = "modular_diffusers") -> None:
        self.blocks_root = Path(blocks_root)
        self.runtime = runtime
        self.catalog = RegistryCatalog(runtime=runtime)
        self.events = InMemoryEventHub()

    async def refresh(self) -> RegistryCatalog:
        previous_names = set(self.catalog.blocks.keys())
        discovered = self._discover_blocks()
        current_names = set(discovered.keys())

        added = sorted(current_names - previous_names)
        removed = sorted(previous_names - current_names)
        updated = sorted(name for name in current_names & previous_names if asdict(discovered[name]) != asdict(self.catalog.blocks[name]))

        self.catalog = RegistryCatalog(runtime=self.runtime, blocks=discovered)

        for name in added:
            await self.events.publish(
                RegistryEvent(
                    type="registry.block_registered",
                    payload={"runtime": self.runtime, "block_name": name},
                )
            )

        for name in updated:
            await self.events.publish(
                RegistryEvent(
                    type="registry.block_updated",
                    payload={"runtime": self.runtime, "block_name": name},
                )
            )

        for name in removed:
            await self.events.publish(
                RegistryEvent(
                    type="registry.block_removed",
                    payload={"runtime": self.runtime, "block_name": name},
                )
            )

        await self.events.publish(
            RegistryEvent(
                type="registry.catalog_refreshed",
                payload={
                    "runtime": self.runtime,
                    "block_count": len(self.catalog.blocks),
                    "blocks": sorted(self.catalog.blocks.keys()),
                },
            )
        )
        return self.catalog

    def list_blocks(self) -> list[RegisteredBlock]:
        return list(self.catalog.blocks.values())

    def get_block(self, name: str) -> RegisteredBlock | None:
        return self.catalog.blocks.get(name)

    def _discover_blocks(self) -> dict[str, RegisteredBlock]:
        blocks: dict[str, RegisteredBlock] = {}
        if not self.blocks_root.exists():
            return blocks

        for block_dir in sorted(path for path in self.blocks_root.iterdir() if path.is_dir()):
            config_path = block_dir / "modular_config.json"
            block_path = block_dir / "block.py"
            if not config_path.exists() or not block_path.exists():
                continue

            config = json.loads(config_path.read_text(encoding="utf-8"))
            parsed = self._parse_block_file(block_path)
            blocks[block_dir.name] = RegisteredBlock(
                name=block_dir.name,
                runtime=self.runtime,
                class_name=config.get("_class_name"),
                description=parsed.get("description"),
                source_path=str(block_path),
                config_path=str(config_path),
                diffusers_version=config.get("_diffusers_version"),
                requirements=config.get("requirements", []),
                inputs=parsed.get("inputs", []),
                outputs=parsed.get("outputs", []),
            )
        return blocks

    def _parse_block_file(self, path: Path) -> dict[str, Any]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        class_node = next((node for node in tree.body if isinstance(node, ast.ClassDef)), None)
        if class_node is None:
            return {"description": None, "inputs": [], "outputs": []}

        description = None
        inputs: list[FieldSchema] = []
        outputs: list[FieldSchema] = []

        for node in class_node.body:
            if not isinstance(node, ast.FunctionDef):
                continue

            if node.name == "description":
                description = self._extract_returned_string(node)
            elif node.name == "inputs":
                inputs = self._extract_field_schema_list(node, "InputParam", "input")
            elif node.name == "intermediate_outputs":
                outputs = self._extract_field_schema_list(node, "OutputParam", "output")

        return {
            "description": description,
            "inputs": inputs,
            "outputs": outputs,
        }

    def _extract_returned_string(self, node: ast.FunctionDef) -> str | None:
        for child in node.body:
            if isinstance(child, ast.Return):
                value = child.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    return value.value
        return None

    def _extract_field_schema_list(
        self,
        node: ast.FunctionDef,
        constructor_name: str,
        direction: str,
    ) -> list[FieldSchema]:
        for child in node.body:
            if not isinstance(child, ast.Return) or not isinstance(child.value, ast.List):
                continue

            fields: list[FieldSchema] = []
            for element in child.value.elts:
                if not isinstance(element, ast.Call):
                    continue

                func_name = self._call_name(element.func)
                if func_name != constructor_name:
                    continue

                fields.append(
                    FieldSchema(
                        name=self._arg_value(element, 0),
                        direction=direction,  # type: ignore[arg-type]
                        type_name=self._keyword_expr(element, "type_hint"),
                        required=bool(self._keyword_value(element, "required", False)),
                        default=self._keyword_value(element, "default"),
                        description=self._keyword_value(element, "description"),
                    )
                )
            return fields
        return []

    def _call_name(self, func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    def _arg_value(self, call: ast.Call, index: int) -> Any:
        if index >= len(call.args):
            return None
        return self._literal_or_source(call.args[index])

    def _keyword_value(self, call: ast.Call, name: str, default: Any = None) -> Any:
        for keyword in call.keywords:
            if keyword.arg == name:
                return self._literal_or_source(keyword.value)
        return default

    def _keyword_expr(self, call: ast.Call, name: str) -> str | None:
        for keyword in call.keywords:
            if keyword.arg == name:
                return ast.unparse(keyword.value)
        return None

    def _literal_or_source(self, node: ast.AST) -> Any:
        try:
            return ast.literal_eval(node)
        except Exception:
            return ast.unparse(node)

from __future__ import annotations

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Any

from diffusers import ModularPipeline


@dataclass
class ComponentDefinition:
    name: str
    repo_id: str | None = None
    subfolder: str | None = None
    variant: str | None = None
    python_type: str | None = None


@dataclass
class BlockDefinition:
    id: str
    class_name: str | None
    diffusers_version: str | None
    source_path: str
    description: str | None = None
    blocks_class_name: str | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    components: list[ComponentDefinition] = field(default_factory=list)


class RegistryAdapter(ABC):
    @abstractmethod
    def validate(self, source: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, source: Any) -> ModularPipeline:
        raise NotImplementedError

    @abstractmethod
    def normalize(self, loaded: ModularPipeline) -> BlockDefinition:
        raise NotImplementedError

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


FieldDirection = Literal["input", "output"]


@dataclass(slots=True)
class FieldSchema:
    name: str
    direction: FieldDirection
    type_name: str | None = None
    required: bool = False
    default: Any = None
    description: str | None = None


@dataclass(slots=True)
class RegisteredBlock:
    name: str
    runtime: str
    class_name: str | None
    description: str | None
    source_path: str
    config_path: str
    diffusers_version: str | None = None
    requirements: list[list[str]] = field(default_factory=list)
    inputs: list[FieldSchema] = field(default_factory=list)
    outputs: list[FieldSchema] = field(default_factory=list)


@dataclass(slots=True)
class RegistryCatalog:
    runtime: str
    blocks: dict[str, RegisteredBlock] = field(default_factory=dict)


@dataclass(slots=True)
class RegistryEvent:
    type: str
    payload: dict[str, Any]

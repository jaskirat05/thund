# Thund Registry Service

This is a minimal registry service design for Thund's Modular Diffusers blocks.

Its purpose is to:

- discover local block packages
- normalize their metadata into a runtime-agnostic schema
- expose inputs, outputs, and requirements in a consistent format
- broadcast catalog changes to other backend components or a frontend

## Why This Exists

We do not want the rest of Thund to understand raw Modular Diffusers internals.

The registry is the translation layer between:

- runtime-specific block definitions
- backend/frontend-friendly template metadata

## Responsibilities

The registry service should answer:

- what blocks exist?
- what are their inputs?
- what are their outputs?
- what requirements do they declare?
- what version / source metadata do they expose?

It should also emit events like:

- `registry.catalog_refreshed`
- `registry.block_registered`
- `registry.block_updated`
- `registry.block_removed`

## Registry Data Model

Each block is normalized to a `RegisteredBlock`.

Important fields:

- `name`
- `runtime`
- `class_name`
- `description`
- `inputs`
- `outputs`
- `requirements`
- `source_path`

Each input/output is normalized into a `FieldSchema`.

Important fields:

- `name`
- `direction`
- `type_name`
- `required`
- `default`
- `description`

## Discovery Strategy

For now, discovery is file-based and local:

1. enumerate folders under `thund/modular_blocks`
2. read `modular_config.json`
3. parse `block.py`
4. extract `InputParam(...)` and `OutputParam(...)` declarations
5. build a normalized catalog snapshot

This first version uses AST parsing instead of importing the blocks at runtime.

That keeps the registry:

- lightweight
- deterministic
- independent of optional runtime dependencies

## Broadcasting Strategy

The registry should not know who is listening.

It emits structured events through an event hub interface. Consumers can be:

- SSE endpoint
- WebSocket endpoint
- backend orchestration service
- frontend subscription bridge

## Initial Event Model

Example refresh event:

```json
{
  "type": "registry.catalog_refreshed",
  "runtime": "modular_diffusers",
  "block_count": 3,
  "blocks": [
    "image-resize-block",
    "prompt-template-block",
    "threshold-mask-block"
  ]
}
```

Example block registration event:

```json
{
  "type": "registry.block_registered",
  "runtime": "modular_diffusers",
  "block_name": "image-resize-block"
}
```

## Next Step

After this minimal registry works, the next step is to put a thin API in front of it:

- `GET /registry/blocks`
- `GET /registry/blocks/{name}`
- `POST /registry/refresh`
- `GET /registry/events`

That will be enough for a frontend to discover available blocks and update live when the catalog changes.

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .catalog import RegistryCatalogService


ROOT = Path(__file__).resolve().parent.parent
BLOCKS_ROOT = ROOT / "modular_blocks"

app = FastAPI(title="Thund Registry Service", version="0.1.0")
registry = RegistryCatalogService(BLOCKS_ROOT)


@app.on_event("startup")
async def startup() -> None:
    await registry.refresh()


@app.get("/registry/blocks")
async def list_blocks() -> dict:
    return {
        "runtime": registry.runtime,
        "blocks": [asdict(block) for block in registry.list_blocks()],
    }


@app.get("/registry/blocks/{name}")
async def get_block(name: str) -> dict:
    block = registry.get_block(name)
    if block is None:
        raise HTTPException(status_code=404, detail=f"Unknown block: {name}")
    return asdict(block)


@app.post("/registry/refresh")
async def refresh() -> dict:
    catalog = await registry.refresh()
    return {
        "runtime": catalog.runtime,
        "block_count": len(catalog.blocks),
        "blocks": sorted(catalog.blocks.keys()),
    }


@app.get("/registry/events")
async def stream_events() -> StreamingResponse:
    async def event_stream():
        async for event in registry.events.subscribe():
            payload = {"type": event.type, **event.payload}
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

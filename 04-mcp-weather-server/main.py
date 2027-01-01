"""Vercel FastAPI app for 04-mcp-weather-server (JSON-RPC 2.0 over HTTP + REST)."""

from __future__ import annotations

import pathlib
from typing import Any

from fastapi import Body, FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, Response
import httpx

from weather_server import PROTOCOL_VERSION, TOOLS, handle_request

BASE_DIR = pathlib.Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "public" / "index.html"

app = FastAPI(title="MCP Weather Server", version="1.0.0")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "protocol": PROTOCOL_VERSION, "tools": len(TOOLS)}


@app.get("/api/tools")
def list_tools() -> dict[str, object]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "serverInfo": {"name": "weather", "version": "1.0.0"},
        "transport": "JSON-RPC 2.0 over HTTP (POST /api/mcp) & stdio (weather_server.py)",
        "tools": TOOLS,
    }


@app.post("/api/mcp")
async def mcp_rpc(payload: dict[str, Any] = Body(...)) -> Response:
    async with httpx.AsyncClient() as client:
        resp = await handle_request(payload, client=client)
    if resp is None:
        return Response(status_code=204)
    return JSONResponse(content=resp)


@app.get("/api/alerts")
async def alerts(state: str = Query(..., min_length=1, max_length=10)) -> dict[str, Any]:
    async with httpx.AsyncClient() as client:
        rpc_resp = await handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_alerts", "arguments": {"state": state}},
            },
            client=client,
        )
    return rpc_resp or {}


@app.get("/api/forecast")
async def forecast(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
) -> dict[str, Any]:
    async with httpx.AsyncClient() as client:
        rpc_resp = await handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "get_forecast",
                    "arguments": {"latitude": latitude, "longitude": longitude},
                },
            },
            client=client,
        )
    return rpc_resp or {}


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)

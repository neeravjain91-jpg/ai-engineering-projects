"""Vercel FastAPI app for 04-mcp-weather-server — MCP Protocol Workbench & Live Telemetry."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from fastapi import Body, FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, Response
import httpx

from weather_server import NWS_API_BASE, PROTOCOL_VERSION, TOOLS, USER_AGENT, handle_request

BASE_DIR = pathlib.Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "public" / "index.html"

CITY_PRESETS = [
    {"id": "sf", "name": "San Francisco, CA", "state": "CA", "lat": 37.7749, "lon": -122.4194, "mx": 16, "my": 42},
    {"id": "sea", "name": "Seattle, WA", "state": "WA", "lat": 47.6062, "lon": -122.3321, "mx": 17, "my": 16},
    {"id": "den", "name": "Denver, CO", "state": "CO", "lat": 39.7392, "lon": -104.9903, "mx": 40, "my": 42},
    {"id": "aus", "name": "Austin, TX", "state": "TX", "lat": 30.2672, "lon": -97.7431, "mx": 49, "my": 72},
    {"id": "chi", "name": "Chicago, IL", "state": "IL", "lat": 41.8781, "lon": -87.6298, "mx": 62, "my": 34},
    {"id": "mia", "name": "Miami, FL", "state": "FL", "lat": 25.7617, "lon": -80.1918, "mx": 79, "my": 84},
    {"id": "nyc", "name": "New York, NY", "state": "NY", "lat": 40.7128, "lon": -74.0060, "mx": 85, "my": 36},
    {"id": "bos", "name": "Boston, MA", "state": "MA", "lat": 42.3601, "lon": -71.0589, "mx": 91, "my": 28},
]

app = FastAPI(title="MCP Weather Workbench", version="2.0.0")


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
        "presets": CITY_PRESETS,
    }


@app.post("/api/mcp")
async def mcp_rpc(payload: dict[str, Any] = Body(...)) -> Response:
    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        resp = await handle_request(payload, client=client)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    if resp is None:
        return Response(status_code=204, headers={"X-MCP-Latency-Ms": str(elapsed_ms)})
    return JSONResponse(content=resp, headers={"X-MCP-Latency-Ms": str(elapsed_ms)})


@app.get("/api/alerts")
async def alerts(state: str = Query(..., min_length=1, max_length=10)) -> dict[str, Any]:
    code = state.strip().upper()
    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        rpc_resp = await handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_alerts", "arguments": {"state": code}},
            },
            client=client,
        )
        structured: list[dict[str, Any]] = []
        severity_counts: dict[str, int] = {}
        if len(code) == 2 and code.isalpha():
            try:
                r = await client.get(
                    f"{NWS_API_BASE}/alerts/active/area/{code}",
                    headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"},
                    timeout=15.0,
                )
                r.raise_for_status()
                for feat in (r.json().get("features") or [])[:20]:
                    props = feat.get("properties", {})
                    sev = props.get("severity") or "Unknown"
                    severity_counts[sev] = severity_counts.get(sev, 0) + 1
                    structured.append(
                        {
                            "event": props.get("event", "Alert"),
                            "severity": sev,
                            "urgency": props.get("urgency", "Unknown"),
                            "area": props.get("areaDesc", "Unknown"),
                            "headline": props.get("headline") or "",
                            "description": props.get("description") or "",
                        }
                    )
            except (httpx.HTTPError, ValueError):
                pass
    return {
        "state": code,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "severity_counts": severity_counts,
        "alerts": structured,
        "rpc": rpc_resp or {},
    }


@app.get("/api/forecast")
async def forecast(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
) -> dict[str, Any]:
    t0 = time.perf_counter()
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
        periods: list[dict[str, Any]] = []
        office = ""
        try:
            pts = await client.get(
                f"{NWS_API_BASE}/points/{latitude},{longitude}",
                headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"},
                timeout=15.0,
            )
            pts.raise_for_status()
            pjson = pts.json().get("properties", {})
            office = f"{pjson.get('gridId', '')} ({pjson.get('gridX', '')},{pjson.get('gridY', '')})"
            fc_url = pjson.get("forecast")
            if fc_url:
                fc = await client.get(
                    fc_url,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"},
                    timeout=15.0,
                )
                fc.raise_for_status()
                for item in (fc.json().get("properties", {}).get("periods") or [])[:8]:
                    periods.append(
                        {
                            "name": item.get("name", ""),
                            "temperature": item.get("temperature"),
                            "unit": item.get("temperatureUnit", "F"),
                            "windSpeed": item.get("windSpeed", ""),
                            "windDirection": item.get("windDirection", ""),
                            "shortForecast": item.get("shortForecast", ""),
                            "detailedForecast": item.get("detailedForecast", ""),
                            "isDaytime": item.get("isDaytime", True),
                            "precipProb": (item.get("probabilityOfPrecipitation") or {}).get("value"),
                        }
                    )
        except (httpx.HTTPError, ValueError):
            pass

    return {
        "latitude": latitude,
        "longitude": longitude,
        "grid_office": office,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "periods": periods,
        "rpc": rpc_resp or {},
    }


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)

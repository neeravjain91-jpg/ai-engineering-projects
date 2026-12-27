"""Minimal MCP Weather Server over stdio (JSON-RPC 2.0).

Matches the official Model Context Protocol quickstart:
  https://modelcontextprotocol.io/quickstart/server
Exposes two tools backed by the US National Weather Service API:
  - get_alerts(state)
  - get_forecast(latitude, longitude)

CRITICAL: Never print() to stdout in a stdio MCP server. All logs go to stderr.

Example Claude Desktop config:
{
  "mcpServers": {
    "weather": {
      "command": "python",
      "args": ["c:/Users/ASUS/Downloads/github/ai-projects/04-mcp-weather-server/weather_server.py"]
    }
  }
}
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any
import httpx

NWS_API_BASE = "https://api.weather.gov"
USER_AGENT = "neerav-weather-mcp/1.0"
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "get_alerts",
        "description": "Get active weather alerts for a US state (two-letter code, e.g. CA, NY).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Two-letter US state code (e.g. CA, TX, NY)",
                }
            },
            "required": ["state"],
        },
    },
    {
        "name": "get_forecast",
        "description": "Get weather forecast for geographic coordinates in the United States.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "description": "Latitude of the location"},
                "longitude": {"type": "number", "description": "Longitude of the location"},
            },
            "required": ["latitude", "longitude"],
        },
    },
]


def log(msg: str) -> None:
    print(f"[weather-mcp] {msg}", file=sys.stderr, flush=True)


async def fetch_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/geo+json"}
    try:
        resp = await client.get(url, headers=headers, timeout=20.0)
        resp.raise_for_status()
        return resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        log(f"HTTP error for {url}: {exc}")
        return None


def format_alert(feature: dict[str, Any]) -> str:
    props = feature.get("properties", {})
    return (
        f"Event: {props.get('event', 'Unknown')}\n"
        f"Area: {props.get('areaDesc', 'Unknown')}\n"
        f"Severity: {props.get('severity', 'Unknown')}\n"
        f"Description: {props.get('description', 'No description available')}"
    )


async def get_alerts(state: str, client: httpx.AsyncClient | None = None) -> str:
    code = state.strip().upper()
    if len(code) != 2 or not code.isalpha():
        return "Invalid state code. Provide a two-letter US state code (e.g. CA, NY)."
    url = f"{NWS_API_BASE}/alerts/active/area/{code}"
    if client is None:
        async with httpx.AsyncClient() as owned:
            data = await fetch_json(owned, url)
    else:
        data = await fetch_json(client, url)
    if not data or "features" not in data:
        return "Unable to fetch alerts or no alerts found."
    if not data["features"]:
        return f"No active alerts for {code}."
    return "\n---\n".join(format_alert(f) for f in data["features"])


async def get_forecast(
    latitude: float, longitude: float, client: httpx.AsyncClient | None = None
) -> str:
    points_url = f"{NWS_API_BASE}/points/{latitude},{longitude}"
    async def _run(c: httpx.AsyncClient) -> str:
        points = await fetch_json(c, points_url)
        forecast_url = (points or {}).get("properties", {}).get("forecast")
        if not forecast_url:
            return "Unable to fetch forecast data for this location."
        forecast = await fetch_json(c, forecast_url)
        periods = (forecast or {}).get("properties", {}).get("periods", [])
        if not periods:
            return "Unable to fetch detailed forecast periods."
        out = []
        for p in periods[:5]:
            out.append(
                f"{p.get('name', 'Period')}:\n"
                f"Temperature: {p.get('temperature')}°{p.get('temperatureUnit', 'F')}\n"
                f"Wind: {p.get('windSpeed', '')} {p.get('windDirection', '')}\n"
                f"Forecast: {p.get('detailedForecast', '')}"
            )
        return "\n---\n".join(out)

    if client is None:
        async with httpx.AsyncClient() as owned:
            return await _run(owned)
    return await _run(client)


async def handle_request(
    req: dict[str, Any], client: httpx.AsyncClient | None = None
) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "weather", "version": "1.0.0"},
        }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "get_alerts":
            text = await get_alerts(str(args.get("state", "")), client=client)
        elif name == "get_forecast":
            text = await get_forecast(
                float(args["latitude"]), float(args["longitude"]), client=client
            )
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def serve_stdio() -> None:
    log("Started weather MCP server on stdio")
    async with httpx.AsyncClient() as client:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = await handle_request(req, client=client)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(serve_stdio())

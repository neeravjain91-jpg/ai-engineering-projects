import json
import pathlib
import subprocess
import sys
import httpx
import pytest
from weather_server import handle_request


def make_mock_client() -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/alerts/active/area/CA" in url:
            return httpx.Response(
                200,
                json={"features": [{"properties": {"event": "Heat Advisory", "areaDesc": "Santa Clara", "severity": "Moderate", "description": "Hot."}}]},
            )
        if "/points/37.7749,-122.4194" in url:
            return httpx.Response(200, json={"properties": {"forecast": "https://api.weather.gov/gridpoints/MTR/85,105/forecast"}})
        if "/gridpoints/MTR/85,105/forecast" in url:
            return httpx.Response(
                200,
                json={"properties": {"periods": [{"name": "Today", "temperature": 68, "temperatureUnit": "F", "windSpeed": "12 mph", "windDirection": "W", "detailedForecast": "Sunny."}]}},
            )
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_initialize_and_tools_list():
    init = await handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "weather"
    listed = await handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} == {"get_alerts", "get_forecast"}


@pytest.mark.asyncio
async def test_get_alerts_and_forecast_mocked():
    async with make_mock_client() as client:
        alerts = await handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_alerts", "arguments": {"state": "CA"}}}, client=client)
        assert "Heat Advisory" in alerts["result"]["content"][0]["text"]
        forecast = await handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_forecast", "arguments": {"latitude": 37.7749, "longitude": -122.4194}}}, client=client)
        assert "68°F" in forecast["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_unknown_tool_returns_error():
    resp = await handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "missing", "arguments": {}}})
    assert resp["error"]["code"] == -32601


def test_stdio_subprocess_roundtrip():
    server = pathlib.Path(__file__).with_name("weather_server.py")
    payload = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    )
    proc = subprocess.run([sys.executable, str(server)], input=payload, text=True, capture_output=True, timeout=15, check=True)
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["name"] == "weather"
    assert len(lines[1]["result"]["tools"]) == 2

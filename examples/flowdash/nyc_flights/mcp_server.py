"""
A small MCP server over stdio for the NYC flights demo: airport facts and
great-circle distances from the airports table, for the assistant to look up.

It speaks MCP's newline-delimited JSON-RPC with the standard library and
DuckDB only, so it needs nothing the app does not already have:

    python mcp_server.py
"""
import json
import math
import sys

from pathlib import Path

import duckdb

AIRPORTS = Path(__file__).parent / "data" / "flights" / "airports.parquet"

TOOLS = [
    {
        "name": "airport_info",
        "description": "Name, location, altitude and time zone of an airport, by its three-letter FAA code.",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "FAA code, e.g. JFK"}},
            "required": ["code"],
        },
    },
    {
        "name": "route_distance",
        "description": "Great-circle distance in miles between two airports, by FAA code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "FAA code of the first airport"},
                "dest": {"type": "string", "description": "FAA code of the second airport"},
            },
            "required": ["origin", "dest"],
        },
    },
]


def airport(code: str) -> dict | None:
    rows = duckdb.execute(
        "SELECT faa, name, lat, lon, alt, tzone FROM read_parquet(?) WHERE faa = ?",
        [str(AIRPORTS), code.strip().upper()],
    ).fetchall()
    if not rows:
        return None
    return dict(zip(("faa", "name", "lat", "lon", "altitude_ft", "time_zone"), rows[0], strict=True))


def miles(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def call(name: str, args: dict) -> tuple[str, bool]:
    args = {key: str(value) for key, value in args.items()} if isinstance(args, dict) else {}
    if name == "airport_info":
        found = airport(args.get("code", ""))
        if found is None:
            return f"No airport with FAA code {args.get('code')!r}.", True
        return json.dumps(found), False
    if name == "route_distance":
        a, b = airport(args.get("origin", "")), airport(args.get("dest", ""))
        if a is None or b is None:
            return "Both airports need a known FAA code.", True
        return json.dumps({"origin": a["faa"], "dest": b["faa"], "miles": round(miles(a, b))}), False
    return f"Unknown tool {name!r}.", True


def handle(message: dict) -> dict | None:
    method, params = message.get("method"), message.get("params") or {}
    if "id" not in message:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": params.get("protocolVersion", "2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "nyc-airports", "version": "1.0"},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        text, is_error = call(params.get("name", ""), params.get("arguments") or {})
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    elif method == "ping":
        result = {}
    else:
        return error(message["id"], -32601, f"Unknown method {method}")
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def error(id_: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def reply_to(line: str) -> dict | None:
    """The reply to one line, a JSON-RPC error when it cannot be read or handled, so the server keeps running."""
    try:
        message = json.loads(line)
    except ValueError as exc:
        return error(None, -32700, f"Parse error: {exc}")
    if not isinstance(message, dict):
        return error(None, -32600, "Invalid request: expected a JSON object.")
    try:
        return handle(message)
    except Exception as exc:
        return error(message.get("id"), -32603, f"Internal error: {exc}")


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        reply = reply_to(line)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

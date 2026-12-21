"""Fidel as an MCP server: search_amharic and ask_amharic, written once (fidel.mcp.tools).

Two transports:
- stdio, `uv run python -m fidel.mcp`: a thin HTTP client of the running API (FIDEL_API_URL),
  for Claude Desktop and other local clients. It imports no torch and no retrieval code.
- streamable HTTP at /mcp inside the FastAPI app (fidel.api.mcp_http), calling the API's
  engine in-process, behind `Authorization: Bearer <MCP_API_KEY>`.
"""

"""MCP Client — connects to the Fracture Triage MCP Server via stdio."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


_SERVER_SCRIPT = str(Path(__file__).resolve().parent / "medical_mcp_server.py")
_PYTHON_EXE = sys.executable


def _normalize_mcp_result(raw):
    """Convert MCP SDK results into JSON-serializable Python objects."""
    content = getattr(raw, "content", None)
    is_error = bool(getattr(raw, "isError", False))

    if not content:
        if hasattr(raw, "model_dump"):
            return raw.model_dump()
        return raw

    normalized_parts = []
    text_parts = []

    for part in content:
        if hasattr(part, "text"):
            text = part.text
            text_parts.append(text)
            try:
                normalized_parts.append(json.loads(text))
            except json.JSONDecodeError:
                normalized_parts.append(text)
        elif hasattr(part, "model_dump"):
            normalized_parts.append(part.model_dump())
        else:
            normalized_parts.append(str(part))

    if len(normalized_parts) == 1 and not is_error:
        return normalized_parts[0]

    if is_error:
        message = "\n".join(text_parts).strip() or str(normalized_parts)
        return {
            "error": message,
            "is_error": True,
            "content": normalized_parts,
        }

    return {
        "is_error": False,
        "content": normalized_parts,
    }


class MCPClient:
    """Synchronous wrapper around the async MCP client SDK."""

    def __init__(self, server_script=None, python_exe=None):
        self.server_script = server_script or _SERVER_SCRIPT
        self.python_exe = python_exe or _PYTHON_EXE
        self._tools = []
        self._session = None
        self._loop = None
        self._connected = False
        self._exit_stack = None

    def connect(self):
        """Spawn the MCP server and establish a session."""
        self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self._async_connect())
        self._connected = True

    async def _async_connect(self):
        from contextlib import AsyncExitStack

        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()

        server_params = StdioServerParameters(
            command=self.python_exe,
            args=[self.server_script],
            env={
                "PATH": str(Path(self.python_exe).parent),
                "PYTHONPATH": str(Path(self.server_script).resolve().parent.parent),
            },
        )

        read_stream, write_stream = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )

        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )

        await self._session.initialize()

        tools_response = await self._session.list_tools()
        self._tools = tools_response.tools

    def disconnect(self):
        """Close the MCP session and stop the server."""
        if self._exit_stack and self._loop:
            try:
                self._loop.run_until_complete(self._exit_stack.aclose())
            except RuntimeError:
                pass
        if self._loop:
            try:
                self._loop.close()
            except RuntimeError:
                pass
        self._connected = False
        self._session = None
        self._tools = []

    def available_tools(self):
        """Return list of discovered tool schemas."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.inputSchema,
            }
            for t in self._tools
        ]

    def tool_names(self):
        """Return just the tool names."""
        return [t.name for t in self._tools]

    def call_tool(self, tool_name, **kwargs):
        """Call an MCP tool by name. Returns parsed JSON result."""
        if not self._connected:
            raise RuntimeError("Not connected. Call connect() first.")

        raw = self._loop.run_until_complete(
            self._async_call_tool(tool_name, kwargs)
        )
        return _normalize_mcp_result(raw)

    async def _async_call_tool(self, tool_name, arguments):
        return await self._session.call_tool(tool_name, arguments=arguments)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()


class SSEMCPClient:
    """MCP client that connects to a running MCP server over SSE (HTTP).

    Unlike ``MCPClient`` which spawns the server as a subprocess,
    this client expects the server to already be running and reachable
    at ``server_url``.
    """

    def __init__(self, server_url: str = "http://127.0.0.1:8001/sse"):
        self.server_url = server_url
        self._tools: list = []
        self._session = None
        self._loop = None
        self._connected = False
        self._exit_stack = None

    def connect(self):
        """Connect to an already-running MCP server via SSE."""
        self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self._async_connect())
        self._connected = True

    async def _async_connect(self):
        from contextlib import AsyncExitStack
        from mcp.client.sse import sse_client

        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()

        read_stream, write_stream = await self._exit_stack.enter_async_context(
            sse_client(self.server_url)
        )

        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )

        await self._session.initialize()

        tools_response = await self._session.list_tools()
        self._tools = tools_response.tools

    def disconnect(self):
        """Close the SSE connection."""
        if self._exit_stack and self._loop:
            try:
                self._loop.run_until_complete(self._exit_stack.aclose())
            except RuntimeError:
                pass
        if self._loop:
            try:
                self._loop.close()
            except RuntimeError:
                pass
        self._connected = False
        self._session = None
        self._tools = []

    def available_tools(self) -> list[dict]:
        """Return list of discovered tool schemas."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.inputSchema,
            }
            for t in self._tools
        ]

    def tool_names(self) -> list[str]:
        """Return just the tool names."""
        return [t.name for t in self._tools]

    def call_tool(self, tool_name: str, **kwargs):
        """Call an MCP tool by name. Returns parsed JSON result."""
        if not self._connected:
            raise RuntimeError("Not connected. Call connect() first.")

        raw = self._loop.run_until_complete(
            self._async_call_tool(tool_name, kwargs)
        )
        return _normalize_mcp_result(raw)

    async def _async_call_tool(self, tool_name, arguments):
        return await self._session.call_tool(tool_name, arguments=arguments)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()

"""MCP Server — exposes PubMed, ICD-10, and FDA as discoverable MCP tools."""

import json
import sys
import time
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mcp.server.fastmcp import FastMCP

from clinical_agent.medical_reference_tools import (
    AuditLogger,
    search_pubmed as _search_pubmed,
    lookup_icd10 as _lookup_icd10,
    search_fda_drugs as _search_fda_drugs,
    TOOL_REGISTRY,
)

mcp = FastMCP(
    "Fracture Triage MCP Server",
    instructions=(
        "This server provides medical reference tools for fracture triage. "
        "Use search_pubmed for literature, lookup_icd10 for diagnosis codes, "
        "and search_fda_drugs for medication information."
    ),
    host="127.0.0.1",
    port=8001,
)

_audit = AuditLogger()


@mcp.tool()
def search_pubmed(query: str, max_results: int = 3) -> str:
    """Search PubMed for peer-reviewed medical literature about fractures."""
    t0 = time.perf_counter()
    try:
        results = _search_pubmed(query, max_results=max_results)
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("PubMed", query, "success", f"Returned {len(results)} result(s)", elapsed)
        return json.dumps(results, indent=2)
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("PubMed", query, "error", str(exc)[:200], elapsed)
        return json.dumps({"error": str(exc)})


@mcp.tool()
def lookup_icd10(query: str, max_results: int = 5) -> str:
    """Look up ICD-10-CM diagnosis codes for fracture descriptions."""
    t0 = time.perf_counter()
    try:
        results = _lookup_icd10(query, max_results=max_results)
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("ICD-10", query, "success", f"Returned {len(results)} result(s)", elapsed)
        return json.dumps(results, indent=2)
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("ICD-10", query, "error", str(exc)[:200], elapsed)
        return json.dumps({"error": str(exc)})


@mcp.tool()
def search_fda_drugs(query: str, limit: int = 3) -> str:
    """Search openFDA for drug label information relevant to fracture care."""
    t0 = time.perf_counter()
    try:
        results = _search_fda_drugs(query, limit=limit)
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("FDA-Drug", query, "success", f"Returned {len(results)} result(s)", elapsed)
        return json.dumps(results, indent=2)
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        _audit.log("FDA-Drug", query, "error", str(exc)[:200], elapsed)
        return json.dumps({"error": str(exc)})


@mcp.resource("config://tool-registry")
def get_tool_registry() -> str:
    """Returns the full tool registry with schemas and descriptions."""
    return json.dumps(TOOL_REGISTRY, indent=2)


if __name__ == "__main__":
    import sys as _sys

    _transport = _sys.argv[1] if len(_sys.argv) > 1 else "sse"

    if _transport == "sse":
        print("Starting MCP server on http://127.0.0.1:8001 (SSE transport)")
        mcp.run(transport="sse")
    else:
        mcp.run(transport="stdio")

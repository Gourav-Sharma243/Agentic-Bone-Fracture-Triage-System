"""MCP Tools — PubMed, ICD-10, and FDA drug-info API clients with audit logging."""

import json
import time
import datetime
from pathlib import Path

import requests


TOOL_REGISTRY = [
    {
        "name": "search_pubmed",
        "description": (
            "Search PubMed (NCBI) for peer-reviewed medical literature. "
            "Use for finding clinical studies, treatment guidelines, and "
            "diagnostic research related to fractures and musculoskeletal injuries."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "Medical/scientific search query (e.g. 'distal radius fracture management guidelines')",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of articles to return",
                "default": 3,
            },
        },
        "returns": "List of articles with pmid, title, authors, source, pubdate, url",
    },
    {
        "name": "lookup_icd10",
        "description": (
            "Look up ICD-10-CM diagnosis codes from the NLM Clinical Tables. "
            "Use for finding standardised billing/diagnosis codes that match "
            "a clinical description of a fracture or injury."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "Clinical description to search (e.g. 'fracture distal radius')",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of codes to return",
                "default": 5,
            },
        },
        "returns": "List of dicts with code and description",
    },
    {
        "name": "search_fda_drugs",
        "description": (
            "Search openFDA drug labels for medication information. "
            "Use for finding pain management drugs, their indications, "
            "warnings, and dosage information relevant to fracture care."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "Drug name to search (e.g. 'ibuprofen', 'acetaminophen')",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of drug labels to return",
                "default": 3,
            },
        },
        "returns": "List of dicts with brand_name, generic_name, indications, warnings, dosage",
    },
]


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_AUDIT_PATH = _PROJECT_ROOT / "results" / "mcp_audit_log.json"


class AuditLogger:
    """Append-only JSON audit log for MCP tool calls."""

    def __init__(self, path=None):
        self.path = Path(path) if path else _DEFAULT_AUDIT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def log(self, tool_name, query, status, response_summary, elapsed_ms):
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tool": tool_name,
            "query": query,
            "status": status,
            "response_summary": response_summary,
            "elapsed_ms": round(elapsed_ms, 1),
        }
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            existing = []
        existing.append(entry)
        self.path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return entry

    def get_log(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return []


PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def search_pubmed(query, max_results=3, timeout=10):
    """Search PubMed for articles matching *query*.

    Returns a list of dicts with keys: pmid, title, authors, source, pubdate, url.
    """
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }
    r = requests.get(PUBMED_SEARCH_URL, params=search_params, timeout=timeout)
    r.raise_for_status()
    id_list = r.json().get("esearchresult", {}).get("idlist", [])

    if not id_list:
        return []

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(id_list),
        "retmode": "json",
    }
    r = requests.get(PUBMED_FETCH_URL, params=fetch_params, timeout=timeout)
    r.raise_for_status()
    result_data = r.json().get("result", {})

    articles = []
    for pmid in id_list:
        info = result_data.get(pmid, {})
        authors_raw = info.get("authors", [])
        author_names = [a.get("name", "") for a in authors_raw][:3]
        if len(authors_raw) > 3:
            author_names.append("et al.")

        articles.append({
            "pmid": pmid,
            "title": info.get("title", "N/A"),
            "authors": ", ".join(author_names),
            "source": info.get("source", "N/A"),
            "pubdate": info.get("pubdate", "N/A"),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })

    return articles


ICD10_URL = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"


def lookup_icd10(query, max_results=5, timeout=10):
    """Look up ICD-10-CM codes for a clinical description.

    The NLM Clinical Tables API uses word-prefix matching, so shorter
    queries work better.  If the original query returns nothing we
    automatically retry with progressively simpler versions.

    Returns a list of dicts with keys: code, description.
    """
    def _fetch(q):
        params = {
            "sf": "code,name",
            "terms": q,
            "maxList": max_results,
        }
        r = requests.get(ICD10_URL, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()

        codes_list = data[1] if len(data) > 1 else []
        details = data[3] if len(data) > 3 else []

        results = []
        for i, code in enumerate(codes_list):
            desc = details[i][1] if i < len(details) and len(details[i]) > 1 else "N/A"
            results.append({"code": code, "description": desc})
        return results

    # Try the original query first
    results = _fetch(query)
    if results:
        return results

    # Build simpler fallback queries by keeping only key medical words
    stop_words = {"of", "the", "and", "in", "a", "an", "for", "with", "to", "on", "at", "by"}
    words = [w for w in query.lower().replace(",", "").split() if w not in stop_words]

    # Try just the significant words (e.g. "fracture distal radius pediatric" → "fracture distal radius")
    if len(words) > 3:
        shorter = " ".join(words[:3])
        results = _fetch(shorter)
        if results:
            return results

    # Try just 2 words (e.g. "fracture radius")
    if len(words) >= 2:
        two_word = " ".join(words[:2])
        results = _fetch(two_word)
        if results:
            return results

    # Last resort: try reversed 2-word query (e.g. "radius fracture")
    if len(words) >= 2:
        reversed_q = " ".join(words[:2][::-1])
        results = _fetch(reversed_q)
        if results:
            return results

    return []


FDA_DRUG_URL = "https://api.fda.gov/drug/label.json"


def search_fda_drugs(query, limit=3, timeout=10):
    """Search openFDA for drug label information.

    The *query* should be an actual drug name (e.g. 'ibuprofen'),
    not a description.  We search both generic_name and brand_name
    using OR so either field can match.

    Returns a list of dicts with keys: brand_name, generic_name,
    indications, warnings, dosage.
    """
    # Use OR so matching either generic or brand name is sufficient
    params = {
        "search": f'openfda.generic_name:"{query}" OR openfda.brand_name:"{query}"',
        "limit": limit,
    }
    r = requests.get(FDA_DRUG_URL, params=params, timeout=timeout)
    r.raise_for_status()
    results_raw = r.json().get("results", [])

    drugs = []
    for item in results_raw:
        openfda = item.get("openfda", {})
        brand = openfda.get("brand_name", ["N/A"])
        generic = openfda.get("generic_name", ["N/A"])

        def _first_text(field_name, max_len=300):
            vals = item.get(field_name, ["N/A"])
            text = vals[0] if vals else "N/A"
            return text[:max_len] + "…" if len(text) > max_len else text

        drugs.append({
            "brand_name": brand[0] if brand else "N/A",
            "generic_name": generic[0] if generic else "N/A",
            "indications": _first_text("indications_and_usage"),
            "warnings": _first_text("warnings"),
            "dosage": _first_text("dosage_and_administration"),
        })

    return drugs


class MCPToolkit:
    """Wraps PubMed / ICD-10 / FDA functions with a shared audit log."""

    def __init__(self, audit_path=None):
        self.audit = AuditLogger(audit_path)

    def _timed_call(self, tool_name, func, query, **kwargs):
        t0 = time.perf_counter()
        try:
            result = func(query, **kwargs)
            elapsed = (time.perf_counter() - t0) * 1000
            summary = f"Returned {len(result)} result(s)"
            self.audit.log(tool_name, query, "success", summary, elapsed)
            return result
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            self.audit.log(tool_name, query, "error", str(exc)[:200], elapsed)
            return []

    def search_pubmed(self, query, max_results=3):
        return self._timed_call("PubMed", search_pubmed, query, max_results=max_results)

    def lookup_icd10(self, query, max_results=5):
        return self._timed_call("ICD-10", lookup_icd10, query, max_results=max_results)

    def search_fda_drugs(self, query, limit=3):
        return self._timed_call("FDA-Drug", search_fda_drugs, query, limit=limit)

    def get_audit_log(self):
        return self.audit.get_log()

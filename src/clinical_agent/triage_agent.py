"""Level 3 — LLM-powered Triage Agent using Gemini + MCP tools."""

import base64
import json
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    for line in _ENV_FILE.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

from google import genai
from google.genai import types


PLANNING_PROMPT = """\
You are a medical AI triage assistant. Given information about an X-ray analysis,
decide which medical reference tools to call and what queries to use.

Available tools:
{tools_description}

X-ray analysis context:
- Fracture probability: {fracture_prob:.1%}
- Predicted class: {predicted_class}
- Decision threshold: {threshold}

You are also provided with the X-ray image. Examine it carefully to determine:
- The body region/part shown (e.g. wrist, hand, femur, hip, shoulder, ankle, elbow, spine, pelvis, etc.)
- Any visible abnormalities consistent with the model's prediction
- Use this information to formulate precise, targeted tool queries

CRITICAL QUERY FORMAT RULES:

1. **lookup_icd10**: The ICD-10 API uses word-prefix matching. You MUST use SHORT,
   SIMPLE queries of 2-3 words maximum. DO NOT use long descriptive phrases.
   GOOD examples: "fracture radius", "Colles fracture", "fracture ulna",
                  "fracture wrist", "fracture femur", "fracture humerus"
   BAD examples:  "fracture of distal radius and ulna",
                  "pediatric fracture of distal end of radius"
   If you need codes for multiple bones, make SEPARATE tool calls for each.

2. **search_fda_drugs**: The FDA API searches by DRUG NAME only. You MUST provide
   an actual medication name, NOT a description of what you want.
   GOOD examples: "ibuprofen", "acetaminophen", "naproxen", "ketorolac"
   BAD examples:  "pediatric analgesics for acute fracture pain",
                  "pain management for bone fractures"
   For fracture pain, search for common analgesics like "ibuprofen" or "acetaminophen".

3. **search_pubmed**: Use descriptive medical queries as normal.

Instructions:
1. Decide which tools are relevant for this case. You should almost always use
   ICD-10 and PubMed. Only use FDA drug search if a fracture is detected.
2. For each tool, formulate queries following the CRITICAL QUERY FORMAT RULES above.
3. For ICD-10, prefer making multiple calls with short queries over one call with a long query.
4. For FDA drugs, always use a specific drug name (e.g. "ibuprofen", "acetaminophen").

Respond in this exact JSON format (no markdown, no extra text):
{{
  "reasoning": "Brief explanation of your tool selection strategy",
  "body_part": "The specific body part/region shown in the X-ray",
  "tool_calls": [
    {{"tool": "tool_name", "arguments": {{"param": "value"}}}},
    ...
  ]
}}
"""

SYNTHESIS_PROMPT = """\
You are a medical AI triage assistant writing a clinical triage report.
Synthesize the following information into a clear, structured clinical report.

## X-RAY ANALYSIS
- Fracture probability: {fracture_prob:.1%}
- Predicted class: {predicted_class}
- Body region: {body_region}
- Triage priority: {triage_level}

You are also provided with the original X-ray image and a Grad-CAM heatmap overlay.
The Grad-CAM heatmap highlights the regions of the image that the deep learning model
focused on when making its prediction. Brighter/warmer colors indicate higher attention.

## MCP TOOL RESULTS
{tool_results_text}

Write a clinical triage report with these sections:
1. **Clinical Summary** (2-3 sentences: what was found, confidence level, urgency.
   Reference what you observe in the X-ray image and where the Grad-CAM highlights focus.)
2. **Diagnosis Codes** (list the most relevant ICD-10 codes from the results)
3. **Evidence-Based Guidance** (cite specific PubMed articles from the results)
4. **Pain Management** (if applicable, reference FDA drug info from the results)
5. **Recommended Next Steps** (actionable clinical recommendations)

Rules:
- Be concise and clinical in tone.
- Only reference information that was actually returned by the tools.
- If a tool returned no results, note that and skip that section.
- Include PubMed URLs when citing articles.
- Do NOT make up information not present in the tool results.
- Reference what you see in the X-ray and Grad-CAM overlay when relevant.

Respond with ONLY the report text (markdown formatted), no JSON wrapping.
"""


def _triage_priority(fracture_prob, threshold):
    if fracture_prob >= threshold + 0.2:
        return {"level": "URGENT", "color": "#ef4444", "description": "High confidence fracture — immediate review required"}
    elif fracture_prob >= threshold:
        return {"level": "MODERATE", "color": "#f59e0b", "description": "Possible fracture — prioritise for review"}
    else:
        return {"level": "ROUTINE", "color": "#22c55e", "description": "Low fracture probability — routine follow-up"}


def _build_image_part(image_b64: str) -> types.Part:
    """Convert a base64-encoded PNG string to a Gemini inline image Part."""
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    image_bytes = base64.b64decode(image_b64)
    return types.Part.from_bytes(data=image_bytes, mime_type="image/png")


class TriageAgent:
    """Gemini-powered agent that plans MCP tool calls and synthesizes reports."""

    def __init__(self, mcp_client, api_key=None, model_name="gemini-3-flash-preview"):
        self.mcp = mcp_client

        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY env var or pass api_key=."
            )
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def _plan_tool_calls(self, context, image_b64=None):
        """Ask the LLM which tools to call and with what queries."""
        tools_info = self.mcp.available_tools()
        tools_desc = "\n".join(
            f"- {t['name']}: {t['description']}" for t in tools_info
        )

        prompt_text = PLANNING_PROMPT.format(
            tools_description=tools_desc,
            fracture_prob=context["fracture_probability"],
            predicted_class=context["predicted_class"],
            threshold=context.get("threshold", 0.5),
        )

        contents = []
        if image_b64:
            contents.append(_build_image_part(image_b64))
        contents.append(prompt_text)

        response = self.client.models.generate_content(
            model=self.model_name, contents=contents,
        )
        text = response.text.strip()

        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text[:-3]

        try:
            plan = json.loads(text)
        except json.JSONDecodeError:
            plan = self._default_plan(context)

        return plan

    def _default_plan(self, context):
        """Fallback plan if LLM response can't be parsed."""
        region = context.get("body_region", "bone")
        # Simplify region to a short keyword for ICD-10 prefix matching
        region_short = region.split()[0] if region else "bone"
        is_fracture = context["fracture_probability"] >= context.get("threshold", 0.5)

        calls = [
            {"tool": "lookup_icd10", "arguments": {"query": f"fracture {region_short}", "max_results": 5}},
            {"tool": "search_pubmed", "arguments": {"query": f"{region} fracture diagnosis treatment", "max_results": 3}},
        ]
        if is_fracture:
            calls.append({"tool": "search_fda_drugs", "arguments": {"query": "ibuprofen", "limit": 2}})
            calls.append({"tool": "search_fda_drugs", "arguments": {"query": "acetaminophen", "limit": 2}})

        return {"reasoning": "Fallback plan — LLM response unparseable", "body_part": region, "tool_calls": calls}

    def _execute_plan(self, plan):
        """Execute each tool call in the plan via the MCP client."""
        results = {}
        for call in plan.get("tool_calls", []):
            tool_name = call["tool"]
            arguments = call.get("arguments", {})
            try:
                result = self.mcp.call_tool(tool_name, **arguments)
                results[tool_name] = result
            except Exception as exc:
                results[tool_name] = {"error": str(exc)}
        return results

    def _synthesize_report(self, context, tool_results, image_b64=None, gradcam_b64=None):
        """Ask the LLM to write a clinical report from the tool results."""
        triage = _triage_priority(
            context["fracture_probability"],
            context.get("threshold", 0.5),
        )

        results_text = ""
        for tool_name, data in tool_results.items():
            results_text += f"\n### {tool_name}\n"
            results_text += json.dumps(data, indent=2)[:2000]
            results_text += "\n"

        prompt_text = SYNTHESIS_PROMPT.format(
            fracture_prob=context["fracture_probability"],
            predicted_class=context["predicted_class"],
            body_region=context.get("body_region", "unspecified"),
            triage_level=triage["level"],
            tool_results_text=results_text,
        )

        contents = []
        if image_b64:
            contents.append(_build_image_part(image_b64))
        if gradcam_b64:
            contents.append(_build_image_part(gradcam_b64))
        contents.append(prompt_text)

        response = self.client.models.generate_content(
            model=self.model_name, contents=contents,
        )
        return response.text.strip()

    def analyze(self, context, image_b64=None, gradcam_b64=None):
        """Full agent loop: plan → execute → synthesize.

        Parameters
        ----------
        context : dict with fracture_probability, predicted_class,
                  and optionally body_region, threshold.
        image_b64 : str | None
            Base64-encoded PNG of the original X-ray image.
        gradcam_b64 : str | None
            Base64-encoded PNG of the Grad-CAM overlay image.

        Returns
        -------
        dict with agent_reasoning, body_part, tool_calls, tool_results,
        clinical_report, and triage.
        """
        plan = self._plan_tool_calls(context, image_b64=image_b64)

        body_part = plan.get("body_part", context.get("body_region", "unspecified"))

        context = {**context, "body_region": body_part}

        tool_results = self._execute_plan(plan)
        clinical_report = self._synthesize_report(
            context, tool_results,
            image_b64=image_b64,
            gradcam_b64=gradcam_b64,
        )

        triage = _triage_priority(
            context["fracture_probability"],
            context.get("threshold", 0.5),
        )

        return {
            "agent_reasoning": plan.get("reasoning", ""),
            "body_part": body_part,
            "tool_calls": plan.get("tool_calls", []),
            "tool_results": tool_results,
            "clinical_report": clinical_report,
            "triage": triage,
        }

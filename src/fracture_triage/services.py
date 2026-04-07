import json
import base64
import io
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from amazing import FractureResNet18
from amazing.gradcam import GradCAM
from checkpoint_2.agent import TriageAgent
from checkpoint_2.mcp_tools import MCPToolkit
from .report_generator import generate_triage_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"
THRESHOLD_JSON = RESULTS_DIR / "optimal_threshold.json"
AUDIT_LOG_JSON = RESULTS_DIR / "mcp_audit_log.json"
MCP_TOOL_AUDIT_LOG_JSON = RESULTS_DIR / "mcp_tool_audit_log.json"

IMAGE_SIZE = (224, 224)
GRADCAM_OVERLAY_DIR = RESULTS_DIR / "gradcam_overlays"

_GRADCAM_BY_MODEL_ID: dict[int, GradCAM] = {}
_MCP_TOOLKIT: MCPToolkit | None = None


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_gradcam(model: FractureResNet18) -> GradCAM:
    model_id = id(model)
    if model_id not in _GRADCAM_BY_MODEL_ID:
        _GRADCAM_BY_MODEL_ID[model_id] = GradCAM(model)
    return _GRADCAM_BY_MODEL_ID[model_id]


def get_mcp_toolkit() -> MCPToolkit:
    global _MCP_TOOLKIT
    if _MCP_TOOLKIT is None:
        _MCP_TOOLKIT = MCPToolkit(audit_path=MCP_TOOL_AUDIT_LOG_JSON)
    return _MCP_TOOLKIT


class MCPToolkitAgentAdapter:
    def __init__(self, toolkit: MCPToolkit):
        self.toolkit = toolkit

    def available_tools(self) -> list[dict]:
        return [
            {
                "name": "lookup_icd10",
                "description": "Look up ICD-10 fracture diagnosis codes.",
            },
            {
                "name": "search_pubmed",
                "description": "Search PubMed for fracture-related literature.",
            },
            {
                "name": "search_fda_drugs",
                "description": "Search openFDA for pain-management drug labels.",
            },
        ]

    def call_tool(self, tool_name: str, **kwargs):
        if tool_name == "lookup_icd10":
            return self.toolkit.lookup_icd10(**kwargs)
        if tool_name == "search_pubmed":
            return self.toolkit.search_pubmed(**kwargs)
        if tool_name == "search_fda_drugs":
            return self.toolkit.search_fda_drugs(**kwargs)
        raise ValueError(f"Unsupported tool: {tool_name}")


def load_threshold_info() -> dict:
    if not THRESHOLD_JSON.exists():
        raise FileNotFoundError(
            f"Missing threshold file: {THRESHOLD_JSON}. "
            "Run src/checkpoint_2/task2.py first."
        )

    with open(THRESHOLD_JSON, "r", encoding="utf-8") as file_handle:
        threshold_info = json.load(file_handle)

    if "optimal_threshold" not in threshold_info:
        raise KeyError(
            f"Missing 'optimal_threshold' in {THRESHOLD_JSON}. "
            "Run src/checkpoint_2/task2.py to regenerate threshold artifacts."
        )

    return threshold_info


def build_single_image_transform(mean: float, std: float) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[mean], std=[std]),
        ]
    )


def load_model(device: torch.device) -> tuple[FractureResNet18, float, float]:
    if not RESNET_CKPT.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {RESNET_CKPT}. "
            "Run src/checkpoint_1/task4.py first."
        )

    checkpoint = torch.load(RESNET_CKPT, map_location=device, weights_only=False)

    if "mean" not in checkpoint or "std" not in checkpoint:
        raise KeyError(
            f"Checkpoint {RESNET_CKPT} is missing required 'mean' and 'std' keys. "
            "Please regenerate the checkpoint with src/checkpoint_1/task4.py."
        )

    model = FractureResNet18(
        num_classes=2,
        freeze_backbone=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, float(checkpoint["mean"]), float(checkpoint["std"])


def preprocess_uploaded_image(
    file_storage,
    mean: float,
    std: float,
    device: torch.device,
) -> torch.Tensor:
    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as image:
            grayscale_image = image.convert("L")
            transform = build_single_image_transform(mean=mean, std=std)
            return transform(grayscale_image).unsqueeze(0).to(device)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc


def read_uploaded_image_array(file_storage) -> np.ndarray:
    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as image:
            grayscale_image = image.convert("L").resize(IMAGE_SIZE)
            return np.array(grayscale_image)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    finally:
        file_storage.stream.seek(0)


@torch.no_grad()
def run_inference(model: FractureResNet18, image_tensor: torch.Tensor) -> dict:
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)

    fracture_probability = float(probabilities[0, 1].item())
    predicted_index = int(torch.argmax(probabilities, dim=1).item())
    predicted_class = "fractured" if predicted_index == 1 else "not fractured"

    return {
        "fracture_probability": fracture_probability,
        "predicted_class": predicted_class,
    }


def determine_triage_level(fracture_probability: float, threshold_used: float) -> str:
    if fracture_probability >= threshold_used:
        return "fracture"
    if fracture_probability >= 0.5:
        return "borderline"
    return "normal"


def get_recommendation(triage_level: str) -> str:
    if triage_level == "fracture":
        return "Fracture likely under the sensitivity-optimized threshold. Escalate for clinical workup."
    if triage_level == "borderline":
        return "Borderline case. Consider repeat imaging or expert review."
    return "No fracture strongly indicated. Clinical review may still be needed if symptoms persist."


def ensure_audit_log_exists() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not AUDIT_LOG_JSON.exists():
        AUDIT_LOG_JSON.write_text("[]", encoding="utf-8")


def read_audit_log() -> list[dict]:
    ensure_audit_log_exists()

    try:
        with open(AUDIT_LOG_JSON, "r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
    except json.JSONDecodeError:
        return []

    return data if isinstance(data, list) else []


def append_audit_log(entry: dict) -> None:
    logs = read_audit_log()
    logs.append(entry)

    with open(AUDIT_LOG_JSON, "w", encoding="utf-8") as file_handle:
        json.dump(logs, file_handle, indent=2)


def _image_to_data_url(image_array: np.ndarray) -> str:
    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def generate_gradcam_overlay(
    model: FractureResNet18,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
) -> dict:
    gradcam = get_gradcam(model)
    heatmap, class_index, class_probability = gradcam.generate_heatmap(
        image_tensor,
        target_class=1,
    )
    overlay = gradcam.overlay_heatmap(original_image, heatmap, alpha=0.4)

    return {
        "gradcam_image_url": _image_to_data_url(overlay),
        "gradcam_meta": {
            "target_class_index": class_index,
            "target_class_probability": round(float(class_probability), 6),
        },
    }


def run_mcp_enrichment(
    triage_level: str,
    predicted_class: str,
    body_part: str,
) -> dict:
    toolkit = get_mcp_toolkit()
    region_query = body_part if body_part != "unknown" else "bone"

    results = {
        "icd10": toolkit.lookup_icd10(f"fracture {region_query}", max_results=5),
        "pubmed": toolkit.search_pubmed(
            f"{region_query} fracture diagnosis treatment",
            max_results=3,
        ),
    }

    if triage_level == "fracture" or predicted_class == "fractured":
        results["fda_drugs"] = toolkit.search_fda_drugs("ibuprofen", limit=2)

    return results


def build_triage_meta(fracture_probability: float, threshold_used: float) -> dict:
    if fracture_probability >= threshold_used + 0.2:
        return {
            "level": "URGENT",
            "color": "#ef4444",
            "description": "High confidence fracture; immediate review recommended.",
        }
    if fracture_probability >= threshold_used:
        return {
            "level": "MODERATE",
            "color": "#f59e0b",
            "description": "Possible fracture; prioritize clinician review.",
        }
    return {
        "level": "ROUTINE",
        "color": "#22c55e",
        "description": "Low fracture probability; routine follow-up is reasonable.",
    }


def build_fallback_clinical_report(
    predicted_class: str,
    fracture_probability: float,
    triage_meta: dict,
    mcp_results: dict,
) -> str:
    icd10_count = len(mcp_results.get("icd10", [])) if isinstance(mcp_results.get("icd10"), list) else 0
    pubmed_count = len(mcp_results.get("pubmed", [])) if isinstance(mcp_results.get("pubmed"), list) else 0
    fda_count = len(mcp_results.get("fda_drugs", [])) if isinstance(mcp_results.get("fda_drugs"), list) else 0

    return (
        f"Clinical Summary: Model prediction is '{predicted_class}' with fracture probability "
        f"{fracture_probability:.1%}. Triage priority is {triage_meta['level']}.\n\n"
        f"Evidence Summary: Retrieved {icd10_count} ICD-10 result(s), {pubmed_count} PubMed article(s), "
        f"and {fda_count} FDA drug reference(s).\n\n"
        "Recommended Next Steps: Review the prediction alongside the Grad-CAM overlay and reference results; "
        "escalate to a clinician if the image or symptoms remain concerning."
    )


def run_agent_enrichment(
    fracture_probability: float,
    predicted_class: str,
    body_part: str,
    threshold_used: float,
    mcp_results: dict,
    triage_meta: dict,
) -> dict:
    toolkit = get_mcp_toolkit()
    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        try:
            agent = TriageAgent(
                mcp_client=MCPToolkitAgentAdapter(toolkit),
                api_key=api_key,
            )
            return agent.analyze(
                {
                    "fracture_probability": fracture_probability,
                    "predicted_class": predicted_class,
                    "body_region": body_part,
                    "threshold": threshold_used,
                }
            )
        except Exception as exc:
            return {
                "agent_reasoning": "Agent execution failed; using deterministic backend fallback.",
                "tool_calls": [],
                "tool_results": mcp_results,
                "clinical_report": build_fallback_clinical_report(
                    predicted_class=predicted_class,
                    fracture_probability=fracture_probability,
                    triage_meta=triage_meta,
                    mcp_results=mcp_results,
                ),
                "triage": triage_meta,
                "error": str(exc),
            }

    return {
        "agent_reasoning": "Gemini API key not configured; using deterministic backend fallback.",
        "tool_calls": [],
        "tool_results": mcp_results,
        "clinical_report": build_fallback_clinical_report(
            predicted_class=predicted_class,
            fracture_probability=fracture_probability,
            triage_meta=triage_meta,
            mcp_results=mcp_results,
        ),
        "triage": triage_meta,
    }


def analyze_file(
    file_storage,
    model: FractureResNet18,
    device: torch.device,
    mean: float,
    std: float,
) -> dict:
    threshold_info = load_threshold_info()
    original_image = read_uploaded_image_array(file_storage)
    image_tensor = preprocess_uploaded_image(
        file_storage=file_storage,
        mean=mean,
        std=std,
        device=device,
    )
    inference = run_inference(model, image_tensor)

    fracture_probability = inference["fracture_probability"]
    predicted_class = inference["predicted_class"]
    threshold_used = float(threshold_info["optimal_threshold"])
    triage_level = determine_triage_level(fracture_probability, threshold_used)
    recommendation = get_recommendation(triage_level)
    request_id = str(uuid.uuid4())
    body_part = "unknown"
    triage_meta = build_triage_meta(fracture_probability, threshold_used)

    gradcam_payload = generate_gradcam_overlay(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
    )

    try:
        mcp_results = run_mcp_enrichment(
            triage_level=triage_level,
            predicted_class=predicted_class,
            body_part=body_part,
        )
        mcp_note = "MCP reference lookups completed."
    except Exception as exc:
        mcp_results = {
            "error": "MCP enrichment unavailable",
            "details": str(exc),
        }
        mcp_note = "MCP enrichment failed during this request."

    agent_payload = run_agent_enrichment(
        fracture_probability=fracture_probability,
        predicted_class=predicted_class,
        body_part=body_part,
        threshold_used=threshold_used,
        mcp_results=mcp_results,
        triage_meta=triage_meta,
    )

    report = generate_triage_report(
        image_filename=file_storage.filename or "uploaded_image",
        fracture_probability=fracture_probability,
        threshold_used=threshold_used,
        triage_level=triage_level,
        recommendation=recommendation,
        predicted_class=predicted_class,
        body_part=body_part,
        gradcam_image_url=gradcam_payload["gradcam_image_url"],
        mcp_results=mcp_results,
        triage_meta=agent_payload.get("triage", triage_meta),
        agent={
            "reasoning": agent_payload.get("agent_reasoning", ""),
            "tool_calls": agent_payload.get("tool_calls", []),
            "clinical_report": agent_payload.get("clinical_report", ""),
        },
        notes=[
            "This backend currently performs binary fracture triage only.",
            "Body-part detection still needs teammate integration.",
            "Grad-CAM and MCP enrichment are now surfaced by the backend response.",
            mcp_note,
        ],
    )
    report["gradcam_meta"] = gradcam_payload["gradcam_meta"]
    if "error" in agent_payload:
        report["agent"]["error"] = agent_payload["error"]

    audit_entry = {
        "request_id": request_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/api/analyze",
        "status": "success",
        "image_filename": file_storage.filename or "uploaded_image",
        "predicted_class": predicted_class,
        "fracture_probability": round(fracture_probability, 6),
        "threshold_used": round(threshold_used, 6),
        "triage_level": triage_level,
        "mcp_calls": list(mcp_results.keys()) if isinstance(mcp_results, dict) else [],
    }
    append_audit_log(audit_entry)

    return {
        "success": True,
        "request_id": request_id,
        "report": report,
    }

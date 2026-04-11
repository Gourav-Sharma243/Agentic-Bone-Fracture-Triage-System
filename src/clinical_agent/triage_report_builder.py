"""Report generator — orchestrates model inference, Grad-CAM, and the
LLM-powered MCP Agent into a single triage report."""

import base64
import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from clinical_agent.triage_agent import TriageAgent


def _preprocess_image(image_path, image_size=(224, 224), mean=0.5, std=0.25):
    """Load and preprocess an X-ray image for inference."""
    img = Image.open(image_path).convert("L")
    original_np = np.array(img.resize(image_size))

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(float(mean),), std=(float(std),)),
    ])
    tensor = transform(img).unsqueeze(0)
    return tensor, original_np


def _numpy_to_base64_png(arr):
    """Convert a numpy array (image) to a base64-encoded PNG string."""
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_triage_report(
    image_path,
    model,
    gradcam,
    mcp_client,
    threshold=0.5,
    mean=0.5,
    std=0.25,
    image_size=(224, 224),
    body_region=None,
    class_names=None,
    gemini_api_key=None,
):
    """Generate a full triage report for a single X-ray image.

    Orchestrates: preprocess → inference → Grad-CAM → agent.analyze() → report.
    """
    if class_names is None:
        class_names = ["not fractured", "fractured"]

    image_tensor, original_np = _preprocess_image(image_path, image_size, mean, std)
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)[0]

    fracture_prob = probs[1].item()
    predicted_class = 1 if fracture_prob >= threshold else 0

    heatmap, cam_class, cam_prob = gradcam.generate_heatmap(image_tensor, target_class=1)
    overlay = gradcam.overlay_heatmap(original_np, heatmap, alpha=0.4)

    agent = TriageAgent(
        mcp_client=mcp_client,
        api_key=gemini_api_key,
    )

    agent_context = {
        "fracture_probability": fracture_prob,
        "predicted_class": class_names[predicted_class],
        "body_region": body_region or "unspecified",
        "threshold": threshold,
    }

    agent_report = agent.analyze(agent_context)

    report = {
        "image_path": str(image_path),
        "prediction": {
            "class_name": class_names[predicted_class],
            "class_index": predicted_class,
            "fracture_probability": round(fracture_prob, 4),
            "all_probabilities": {
                name: round(probs[i].item(), 4) for i, name in enumerate(class_names)
            },
            "threshold_used": threshold,
        },
        "triage": agent_report["triage"],
        "gradcam": {
            "overlay_base64": _numpy_to_base64_png(overlay),
            "original_base64": _numpy_to_base64_png(original_np),
        },
        "agent": {
            "reasoning": agent_report["agent_reasoning"],
            "tool_calls": agent_report["tool_calls"],
            "clinical_report": agent_report["clinical_report"],
        },
        "mcp_results": agent_report["tool_results"],
        "body_region": body_region or "unspecified",
    }

    return report

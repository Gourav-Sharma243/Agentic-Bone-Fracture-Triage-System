from flask import Flask, jsonify, request, render_template

from .services import (
    analyze_file,
    check_mcp_server,
    get_device,
    load_model,
    read_audit_log,
)


def create_app() -> Flask:
    app = Flask(__name__)

    device = get_device()
    model, mean, std = load_model(device)

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "device": str(device),
            "model_checkpoint": "checkpoints/resnet18_best.pt",
        })

    @app.route("/api/mcp-health", methods=["GET"])
    def mcp_health():
        health_info = check_mcp_server()
        status_code = 200 if health_info["status"] == "ok" else 503
        return jsonify(health_info), status_code

    @app.route("/api/analyze", methods=["POST"])
    @app.route("/api/analyse", methods=["POST"])
    def analyze():
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image file provided under field name 'image'.",
            }), 400

        file = request.files["image"]

        if not file or not file.filename:
            return jsonify({
                "success": False,
                "error": "Empty upload.",
            }), 400

        try:
            result = analyze_file(
                file,
                model=model,
                device=device,
                mean=mean,
                std=std,
            )
            return jsonify(result)
        except ValueError as exc:
            return jsonify({
                "success": False,
                "error": str(exc),
            }), 400
        except Exception as exc:
            return jsonify({
                "success": False,
                "error": str(exc),
            }), 500

    @app.route("/api/audit-log", methods=["GET"])
    def audit_log():
        return jsonify({
            "success": True,
            "entries": read_audit_log(),
        })

    return app

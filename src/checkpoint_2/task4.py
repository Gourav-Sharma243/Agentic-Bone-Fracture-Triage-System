import os
from pathlib import Path
import sys

# Ensure the 'src' directory is in the Python path to allow package imports
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# The create_app function is expected to be in the __init__.py of the package
from fracture_triage import create_app


def main():
    """Initialize and run the Checkpoint 2 backend server."""
    host = os.getenv("FRACTURE_TRIAGE_HOST", "0.0.0.0")
    port = int(os.getenv("FRACTURE_TRIAGE_PORT", "5000"))
    debug = os.getenv("FRACTURE_TRIAGE_DEBUG", "true").lower() == "true"

    try:
        app = create_app()
    except Exception as exc:
        print("\n" + "=" * 70)
        print("  Bone Fracture Triage System - Backend Startup Failed")
        print("=" * 70)
        print(f"Error: {exc}")
        print("")
        print("Common causes:")
        print("  1. Missing Python dependencies from requirements.txt")
        print("  2. Missing checkpoints/resnet18_best.pt")
        print("  3. Missing results/optimal_threshold.json")
        print("=" * 70 + "\n")
        raise

    print("\n" + "=" * 70)
    print("  Bone Fracture Triage System - Backend Server (Checkpoint 2, Task 4)")
    print("=" * 70)
    print("Checkpoint 2 - Task 4")
    print("Backend server starting...")
    print(f"Health endpoint:  http://127.0.0.1:{port}/api/health")
    print(f"Analyze endpoint: POST http://127.0.0.1:{port}/api/analyze")
    print(f"Audit endpoint:   http://127.0.0.1:{port}/api/audit-log")
    print("=" * 70)
    print("  Starting Flask development server...")
    print(f"  Access the frontend UI at: http://127.0.0.1:{port}/")
    print("  API endpoints are available under /api/*")
    print(f"  Debug mode: {'on' if debug else 'off'}")
    print("=" * 70 + "\n")

    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()

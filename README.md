# SFU CMPT 419 Project (Group 07)

Agentic Bone Fracture Triage (ABFT) is a deep learning and agent-assisted X-ray triage system for binary bone-fracture classification.
It combines dataset preprocessing, CNN and ResNet-18 training pipelines, threshold tuning, Grad-CAM visualization, and a web application with MCP-backed clinical reference retrieval.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/r/personal/hamarneh_sfu_ca/Documents/TEACHING/CMPT419_SPRING2026/FOR_STUDENTS/PROJECT_TIMESHEETS/Group_07_Timesheet.xlsx?d=wd0339a3c400c49978be479c8e072e277&csf=1&web=1&e=6efv7P&nav=MTVfezkwRUQ5QjNBLTNGMEUtNDA4OS05QzNBLTQxOUIwMUFGQjBEOH0) | [Slack channel](https://cmpt419spring2026.slack.com/archives/C0AA31YKSH3) | [Overleaf report](https://www.overleaf.com/2111222584frqqbprjgrtb#1cc97a) |

## Video/demo/GIF

Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.

## Table of Contents

1. [Demo](#demo)

2. [Installation](#installation)

3. [Environment Variables](#environment-variables)

4. [Dataset](#dataset)

5. [Quick Start](#quick-start)

6. [Running the Main Scripts](#running-the-main-scripts)

7. [Reproducing the Main Results](#reproducing-the-main-results)

8. [Included Artifacts](#included-artifacts)

9. [Notes for Submission](#notes-for-submission)

<a name="demo"></a>

## 1. Example demo

A minimal end-to-end demo to showcase the project:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

make download-checkpoints
make serve-mcp
FRACTURE_TRIAGE_PORT=5001 make serve-webapp
```

Then open `http://127.0.0.1:5001`, upload an X-ray image, and review the model prediction, Grad-CAM visualization, triage summary, and MCP-backed clinical reference results.

## Agentic Bone Fracture Triage

Binary bone-fracture classification and triage workflow for X-ray images.

This repository contains:

- data download and preprocessing utilities
- training code for a scratch CNN baseline and a fine-tuned ResNet-18 model
- threshold tuning and Grad-CAM visualization scripts
- a Flask web application for image upload and triage
- an MCP-based clinical reference server and agent integration

## Project Structure

```text
.
├── checkpoints/                 # pretrained model checkpoints
├── data/                        # dataset root and dataset metadata
├── results/                     # generated plots, reports, and logs
├── src/
│   ├── fracture_data/           # dataset download, discovery, and dataloaders
│   ├── fracture_modeling/       # models, training, evaluation, Grad-CAM
│   ├── clinical_agent/          # MCP server, MCP client, and triage agent
│   └── webapp/                  # Flask web app and frontend assets
├── Makefile                     # common entrypoints
├── requirements.txt             # Python dependencies
└── README.md
```

## Hardware and Software

- **Hardware:** Training was performed on consumer-grade hardware with optional CUDA GPU acceleration.
- **Language:** Python 3.10+
- **Frameworks:** PyTorch ≥ 2.0, torchvision ≥ 0.15, scikit-learn ≥ 1.3
- **Web application:** Flask 3.0
- **MCP server:** `mcp` SDK with FastMCP and Server-Sent Events (SSE) transport
- **LLM:** Google Gemini 2.5 Flash via the `google-genai` Python SDK

## Requirements

- Python 3.10+ recommended
- `pip`
- a virtual environment
- Kaggle API credentials for dataset download
- optional: `GEMINI_API_KEY` for the LLM-powered clinical agent

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Variables

### Kaggle credentials

Dataset download requires Kaggle API access. Set these in your shell or in a local `.env` file at the repository root:

```bash
export KAGGLE_USERNAME=your_kaggle_username
export KAGGLE_KEY=your_kaggle_key
```

### Optional Gemini API key

The web app can run without Gemini. If `GEMINI_API_KEY` is missing, the backend falls back to deterministic text generation.

```bash
export GEMINI_API_KEY=your_api_key
```

## Dataset

The dataset used in this project is:

- Kaggle: [Fracture Multi Region X-ray Data](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data/data)

Dataset metadata is also summarized in [data/README.dataset.txt](/Users/prathamgarg/Desktop/CMPT%20419/2026_1_project_07/data/README.dataset.txt).

### Download and prepare the dataset

Use the provided script:

```bash
make download-dataset
```

This downloads the Kaggle archive into `data/`, extracts it, and generates a preview image in `results/dataset_preview.png`.

### Expected dataset structure

The loader expects a dataset root containing:

```text
data/
└── <dataset-root>/
    ├── train/
    ├── val/
    └── test/
```

The code automatically searches `data/` for a directory that contains all three splits.

## Checkpoints

The pretrained model checkpoints are not committed to the GitHub repository because they exceed GitHub's normal file size limit. Download them from Google Drive with:

```bash
make download-checkpoints
```

This command downloads:

- `checkpoints/resnet18_best.pt`
- `checkpoints/cnn_best.pt`

The source files are hosted here:

- ResNet-18 checkpoint: [Google Drive](https://drive.google.com/file/d/1eiHhzmqPzryzu1jmWb2Vv7xsN8UwLE4K/view)
- CNN checkpoint: [Google Drive](https://drive.google.com/file/d/1Hie_hg1T3TpBvEp8-afjosFLq5FrtluA/view)

## Quick Start

If you only want to use the existing pretrained model and run the web interface:

### Terminal 1: start the MCP server

```bash
make download-checkpoints
make serve-mcp
```

### Terminal 2: start the web app

If port `5000` is free:

```bash
make serve-webapp
```

If port `5000` is already in use:

```bash
FRACTURE_TRIAGE_PORT=5001 make serve-webapp
```

Then open the app in your browser:

- `http://127.0.0.1:5000` or `http://127.0.0.1:5001`

Useful endpoints:

- `/api/health`
- `/api/mcp-health`
- `/api/audit-log`

## Running the Main Scripts

### 1. Check that the dataloaders work

```bash
make inspect-dataloaders
```

### 2. Train the CNN baseline

```bash
make train-cnn
```

Outputs:

- `checkpoints/cnn_best.pt`
- `results/train_curves_ckpt1.png`
- `results/confusion_matrix_ckpt1.png`

### 3. Train the ResNet-18 classifier

```bash
make train-resnet
```

Outputs:

- `checkpoints/resnet18_best.pt`
- `results/train_curves_ckpt1.png`
- `results/confusion_matrix_ckpt1.png`

### 4. Evaluate both trained classifiers

```bash
make evaluate-models
```

Outputs:

- `results/final_metrics_report.txt`
- `results/roc_curves_comparison.png`
- `results/cnn_confusion_matrix_ckpt1.png`
- `results/resnet_confusion_matrix_ckpt1.png`

### 5. Tune the decision threshold

```bash
make tune-threshold
```

Outputs:

- `results/optimal_threshold.json`
- `results/threshold_analysis.png`
- `results/cm_val_optimal_threshold.png`
- `results/cm_test_default_threshold.png`
- `results/cm_test_optimal_threshold.png`

### 6. Generate Grad-CAM visualizations

```bash
make generate-gradcam
```

Output:

- `results/gradcam_examples.png`

## Reproducing the Main Results

To reproduce the main training and evaluation workflow from scratch:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

export KAGGLE_USERNAME=your_kaggle_username
export KAGGLE_KEY=your_kaggle_key

make download-dataset
make download-checkpoints
make inspect-dataloaders
make train-cnn
make train-resnet
make evaluate-models
make tune-threshold
make generate-gradcam
```

Main generated artifacts are written to:

- `checkpoints/`
- `results/`

## Included Artifacts

This repository already includes pretrained model checkpoints and generated result files so the web app can be run without retraining:

- downloadable `checkpoints/cnn_best.pt`
- downloadable `checkpoints/resnet18_best.pt`
- `results/final_metrics_report.txt`
- `results/optimal_threshold.json`
- `results/gradcam_examples.png`
- additional plots and confusion matrices in `results/`

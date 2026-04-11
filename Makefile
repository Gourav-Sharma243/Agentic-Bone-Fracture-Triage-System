.PHONY: run download-dataset download-checkpoints inspect-dataloaders train-cnn train-resnet evaluate-models tune-threshold generate-gradcam serve-webapp serve-mcp

PYTHONPATH := src
export PYTHONPATH

run: train-cnn

download-dataset:
	python src/fracture_data/download_dataset.py

download-checkpoints:
	python scripts/download_checkpoints.py

inspect-dataloaders:
	python src/fracture_data/inspect_dataloaders.py

train-cnn:
	python src/fracture_modeling/train_cnn_baseline.py

train-resnet:
	python src/fracture_modeling/train_resnet_classifier.py

evaluate-models:
	python src/fracture_modeling/evaluate_classifiers.py

tune-threshold:
	python src/fracture_modeling/tune_decision_threshold.py

generate-gradcam:
	python src/fracture_modeling/generate_gradcam_examples.py

serve-webapp:
	python src/webapp/serve_backend.py

serve-mcp:
	python src/clinical_agent/medical_mcp_server.py

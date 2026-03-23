.PHONY: run task1 task2

PYTHONPATH := src
export PYTHONPATH

run: task2

task1:
	python src/checkpoint_1/task1.py

task2:
	python src/checkpoint_1/task2.py

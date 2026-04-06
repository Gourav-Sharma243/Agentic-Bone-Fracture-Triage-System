.PHONY: run task1 task2 task3 task4 task5 c2_task2 c2_gradcam

PYTHONPATH := src
export PYTHONPATH

run: task3

task1:
	python src/checkpoint_1/task1.py

task2:
	python src/checkpoint_1/task2.py

task3:
	python src/checkpoint_1/task3.py

task4: 
	python src/checkpoint_1/task4.py

task5: 
	python src/checkpoint_1/task5.py

c2_task2:
	python src/checkpoint_2/task2.py

c2_gradcam:
	python src/checkpoint_2/gradcam_demo.py

c2_task4:
	python src/checkpoint_2/task4.py
	
c2_task5:
	python src/checkpoint_2/task5.pyc2_gradcam:
	python src/checkpoint_2/gradcam_demo.py

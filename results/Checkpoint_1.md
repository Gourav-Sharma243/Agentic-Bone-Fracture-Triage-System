# Checkpoint 1 Report

## Task 1: Dataset setup and checking

The first task was to prepare and verify the dataset.  
We checked the folder structure, the class labels, and the train, validation, and test splits.  

The dataset used in this checkpoint had:

- **Train:** 4,606 fractured, 4,640 not fractured  
- **Validation:** 337 fractured, 492 not fractured  
- **Test:** 238 fractured, 268 not fractured  

### Dataset preview

The preview below shows sample images from both classes.  
It also shows that the dataset contains different regions and image views.

![Dataset preview](dataset_preview.png)

---

## Models compared
### CNN baseline

The first model was a custom CNN built from scratch which gave us a baseline.
It helped us see how well the task could be learned without transfer learning.

### ResNet-18 fine-tune

The second model was **ResNet-18** with transfer learning.  
This model started with pretrained weights and was then fine-tuned on the X-ray dataset.
This was expected to do better because pretrained image features usually transfer well.

---

## Final results

The final evaluation showed a clear difference between the two models.

| Model | Accuracy | AUC |
|---|---:|---:|
| CNN baseline | 0.9012 | 0.9592 |
| ResNet-18 | 0.9862 | 0.9994 |

The CNN gave a solid starting result reaching just over **90% accuracy**.

The ResNet-18 model performed much better reaching **98.62% accuracy** and **0.9994 AUC**.

This made ResNet-18 the stronger model for the next stage of the project.

---

## CNN results

The CNN confusion matrix is shown below.

```text
[[247  21]
 [ 29 209]]
```

The CNN correctly classified many images, but it still made a noticeable number of mistakes.  
It missed **29 fractured cases** and predicted fracture in **21 non-fractured cases**.

![CNN confusion matrix](cnn_confusion_matrix_ckpt1.png)

This means the CNN learned useful fracture patterns, but it was still less reliable than the fine-tuned model.

---

## ResNet-18 results

The ResNet-18 confusion matrix is shown below.

```text
[[268   0]
 [  7 231]]
```

This result was much better having **0 false positives** and only **7 false negatives**.

![ResNet-18 confusion matrix](resnet_confusion_matrix_ckpt1.png)

This is a big improvement over the CNN .It shows that transfer learning helped the model separate the two classes much more clearly.

---

## ROC comparison

The ROC graph also supports the same result.Both models performed well, but the ResNet-18 curve stayed closer to the top-left corner.

That means it had better separation between fractured and not fractured images across thresholds.

![ROC comparison](roc_curves_comparison.png)

---

## Training curves

The training curves looked stableLoss went down over time, and validation accuracy improved.

![Training curves](train_curves_ckpt1.png)

---

**ResNet-18 is the better model for this project.**

The CNN was still useful showed that the task is learnable and gave us a baseline for comparison.

But the ResNet-18 result was clearly stronger giving us better accuracy, better AUC, and fewer classification errors.

---

## Future work

Checkpoint 1 only covered fracture classification.  
The next checkpoint will build the larger system around this model.

We plan to add:

- body-region identification  
- Grad-CAM heatmaps  
- routing for **normal**, **borderline**, and **fracture** cases  
- a front end so the workflow can be tested in real time  

Later, the system will also connect to medical tools and references.  
That will help generate better reports and support triage decisions.

---

## Conclusion
The dataset pipeline worked, the models trained properly, and the comparison was clear.
The CNN baseline was a useful first model but ResNet-18 performed much better and is the right choice for the next phase.

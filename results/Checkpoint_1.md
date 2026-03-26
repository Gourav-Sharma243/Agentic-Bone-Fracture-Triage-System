# Checkpoint 1 Report  
## Agentic Bone Fracture Triage Project  
### CMPT 419 Group Project

> **Executive summary:** Checkpoint 1 completes Part 1 of the project: a full fracture-versus-non-fracture classification pipeline on multi-region X-rays. Two models were compared on the held-out test set. The custom CNN baseline reached **90.12% accuracy** and **0.9592 AUC**, while the fine-tuned **ResNet-18** reached **98.62% accuracy** and **0.9994 AUC**. These results establish a strong vision foundation for Part 2, where the system will evolve into an agentic triage pipeline that reasons about body region, urgency, and clinical follow-up.

---

## 1. Project Context and Checkpoint Scope

The long-term goal of this project is to build an agentic AI system for bone-fracture triage from multi-region X-rays. In the final system, a fine-tuned vision model will first determine whether a fracture is present. That prediction will then feed into a larger reasoning pipeline that identifies the body part, queries medical knowledge sources through Model Context Protocol (MCP), assigns a triage priority, and generates a report with ICD-10 codes and pain-management guidance.

Checkpoint 1 focuses on the first and most important technical foundation: reliable fracture detection. At this stage, the project is framed as a binary medical image classification problem. Each X-ray image is classified as either **fractured** or **not fractured**. This checkpoint therefore answers a key question for the full project: can the vision component extract enough signal from the dataset to support a later agentic workflow?

The current repository already contains the complete experimental loop for this first phase. It includes dataset download and validation, preprocessing and augmentation, a PyTorch data pipeline, training code for two models, checkpoint saving, and final evaluation artifacts such as confusion matrices, ROC curves, and training plots. Because of that, Checkpoint 1 is not just a proof of concept; it is a finished comparative study that directly informs what should be carried forward into the next project milestone.

---

## 2. Dataset, Preprocessing, and Experimental Setup

The dataset used for this work is the **Bone Fracture Multi-Region X-ray** dataset from Kaggle. It is already organized into training, validation, and test folders. In the local project copy, the training split contains **4,606 fractured** images and **4,640 not-fractured** images, the validation split contains **337 fractured** and **492 not-fractured** images, and the test split contains **238 fractured** and **268 not-fractured** images. This gives a total of **10,581 X-rays** across the three splits.

All images are processed as grayscale and resized to **224 x 224**. The data pipeline also computes dataset-specific normalization statistics from the training set, which helps keep inputs consistent across training, validation, and testing. To improve generalization, the training images receive light augmentation: small rotations, random horizontal flips, and mild brightness or contrast jitter. Validation and test images use only resizing and normalization so that evaluation stays stable and comparable.

This setup is appropriate for Checkpoint 1 because it reflects a realistic supervised learning workflow while keeping the experimental scope controlled. The train/validation/test split allows fair model comparison, and the preprocessing choices are simple enough to be reproducible but still strong enough to support good generalization.

### Dataset preview

The sample preview below shows that the dataset includes different anatomical regions and viewing angles across both classes. This matters because the model is not learning from one single bone type or one fixed image format. Instead, it must generalize across a multi-region medical imaging dataset.

![Dataset preview](./dataset_preview.png)

---

## 3. Models Compared in Checkpoint 1

The first model is a custom convolutional neural network trained from scratch. It uses four convolutional blocks with batch normalization, ReLU activations, and max pooling, followed by adaptive average pooling and a fully connected classifier with dropout. This model acts as the baseline. Its purpose is important: it tells us how far the project can go using a straightforward architecture without relying on large-scale pretraining.

The second model is a transfer-learning approach based on **ResNet-18**. Because the pretrained network expects RGB input while the X-rays are grayscale, the first convolution layer is adapted by averaging pretrained weights across channels. The final classification layer is replaced for binary prediction. Training is performed in two stages:

- **Phase 1:** freeze the backbone and train only the classification head  
- **Phase 2:** unfreeze the entire network and fine-tune end-to-end  

This is a standard strategy in medical imaging because it lets the model preserve useful low-level visual features while still adapting to the target dataset.

These two models form a strong comparison pair. The CNN baseline shows what can be learned directly from the available data, while the ResNet-18 experiment tests whether pretrained features transfer effectively to bone X-rays. The comparison therefore addresses both performance and modeling strategy, which is valuable for the full project design.

---

## 4. Quantitative Results

The final test-set metrics show a clear gap between the two approaches.

| Model | Accuracy | AUC-ROC | Precision (fractured) | Recall (fractured) | F1 (fractured) |
|---|---:|---:|---:|---:|---:|
| CNN baseline | 0.9012 | 0.9592 | 0.9087 | 0.8782 | 0.8932 |
| ResNet-18 fine-tune | 0.9862 | 0.9994 | 1.0000 | 0.9706 | 0.9851 |

The CNN baseline achieved **90.12% accuracy** and an **AUC of 0.9592**. This is a strong starting point, especially for a from-scratch model, and it confirms that the dataset contains meaningful visual patterns related to fractures. However, the model still makes a noticeable number of mistakes. Its confusion matrix shows **21 false positives** and **29 false negatives**, which means it sometimes overcalls healthy scans and sometimes misses true fractures.

### CNN confusion matrix

```text
[[247  21]
 [ 29 209]]
```

![CNN confusion matrix](./cnn_confusion_matrix_ckpt1.png)

The ResNet-18 model performed substantially better, reaching **98.62% accuracy** and an **AUC of 0.9994**. Its confusion matrix shows **268 correctly identified not-fractured cases**, **231 correctly identified fractured cases**, **zero false positives**, and only **seven false negatives**. This is a major improvement over the baseline. In practical terms, the transfer-learning model almost perfectly separates the two classes on the held-out test set.

### ResNet-18 confusion matrix

```text
[[268   0]
 [  7 231]]
```

![ResNet-18 confusion matrix](./resnet_confusion_matrix_ckpt1.png)

The ROC comparison reinforces the same conclusion. Although the CNN already performs well, the ResNet-18 curve stays much closer to the top-left corner, indicating stronger discrimination across classification thresholds. The near-perfect AUC means the ResNet model not only predicts the correct class more often, but also ranks positive and negative cases more reliably.

### ROC curve comparison

![ROC curve comparison](./roc_curves_comparison.png)

---

## 5. Interpretation and Comparison

The most important takeaway from Checkpoint 1 is that **transfer learning is clearly the better strategy** for this task. The custom CNN proved that fracture detection is learnable from the available data, but the jump in performance with ResNet-18 shows that pretrained visual representations transfer extremely well to grayscale X-ray images. This is a valuable design decision for the rest of the project because it tells the team which vision backbone should anchor later components.

Another important observation is the pattern of error. For the CNN, both false positives and false negatives are still present in meaningful numbers. In a medical setting, false negatives are especially concerning because a missed fracture could delay treatment. The ResNet-18 result reduces this problem sharply, dropping missed fractures from **29 to 7**. That reduction matters more than the accuracy number alone because it speaks directly to the safety and usefulness of the model as a triage front end.

The training curves also suggest that the fine-tuning procedure was stable. Training loss falls steadily, validation loss also declines, and validation accuracy improves over time without showing a dramatic collapse or divergence. This is encouraging because it suggests the result is not just a lucky snapshot, but the product of a controlled learning process.

### Training curves

![Training curves](./train_curves_ckpt1.png)

Even so, the model's extremely high performance should still be interpreted carefully. Strong results on one held-out split do not automatically imply clinical robustness across hospitals, scanners, or patient populations.

---

## 6. Strengths and Current Limitations

Checkpoint 1 has several clear strengths. The pipeline is end-to-end and reproducible. The repository includes reusable modules for data loading, augmentation, model definition, training, and evaluation. The work also compares two architectures instead of reporting a single isolated number, which makes the conclusions much stronger. In addition, the project already saves artifacts that are useful for reporting and presentation, including checkpoints, ROC plots, confusion matrices, and training curves.

At the same time, there are limits that should be acknowledged in the report. The current evidence comes from one dataset and one split. There is no cross-validation or external validation set yet, so generalization beyond this benchmark remains untested. The analysis is also still global rather than anatomy-specific. Since the dataset is multi-region, it would be useful in later work to measure whether some body parts are easier or harder than others. Finally, Checkpoint 1 evaluates classification accuracy, but it does not yet include interpretability tools such as Grad-CAM, confidence calibration, or a user-facing demo.

---

## 7. Future Checkpoint: Transition to the Full Agentic System

The rest of the project should be framed as **Checkpoint 2**. In that future stage, the current fracture detector becomes only one component inside a larger agentic workflow. The plan is to use the fine-tuned vision model as the entry point, then extend the system with body-region identification, Grad-CAM visual localization, a router that separates **normal**, **borderline**, and **fracture** cases, and clinical report generation supported by MCP tools.

More specifically, the future checkpoint will introduce a **LangGraph-based agent** with a three-way routing strategy:

1. **Normal:** quick report generation  
2. **Borderline:** suggestions for repeat imaging or closer review  
3. **Fracture:** full clinical workup using MCP tools such as PubMed, ICD-10 resources, and FDA drug guidance  

This is where the project moves beyond image classification and starts behaving like a reasoning system.
The planned future system can be summarized as follows:

- **Vision:** fine-tune ResNet-18 for fracture detection and use Grad-CAM for visual localization  
- **Agency:** use a LangGraph agent with a 3-way router for normal, borderline, and fracture cases  
- **Knowledge integration:** connect to medical resources through a custom MCP server  
- **Outputs:** generate triage priority, cited clinical reasoning, ICD-10 codes, and pain-management guidance  
- **Demo:** present the workflow in a Streamlit interface for real-time interaction  

---

## 8. Conclusion

Overall, Checkpoint 1 is a successful first phase of the **Agentic Bone Fracture Triage** project. It establishes that the dataset supports strong binary fracture detection and that transfer learning is the best modeling strategy among the options tested so far. The CNN baseline reached good performance and served its purpose as a reference point, while the fine-tuned ResNet-18 delivered the strongest result by a wide margin.

# Overall Accuracy Can Conceal Pedestrian and Cyclist Failures Under Adversarial Attack

**Charlie Zhou | CalCyAIVR Research Internship, Cal Poly Pomona | 2026**  
Research mentor: Dr. Mohammad Husain

## Research overview

Overall accuracy is commonly used to evaluate image classifiers, but it can conceal poor performance on less frequent classes. In road-image classification, this matters because pedestrians and cyclists may represent a small fraction of the dataset while remaining important to driving applications.

This study compares a custom convolutional neural network (KittiCNN) and ResNet-18 under controlled digital adversarial attacks. The goal is to evaluate whether overall accuracy reflects pedestrian and cyclist recognition under attack and whether the choice of metric changes the ranking of the models.

## Dataset

The final comparison uses a simplified five-class classification task derived from 1,200 KITTI source frames. The frames were split before extracting crops, yielding 867 training, 95 validation and 238 test frames, or 6,914 classification samples in total. Inputs were resized to 64 × 64 RGB pixels. Road-scene examples are full frames; the other classes are annotated object crops.

| Class | Training | Validation | Test | Test share |
|---|---:|---:|---:|---:|
| Car | 3,326 | 390 | 856 | 64.5% |
| Pedestrian | 534 | 61 | 160 | 12.0% |
| Cyclist | 168 | 20 | 53 | 4.0% |
| Road scene | 867 | 95 | 238 | 17.9% |
| Miscellaneous object | 117 | 8 | 21 | 1.6% |
| Total | 5,012 | 574 | 1,328 | 100% |

Cars and road scenes account for approximately 82.4% of the test samples. CIFAR-10 was used for preliminary implementation work, not for the final model comparison.

## Methodology

- Models: KittiCNN (three convolutional layers) and ResNet-18 (random initialization, no ImageNet pretraining).
- Training: common data split, seed 42, inverse-frequency weighted cross-entropy, Adam optimizer (learning rate 0.001), batch size 32, up to 15 epochs, and early stopping with patience 3 based on validation macro F1.
- Evaluation: clean inputs and untargeted white-box Fast Gradient Sign Method (FGSM) and ten-step Projected Gradient Descent (PGD).
- Perturbation budgets: 0.01, 0.03, 0.05, and 0.10 on the [0, 1] pixel scale.
- Metrics: overall accuracy, macro F1, per-class recall, and the unweighted mean of pedestrian and cyclist recall.

## Results

All values below are percentages on the same held-out test split. Attacked rows use epsilon = 0.01. Values are transcribed from Table II of the November 29 research manuscript.

| Model | Condition | Accuracy | Macro F1 | Pedestrian recall | Cyclist recall | Two-class mean |
|---|---|---:|---:|---:|---:|---:|
| KittiCNN | Clean | 92.24 | 75.01 | 78.13 | 77.36 | 77.74 |
| KittiCNN | FGSM | 74.25 | 49.13 | 30.63 | 39.62 | 35.12 |
| KittiCNN | PGD | 70.93 | 45.86 | 23.75 | 35.85 | 29.80 |
| ResNet-18 | Clean | 86.30 | 67.22 | 66.25 | 81.13 | 73.69 |
| ResNet-18 | FGSM | 63.48 | 44.67 | 26.88 | 52.83 | 39.85 |
| ResNet-18 | PGD | 60.17 | 42.23 | 25.63 | 43.40 | 34.51 |

![Overall accuracy and class recall under PGD at epsilon 0.01](results/accuracy_vs_recall.png)

Under PGD at epsilon = 0.01, KittiCNN maintained 70.93% overall accuracy, yet recognized only 38 of 160 pedestrian crops and 19 of 53 cyclist crops. Cars and full-frame road scenes accounted for 882 of its 942 correct predictions (93.63%). ResNet-18 achieved lower overall accuracy but higher mean pedestrian and cyclist recall on this split. The ranking therefore depends on which metric is emphasized.

Excluding full-frame road scenes from scoring the same five-class predictions, KittiCNN attained 66.15% accuracy on object crops and ResNet-18 attained 55.50%. Both crop-only aggregate scores still exceeded the corresponding pedestrian and cyclist recalls. This was not a separate crops-only training experiment.

At PGD epsilon = 0.03, cyclist recall reached zero for both models; pedestrian recall reached zero at epsilon = 0.05 and remained zero at 0.10.

[Download the reported comparison as CSV](results/results.csv) · [Class counts](results/class_counts.csv)

## Conclusion and limitations

Overall accuracy should be reported alongside class-specific recall and sample counts when evaluating imbalanced road-image classifiers. The results are limited to a single sampled dataset split, two models trained once, and digital perturbations. The task mixes full-frame images and object crops; the frame-level split does not guarantee separation of neighboring frames from the same drive. This is a classification study, not object detection, a physical attack experiment, or an evaluation of actual vehicle collision risk. The findings do not establish that either architecture is universally superior or that class imbalance alone caused the differences in vulnerability.

Future work includes training crops-only models, separating frames by drive, repeating experiments across random seeds, testing more pedestrian and cyclist examples, and comparing additional architectures and defenses.

## Code and Research Materials

### Google Colab Notebook
[View Research Code](adversarial_robustness.ipynb)

The notebook contains the Python and PyTorch code used to train and evaluate KittiCNN and ResNet-18, including dataset preparation, FGSM and PGD attacks, and experimental results.

### Research Poster
[View Research Poster (PDF)](documents/research_poster.pdf)

The poster summarizes the research question, methodology, results, and conclusions.

### Experimental Results
- [Performance Comparison Graph](results/accuracy_vs_recall.png)
- [Experimental Results CSV](results/results.csv)
- [Dataset Class Distribution](results/class_counts.csv)
  
## Research presentations

- CalCyAIVR Research Internship, Cal Poly Pomona (2026): research poster and project presentation.
- Southern California Conferences for Undergraduate Research (SCCUR), 2026: research presentation.

## References and data

- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/)
- [KITTI mirror used in the project](https://huggingface.co/datasets/nateraw/kitti)
- [Goodfellow et al., Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
- [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083)
- [Kurakin et al., Adversarial Examples in the Physical World](https://arxiv.org/abs/1607.02533)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)

Acknowledgment: Dr. Mohammad Husain and the CalCyAIVR Research Internship Program at Cal Poly Pomona.

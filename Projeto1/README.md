# Projeto 1: Skin lesion classification on DermaMNIST

Supervised classification of dermatoscopic images from [DermaMNIST](https://medmnist.com/) (MedMNIST v2, 28×28 RGB, 7 classes) using PyTorch. This was the first practical assignment (TP1) for the Advanced Machine Learning course (Aprendizagem Computacional Avançada, ACA), MSc in Data Science, University of Coimbra.

## The problem

DermaMNIST is heavily imbalanced: the "melanocytic nevi" class is about two thirds of the samples. A model that always predicts that class gets high accuracy and is useless. For that reason this project ranks models by **macro F1-score**, not accuracy.

## What the notebook does

1. **Data exploration.** Loads the train, validation and test splits and plots the class distribution and sample images.
2. **Handling class imbalance.** Compares several strategies:
   - Oversampling of minority classes with SMOTE
   - Controlled undersampling of the majority class
   - Class weights in the loss function
   - Data augmentation
   - Batch normalization combined with the above
3. **Models.**
   - MLP (fully connected, with batch normalization and dropout)
   - CNN (convolutional blocks with batch normalization)
4. **Training grid.** Each model is trained with every combination of:
   - Loss: `CrossEntropyLoss` or `MultiMarginLoss`
   - Optimizer: `Adam` or `RMSprop`
   - A learning-rate search for each configuration
5. **Evaluation.** Classification report, confusion matrix and macro / weighted F1 on the test set.

## Results

Best macro F1 for each architecture (full table in [ImagensProjeto1/testes_aca.txt](ImagensProjeto1/testes_aca.txt)):

| Model | Loss | Optimizer | Imbalance strategy | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| CNN | CrossEntropy | RMSprop | Oversampling | **0.55** | 0.72 |
| CNN | CrossEntropy | Adam | Oversampling + Undersampling | 0.54 | 0.73 |
| MLP | CrossEntropy | Adam | BatchNorm + Oversampling + Weights | 0.50 | 0.69 |

Findings:

- The CNN beats the MLP in almost every configuration.
- Without batch normalization, the MLP stays below 0.20 macro F1.
- Adding batch normalization brings the MLP close to the CNN, at about 0.50 macro F1.
- Some combinations collapse to predicting a single class (macro F1 of about 0.01), mostly MLP with heavy augmentation.

Confusion matrices and training curves are in [ImagensProjeto1/](ImagensProjeto1/).

## Files

| Path | Contents |
|---|---|
| `TP1/TP1-students.ipynb` | Main notebook: data loading, preprocessing, models, training and evaluation |
| `TP1/ACA_Ferreira_Rodrigues.pdf` | Project report |
| `ImagensProjeto1/` | Figures (confusion matrices, training curves) and the results table |

## How to run

```bash
pip install torch torchvision medmnist imbalanced-learn scikit-learn matplotlib tqdm
jupyter notebook Projeto1/TP1/TP1-students.ipynb
```

On first run, the dataset downloads automatically to `~/.medmnist/`. A GPU is used if one is available; otherwise it runs on CPU.

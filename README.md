# Application of explainable artificial intelligence in the classification of histopathological images

## Overview

This project explores the application of Explainable Artificial Intelligence (XAI) in medical image classification using convolutional neural networks and class activation mapping techniques.

The system classifies microscopic images of white blood cells into multiple categories while providing visual explanations for model predictions using different XAI methods.

## Dataset

The dataset contains 10 188 microscopic images of white blood cells divided into five classes:

- Basophils
- Eosinophils
- Lymphocytes
- Monocytes
- Neutrophils

The dataset was split into training (70%), validation (15%), and test (15%) sets.

It is available at [link](https://data.mendeley.com/datasets/snkd93bnjr/1)

## Methodology

### 1. White blood cell image classification

The project uses a fine-tuned ResNet-18 convolutional neural network pretrained on ImageNet.

Key CNN configuration:
- Modified output layer for 5-class classification
- Adam optimizer
- Cross-entropy loss
- Batch size: 32
- 10 training epochs

After training, the model is evaluated using classification metrics.

### 2. Explainable AI Methods

After the CNN performs classification, Explainable AI methods are used to understand the reasoning behind each prediction.

The project compares several XAI visualization techniques:

- Grad-CAM
- Grad-CAM++
- Score-CAM
- LayerCAM
- HiResCAM

These methods generate heatmaps highlighting image regions most relevant for model predictions.

## Technologies Used

- Python
- PyTorch
- NumPy
- Torchvision
- Scikit-learn
- Matplotlib
- OpenCV

## How to use

1. Clone the Repository

2. Dataset Preparation

    The dataset has already been split and stored in the `dataset/` folder.

    Running `split_data.py` is not required.

3. Train the model by running `train.py`

    This script performs:
    - image classification
    - model training
    - model evaluation

4. Run XAI methods using `xai.py`

    This script generates XAI visualizations for the trained model.

    After execution, a new folder named `output_xai/` will be created automatically.
    The folder contains generated visualization results for each Explainable AI method.


## Results

### Classification Accuracy

The model achieved:

- 97.46% overall accuracy

Additional evaluation metrics:
- Precision
- Recall
- F1-score
- Specificity
- Confusion matrix analysis

The model achieved high classification performance across all leukocyte classes.

### Example XAI Visualizations

The following figures show the results of each XAI method for each white blood cell (A – Basophil, B – Eosinophil, C – Lymphocyte, D – Monocyte, E – Neutrophil)

#### Grad-CAM

<p align="center">
  <img src="results/gradCam.png"/>
</p>

<p align="center">
  Grad-CAM method on leukocyte classes: A – basophils, B – eosinophils, C – lymphocytes, D – monocytes, E – neutrophils
</p>

#### Grad-CAM++

<p align="center">
  <img src="results/gradCam++.png"/>
</p>


<p align="center">
  Grad-CAM++ method on leukocyte classes: A – basophils, B – eosinophils, C – lymphocytes, D – monocytes, E – neutrophils
</p>

#### HiResCAM

<p align="center">
  <img src="results/hiResCam.png"/>
</p>

<p align="center">
  HiResCAM method on leukocyte classes: A – basophils, B – eosinophils, C – lymphocytes, D – monocytes, E – neutrophils
</p>

#### LayerCAM

<p align="center">
  <img src="results/layerCam.png"/>
</p>

<p align="center">
  LayerCAM method on leukocyte classes: A – basophils, B – eosinophils, C – lymphocytes, D – monocytes, E – neutrophils
</p>

#### Score-CAM

<p align="center">
  <img src="results/scoreCam.png"/>
</p>

<p align="center">
  Score-CAM method on leukocyte classes: A – basophils, B – eosinophils, C – lymphocytes, D – monocytes, E – neutrophils
</p>

The generated heatmaps show that the model primarily focuses on:

- Cell nuclei
- Cytoplasmic granules
- Morphological structures relevant for classification

This improves transparency and interpretability in medical AI systems.

## Research Focus

This project investigates how Explainable AI techniques can improve transparency and trust in deep learning systems used for medical image analysis.

The goal is not only high classification accuracy, but also interpretability and understanding of model decision-making processes.

This project is intended for educational and research purposes.

## Author

Marta Dasović

Faculty of Electrical Engineering, Computer Science and Information Technology Osijek
# Pneumonia Detection from Chest X-Ray Images using PyTorch

## Objective
The aim of this project is to develop a deep learning model using PyTorch that can classify chest X-ray images as either normal or showing signs of pneumonia.

## Problem Definition
Pneumonia is a serious lung infection that can become dangerous if not detected early.Chest X-rays are commonly used for diagnosis.In this project,a convolutional neural network is trained to identify patterns in chest X-ray images and classify them as either normal or pneumonia.

## Dataset
Chest X-Ray Pneumonia Dataset(Kaggle) Dataset Details:

Grayscale chest X-ray images

### Two classes:

-Normal (0)

-Pneumonia (1)

Dataset split:

-Training: 5216 images

-Validation: 16 images

-Test: 624 images

This is an unstructured image dataset, where the model learns visual patterns directly from images.

## Installation & Setup
1.Create environment
conda create -n pneumonia_env python=3.11 conda activate pneumonia_env

2.Install dependencies
pip install -r requirements_pneumonia_project.txt

## Project Workflow
1.Load dataset 
2.Apply preprocessing and transformations 
3.Build CNN model 
4.Train the model 
5.Evaluate performance 
6.Visualize results

## Results
Test Accuracy:84%
The model performs well in detecting pneumonia cases, achieving higher precision for the pneumonia class compared to normal cases. However, it shows slight bias due to class imbalance in the training data.

## Evaluation metrics
-Accuracy

-Precision

-Recall

-F1-score

-Confusion Matrix

## Limitations
-Small validation set (16 samples)

-Imbalanced training data

## Future Improvements
-Apply class balancing techniques

-Use transfer learning (ResNet, EfficientNet)

-Increase dataset size and diversity

-Hyperparameter tuning

## Dependencies
-torch

-torchvision

-numpy

-pandas

-matplotlib

-scikit-learn

## Reproducibility
To reproduce this notebook: 
1.Keep the dataset folder structure unchanged. 
2.Run the notebook from top tp bottom
3. Use the same package versions or compatible PyTorch versions.

## API Keys
No API keys are required.

## Author
Varsha Tom
# AI-Based PCB Defect Detection System

Automated Printed Circuit Board (PCB) Defect Inspection Using Deep Learning.

## 1. Project Overview

This project develops an automated PCB defect detection system using deep learning to identify and localize defects in printed circuit board images.

## 2. Defect Classes

The system detects six PCB defect categories:

- Mouse Bite
- Spur
- Missing Hole
- Short
- Open Circuit
- Spurious Copper

## 3. Deep Learning Models

Three object detection models were implemented and evaluated:

- YOLOv8n
- YOLOv8s
- Faster R-CNN with ResNet50-FPN

## 4. Dataset

**Dataset:** Norbert Elter PCB Defect Dataset

**Source:** https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset

A subset of 1,800 images was used:

- Training: 1,400 images
- Validation: 200 images
- Testing: 200 images

## 5. Performance Evaluation

Models were evaluated using:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Inference Time

## 6. Dashboard

The interactive dashboard was developed using Streamlit.

Features:

- PCB image upload
- Automatic defect detection
- Bounding box visualization
- Defect classification
- Confidence scores
- Inference time

## 7. Installation

Install the required dependencies:

`pip install -r requirements.txt`

## 8. Run the Dashboard

`streamlit run app.py`

## 9. Project Files

- `app.py` – Streamlit dashboard application
- `best.pt` – Trained YOLOv8s model
- `requirements.txt` – Required Python packages

## 10. Author

PCB Defect Detection Project
## 11. Faster R-CNN Model Weights

Download the trained Faster R-CNN model:

[Download faster_rcnn_final.pth](https://drive.google.com/file/d/1SLxqYPpmM-jlrwsHXFW7Iw8aJZIG2bTb/view?usp=sharing)

# Fight/Violence Detection Dataset and Model Overview

This contains a dataset and YOLOv8 models (nano and small) trained to detect fights/violence and non-violence/no-fight in both videos and images. The models are optimized for surveillance and security applications where detecting physical confrontations is crucial.

## Dataset Overview

- **Dataset Classes:** The dataset consists of two classes:
  1. **Violence/Fight:** Instances where physical violence is present.
  2. **NoViolence/NoFight:** Instances with no physical confrontations.
  
- **Data Format:** 
  - **Videos** and **Images** are labeled accordingly for each class.
  - The dataset is designed for training deep learning models like YOLOv8 for violence detection.

## Models

- **YOLOv8 Models:** 
  - We have primarily trained **YOLOv8-nano** and **YOLOv8-small** models.
  - These models are lightweight and efficient, making them suitable for real-time detection tasks in resource-constrained environments.

## Purpose

The models are trained to accurately detect violent events in various settings, including crowds, public spaces, and sports activities.

### Key Features:
- **Single Class Detection:**
  - The attached code is specifically designed to detect **one class** at a time, with the focus being on the **Violence/Fight** class.
  - If the purpose is to detect only **Violence/Fight**, the models and code are pre-configured for this task.
  - Non-violence events are ignored during detection, allowing the model to concentrate solely on identifying violent actions.

## Code and Usage Instructions

### Pre-requisites:
- Python 3.8 or higher
- YOLOv8 (Ultralytics)
- PyTorch
- OpenCV


2. **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```



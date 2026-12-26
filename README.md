# Caltech-101 Multi-Class Image Classification (ResNet-18)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)


Modular **PyTorch** image classification system on the **Caltech-101** benchmark using **ResNet-18**, stratified train/validation/test splitting, reproducible configuration, and automated HTML/PDF evaluation reporting.

## Key Features
- **Stratified Dataset Pipeline**: Preserves class balance across 101 object categories despite severe class-count skew in Caltech-101.
- **Centralized Experiment Configuration**: Isolates hyperparameters, transforms, and output paths for repeatable runs.
- **Comprehensive Reporting**: Generates accuracy, per-class metrics, confusion matrices, and formatted evaluation reports (`Report.html`, `Report.pdf`).

## Project Structure
```
caltech101_Image_classification/
├── config.py       # Hyperparameters & paths
├── dataset.py      # Stratified splitting, preprocessing & DataLoaders
├── model.py        # ResNet-18 classifier architecture
├── train.py        # Training loop
├── evaluate.py     # Metrics & visualization generation
├── main.py         # End-to-end entrypoint
├── Report.html / Report.pdf
└── requirements.txt
```

## Tech Stack
Python · PyTorch · Torchvision (ResNet-18) · NumPy · Matplotlib · Scikit-learn

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/caltech101_Image_classification.git
cd caltech101_Image_classification
pip install -r requirements.txt
python main.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

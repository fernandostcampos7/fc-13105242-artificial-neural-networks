# Artificial Neural Networks Coursework: CIFAR-10 Image Classification

This repository contains the coursework for the Artificial Neural Networks module, implementing image classification on the CIFAR-10 dataset using convolutional neural networks (CNNs) with TensorFlow/Keras.

The project is structured in two parts to enable comparison between a baseline approach and a GenAI-assisted improved design.

---

## Project Structure

```
├── part_a/                    # Baseline CNN implementation
│   ├── coursework.ipynb       # Main notebook with baseline model
│   ├── requirements.txt       # Dependencies for Part A
│   └── README.md              # Part A specific documentation
│
├── part_b/                    # GenAI-assisted improved model
│   ├── ai_generated_model.ipynb  # Enhanced model with uncertainty modelling
│   ├── requirements.txt       # Dependencies for Part B
│   └── README.md              # Part B specific documentation
│
└── README.md                  # This file
```

---

## Part A: Baseline CNN

### Overview

Part A implements a baseline convolutional neural network for CIFAR-10 image classification. It establishes the foundation for comparison with the enhanced Part B model.

### Key Features

- CIFAR-10 dataset loading and preprocessing
- Standard CNN architecture with convolutional layers
- Dropout regularisation
- Training with EarlyStopping callback
- Evaluation metrics including confusion matrix
- Confidence distribution analysis
- Basic confidence threshold rule for ambiguity detection

### Notebook

`part_a/coursework.ipynb`

---

## Part B: GenAI-Assisted Model with Uncertainty Modelling

### Overview

Part B builds upon Part A with targeted improvements guided by generative AI (Claude Opus 4.6). The focus is on uncertainty modelling, calibration, and systematic error analysis while maintaining comparability with the baseline.

### Key Features

- **Architecture Improvements**: Enhanced CNN with lightweight attention mechanisms
- **Regularisation**: Dropout with Monte Carlo inference capability
- **Uncertainty Estimation**:
  - Confidence thresholding (softmax probability)
  - Monte Carlo Dropout for epistemic uncertainty
- **Calibration**: Temperature scaling on logits for reliable confidence estimates
- **Error Analysis**:
  - Confusion matrix with systematic pattern analysis
  - Per-class precision and recall
  - Superclass error decomposition (Vehicle vs Animal)

### GenAI Integration

All AI suggestions were documented with an "adopt or reject" log, ensuring transparency in the design process. The generative AI was used to:

- Explore architecture candidates under CPU-only constraints
- Suggest regularisation and training protocol choices
- Recommend uncertainty estimation methods
- Design evaluation techniques for ambiguity detection

### Notebook

`part_b/ai_generated_model.ipynb`

---

## Dataset: CIFAR-10

- **Images**: 60,000 colour images (50,000 training, 10,000 test)
- **Resolution**: 32 × 32 pixels
- **Classes**: 10 categories
  - airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

### Superclass Grouping (used in Part B analysis)

| Superclass  | Classes                           |
| ----------- | --------------------------------- |
| **Vehicle** | airplane, automobile, ship, truck |
| **Animal**  | bird, cat, deer, dog, frog, horse |

---

## Requirements

Both parts use similar dependencies:

- Python 3.10+
- TensorFlow
- NumPy
- Matplotlib
- pandas
- scikit-learn
- SciPy (Part B, for temperature scaling optimisation)

Install dependencies for each part:

```bash
# Part A
cd part_a
pip install -r requirements.txt

# Part B
cd part_b
pip install -r requirements.txt
```

---

## Environment Setup

### 1. Create Virtual Environment

Each part has its own `.venv` directory. From the respective part folder:

```bash
python -m venv .venv
```

### 2. Activate Virtual Environment

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Notebooks

Launch Jupyter from the respective part folder:

```bash
jupyter notebook
```

- **Part A**: Open `coursework.ipynb`
- **Part B**: Open `ai_generated_model.ipynb`

Run all cells sequentially.

---

## Training Constraints

Both parts are designed for CPU-only training with the following constraints:

- **Hardware**: 12th Gen Intel i7-1260P, 16 GB RAM
- **Epochs**: Maximum 40–50
- **Batch Size**: 64
- **Architecture**: Small to medium models only

---

## Comparison Framework

To ensure fair comparison between Part A and Part B:

| Setting           | Fixed                    | Variable              |
| ----------------- | ------------------------ | --------------------- |
| Dataset           | CIFAR-10                 | —                     |
| Preprocessing     | Normalisation to [0, 1]  | Augmentation strategy |
| Validation Split  | Same ratio               | —                     |
| Loss Function     | Categorical crossentropy | —                     |
| Base Architecture | CNN                      | Enhancements allowed  |
| EarlyStopping     | Enabled                  | Patience value        |
| Epochs            | 40–50 max                | Actual stopping point |

---

## Author

**Fernando Campos**
Computer Science with Artificial Intelligence
Coventry University

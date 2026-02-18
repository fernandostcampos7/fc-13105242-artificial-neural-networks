# Ambiguous Image Classification with Uncertainty Modelling (CIFAR-10)

## Overview

This artefact implements a convolutional neural network for CIFAR-10 image classification with an explicit focus on uncertainty, calibration, and misclassification structure. The goal is not just to be correct, but to be *reliably* correct, and appropriately uncertain when the input is ambiguous or difficult to classify.

The work supports a fair comparison between:

- **Part A**: baseline CNN pipeline and evaluation
- **Part B**: GenAI-assisted design improvements under strict CPU-only constraints

---

## Objectives

This project evaluates:

- CIFAR-10 image classification performance
- Ambiguity detection using confidence and uncertainty measures
- Confidence calibration via temperature scaling
- Systematic misclassification patterns using a confusion matrix and superclass analysis
- The impact of GenAI-assisted architectural and evaluation suggestions, including what was adopted or rejected and why

---

## Dataset

**CIFAR-10**

- 60,000 colour images
- Resolution: 32 × 32
- 10 classes

Superclass grouping used in analysis:

- **Vehicle**: airplane, automobile, ship, truck
- **Animal**: bird, cat, deer, dog, frog, horse

This helps distinguish "reasonable" confusions from more severe failures.

---

## Model Characteristics

The Part B model was designed as a comparable, CPU-feasible upgrade to the Part A baseline. It keeps the same overall workflow while adding targeted improvements that affect uncertainty behaviour and calibration quality.

Key elements include:

- Convolutional feature extraction
- Regularisation via Dropout
- Epistemic uncertainty estimation via Monte Carlo Dropout at inference
- Confidence calibration via temperature scaling on logits
- Structured error analysis (confusion matrix and superclass breakdown)

The emphasis is controlled behaviour rather than chasing peak accuracy at any cost.

---

## Uncertainty and Ambiguity Detection

Two complementary approaches are included:

1. **Confidence thresholding (softmax)**
   - Uses maximum softmax probability as a confidence proxy
   - Enables a "defer or flag as ambiguous" rule for low-confidence samples
   - Threshold selection is treated as a decision rule rather than an arbitrary guess

2. **Monte Carlo Dropout (epistemic uncertainty proxy)**
   - Dropout remains active during inference
   - Multiple stochastic forward passes are sampled
   - Predictive variability and mean confidence are computed

This supports the core requirement: detecting ambiguous or difficult-to-classify images.

---

## Calibration

Neural networks are often overconfident. Temperature scaling is applied to improve reliability of predicted probabilities:

- Fits a single temperature parameter on validation logits
- Rescales logits before softmax
- Improves calibration without changing predicted classes

Calibration is used to make "confidence" mean something, rather than just looking confident.

---

## Error Analysis

The artefact goes beyond accuracy by examining *how* the model fails:

- Confusion matrix to reveal systematic confusions
- Per-class behaviour (precision and recall)
- Confidence distribution analysis (correct vs incorrect predictions)
- Superclass error decomposition:
  - **Within-superclass errors**: wrong class, right family
  - **Cross-superclass errors**: wrong family, higher-severity errors

Example interpretation:
- A high within-superclass error rate often indicates visually similar classes
- Cross-superclass errors suggest more serious feature extraction or calibration issues

---

## GenAI-Assisted Design Context (Part B)

This model was developed under a GenAI-assisted workflow as required by the coursework specification.

The generative AI tool used was **Claude Opus 4.6**.

Claude was used to explore and pressure-test:

- architecture candidates under CPU-only constraints
- regularisation and training protocol choices
- uncertainty estimation methods that are fast to implement
- calibration approaches suitable for a fair Part A vs Part B comparison
- evaluation techniques focusing on ambiguity and failure structure

Suggestions were not blindly implemented. Each recommendation was assessed and either adopted, modified, or rejected based on:

- time and compute budget
- implementation risk and stability
- comparability with Part A for fair evaluation
- alignment with the objective of uncertainty-aware behaviour

An "AI suggestion log" was maintained to document what was adopted or rejected and why.

---

## Documented Prompts Used (Decision-Quality)

These are the prompts used to trigger the GenAI tool in a way that reflects decision-making, constraint handling, and auditability rather than "write my whole project".

### Prompt 0: Lock context and constraints
You are an expert ML reviewer. I have a completed Part A CNN on CIFAR-10 using TensorFlow Keras. Part B must repeat the same task with GenAI guidance, and I need to log which suggestions I adopt or reject with reasons.
Constraints: I want minimal disruption to my Part A pipeline and notebook structure.
Training budget: CPU-only training on a 12th Gen Intel i7-1260P, 16 GB RAM. Maximum 40 to 50 epochs. Batch size of 64. Use small to medium architectures only. No heavy models.
Data: CIFAR-10.
Objective: image classification, plus detecting ambiguity using confidence measures. I already use Dropout and EarlyStopping in Part A, along with a confusion matrix, confidence distribution, and a confidence threshold rule.
Before making suggestions, ask me only for essential details. Then propose a Part B plan that stays similar to Part A, including what to change and what to keep fixed for a fair comparison.

### Prompt 1: Architecture options with audit trail
Suggest three feasible architecture candidates for CIFAR-10 that fit my constraints and are comparable to my Part A CNN.
Candidate A: minimal upgrade to baseline CNN
Candidate B: CNN with a lightweight attention mechanism
Candidate C: more advanced option, but still feasible
For each candidate, provide:
1. what changes relative to a baseline CNN
2. expected benefit
3. risk and cost
4. why it is suitable for ambiguity detection
End with a clear recommendation on which candidate I should implement for Part B and why, considering the need for comparability and limited time.

### Prompt 2: Pick one design and give a crisp spec
I will implement your recommended candidate for Part B. Provide a precise architecture specification in bullet points, including layer types, key hyperparameters, and where regularisation is applied. Keep it ready for implementation and minimal.
Also, provide a short "design rationale" paragraph to clarify why these choices suit CIFAR-10 and ambiguity detection.

### Prompt 3: Minimal Keras code skeleton
Based on the architecture you recommended for Part B, can you write the TensorFlow Keras model code?
Please keep it minimal and ready to copy-paste.
Assume I already have:
• CIFAR-10 loading
• preprocessing / scaling
• train / validation split
• callbacks and training loop
Output only:
• a build_model() function that returns a compiled model
• any small helper function needed for the SE attention block
Important constraints:
• Keep the architecture exactly as you specified
• No training loop
• No plots
• No temperature scaling or calibration code
• No extra features or commentary
• Keep it readable and stable

### Prompt 4: Hyperparameter tuning suggestions
Suggest a hyperparameter tuning plan for the Part B model that is realistic under my time constraints.
Provide:
1. a short list of 6 to 10 hyperparameters worth tuning (learning rate, optimiser settings, dropout rate, weight decay, batch size, augmentation, etc.)
2. recommended starting values
3. which ones matter most for generalisation and confidence behaviour
4. a minimal search plan (e.g., two or three short runs)
End with a single recommended configuration to try first.

### Prompt 5: Training protocol to keep comparison fair
I need Part A vs Part B to be comparable. Tell me what must remain constant and what can change without losing fairness.
Output a table with columns: "Setting", "Keep fixed", "Allowed to change", "Why".
Include: preprocessing, augmentation, epochs, EarlyStopping, validation split, optimiser, loss, random seeds, and any calibration steps.

### Prompt 6: Uncertainty and ambiguity detection methods
Propose two uncertainty methods suitable for my Part B model that I can implement quickly and compare fairly to Part A.
Method 1 must be confidence thresholding on softmax, but propose a better way to choose the threshold than picking 0.6 arbitrarily.
Method 2 should be a lightweight epistemic uncertainty method, like Monte Carlo Dropout, if feasible.
For each method:
1. what it measures
2. why it helps for ambiguous CIFAR-10 samples
3. minimal implementation steps
4. how to report results
End with a recommendation: implement one or both, and why.

### Prompt 7: Evaluation beyond accuracy
Design an evaluation plan that goes beyond accuracy and directly supports ambiguity detection and misclassification analysis.
Must include: confusion matrix, per-class precision and recall, and at least two uncertainty diagnostics.
For each metric or plot, explain what decision or insight it supports. Keep it ready for a report and concise.

### Prompt 8: Expected failure modes and confusions
Predict the most likely systematic confusions in CIFAR-10 for a CNN style model and explain why in terms of visual features and dataset properties.
Provide 6 to 10 concrete confusion pairs and what features drive them.
Then tell me what analysis I should run in my notebook to check if my model shows the same patterns.

### Prompt 9: Adopt or reject log template
Create an "AI suggestion log" table for Part B with 12 to 20 entries covering architecture, training, regularisation, uncertainty handling, and evaluation.
For each entry include: "Claude suggestion", "Adopted", "What I implemented", "Why adopted or rejected", "Expected impact".
Make sure entries are specific and realistic, not generic.

### Prompt 10: This week's concept integration without scope explosion
Use this to bring in attention or ethics without derailing.
Based on this week's topics (attention mechanisms, ethics, explainable AI), suggest one minimal addition I can include in Part B that is credible and does not require revising my whole project.
Provide: what to add, why it helps, and how I can evaluate it.
Make sure it remains comparable to Part A.

### Final Artefact Consolidation Prompt (Part B)
We have now:
• analysed architectural options
• selected a final model design
• accepted and rejected specific suggestions with justification
• defined hyperparameters and regularisation strategy
• chosen uncertainty and ambiguity detection mechanisms
• ensured comparability with the Part A baseline
Your task now is to produce the final Part B artefact in its refined, coherent, and efficient form.
Requirements:
1. The implementation must follow the same procedural structure as Part A:
   - Data loading (assume CIFAR-10 already available)
   - Preprocessing
   - Model definition
   - Training with callbacks
   - Evaluation on test set
   - Confusion matrix
   - Uncertainty analysis
2. The model must incorporate the agreed improvements (architecture upgrades, regularisation strategy, and uncertainty mechanism).
3. Code must be clean, production-style TensorFlow/Keras.
   - Avoid boilerplate repetition.
   - Modularise using helper functions where necessary.
   - Prioritise clarity and reproducibility.
4. Include:
   - Training/validation curve plotting
   - Explicit uncertainty threshold mechanism
   - Any selected advanced feature (e.g., lightweight attention or MC Dropout)
5. Provide the output in well-structured blocks rather than one monolithic script if it improves clarity.
6. Do not include explanations unless strictly necessary for implementation clarity.
This should represent the strongest research-grade version of the model under the given constraints while remaining comparable to the Part A baseline for fair evaluation.

---

## How to Run

This repository is designed to be executed as a notebook-based workflow consistent with Part A.

Typical steps:

1. Create and activate a virtual environment
2. Install dependencies
3. Run the notebook cells in order

Notes:
- CPU-only training is assumed
- Training budget is capped at 40 to 50 epochs
- Early stopping is used to avoid wasting time on dead-end training

---

## Dependencies

Typical dependencies include:

- Python 3.10+
- TensorFlow
- NumPy
- SciPy (for optimisation in temperature scaling)
- Matplotlib
- scikit-learn (for metrics and confusion matrix utilities)

---

## Author

Fernando Campos
Computer Science with Artificial Intelligence
Coventry University
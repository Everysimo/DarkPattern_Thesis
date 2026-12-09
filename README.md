# DarkPattern_Thesis

**BSc Computer Science Thesis (University of Salerno, 2022 · `110/110 cum laude`)** — Machine Learning & NLP pipeline for automated classification of **15 web dark pattern categories**.

---

## Overview

Deceptive UX ("dark patterns") manipulates user choices across e-commerce and web interfaces. This repository implements a supervised NLP classification pipeline trained on scraped and labeled dark-pattern instances, alongside behavioral analysis concepts (clicks, dwell time, navigation patterns).

## Pipeline & Results

- **Dataset:** `dark-patterns-v2.csv` covering **15 dark pattern classes**.
- **Feature Extraction & Balancing:** `TF-IDF` vectorization combined with over-sampling to handle class imbalance.
- **Model Benchmarking (`DarkPattern_Classifier.ipynb` & `Classifier_Analysis/`):** Evaluated **5 classifiers** using **Stratified K-Fold cross-validation**.
- **Best Result:** **`LinearSVC`** achieved **94.7% accuracy** with **6x faster fitting time** compared to heavier candidate models.

## Repository Contents

```text
DarkPattern_Classifier.ipynb  # Main NLP preprocessing, training & Stratified K-Fold evaluation notebook
dark-patterns-v2.csv          # Labeled dataset across 15 dark pattern categories
Classifier_Analysis/          # Comparative model metrics and evaluation outputs
```

## Quick Start

```bash
pip install jupyter scikit-learn pandas numpy imbalanced-learn
jupyter notebook DarkPattern_Classifier.ipynb
```

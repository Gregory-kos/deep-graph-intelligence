# 🕸️ Network Analytics & Graph-Based Predictive Modeling

A technical framework for analyzing large-scale graph-structured data and implementing predictive models for network analysis. This project provides an end-to-end pipeline for node classification, relationship prediction, and community detection within complex networks.

## 🛠️ System Overview

### 1. Comparative Model Pipeline
The project implements a modular pipeline for evaluating various graph neural architectures under controlled conditions:
- **Supported Architectures:** GCN, GAT, GraphSAGE, GIN, and Transformer-based convolutions.
- **Evaluation Framework:** Automated benchmarking across multiple data partitions to ensure consistency in performance metrics.
- **Calibration Analysis:** Integration of **Expected Calibration Error (ECE)** to measure the reliability of model output probabilities.

### 2. Reliability & Stress Testing
A dedicated module for assessing system performance under degraded data conditions:
- **Structural Integrity:** Analysis of model behavior when edges are removed (simulating incomplete network data).
- **Feature Robustness:** Stress-testing node-level data against Gaussian noise to evaluate feature-dependency limits.

### 3. Model Interpretability & Visualization
Tools for inspecting and auditing model decisions:
- **Neighborhood Analysis:** Identification of influential sub-graphs and connection paths that contribute to specific predictions.
- **Dimensionality Reduction:** 2D visualization of high-dimensional node embeddings using **t-SNE** for cluster analysis.

### 4. Interactive Dashboard & Simulator
A live testing interface built with **Streamlit** for real-time network manipulation:
- **Dynamic Node Registration:** Add new nodes to the graph and observe immediate classification results.
- **Predictive Link Analysis:** Engines for identifying potential future connections based on existing network topology.
- **Metric Reporting:** Real-time generation of confusion matrices and performance reports.

## ⚙️ Technical Stack
- **Frameworks:** PyTorch, PyTorch Geometric.
- **Optimization Tools:** Optuna for hyperparameter search.
- **Data Engineering:** NetworkX, NumPy, Pandas.
- **UI/Visualization:** Streamlit, Matplotlib.

---
*A modular engineering framework for processing, analyzing, and building predictive models on graph-structured data.*

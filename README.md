# From-Scratch ML

![SoroushTechCraft](https://img.shields.io/badge/SOROUSH%20TECH%20CRAFT-Black%20%2F%20Emerald-00E676?style=for-the-badge&labelColor=111111)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Classic and modern machine learning algorithms implemented from scratch in pure Python.**

No scikit-learn / TensorFlow / PyTorch for the core logic.  
The goal is deep understanding of the mathematics and engineering decisions behind each algorithm.

## Philosophy

- Clean, readable reference implementations
- Explicit contracts and edge-case handling
- Unit tests that verify correctness
- Complexity notes and numerical stability considerations
- Optional comparison with library versions (not required for the core)

## Algorithms (Roadmap)

| ID | Algorithm | Status |
|----|-----------|--------|
| ML-001 | Linear Regression (GD + Normal Equation) | ✅ |
| ML-002 | Logistic Regression | 🚧 |
| ML-003 | K-Means Clustering | ✅ |
| ML-004 | PCA (via SVD) | ✅ |
| ML-005 | Decision Tree (CART) | 🚧 |
| ML-006 | Random Forest | Planned |
| ML-007 | Naive Bayes | Planned |
| ML-008 | k-NN + KD-Tree | Planned |
| ML-009 | Soft-Margin SVM | Planned |
| ML-010 | MLP + Backpropagation | Planned |
| ML-011 | Gradient Boosting (simple) | Planned |
| ML-012 | Mini Transformer Encoder | Planned |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\\Scripts\\activate on Windows
pip install -e ".[dev]"
pytest -v
```

## Structure

```
algorithms/
  linear_regression/
  kmeans/
  pca/
tests/
```

## License

MIT

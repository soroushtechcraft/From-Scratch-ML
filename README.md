# From-Scratch ML | SoroushTechCraft

![SoroushTechCraft](https://img.shields.io/badge/SOROUSH%20TECH%20CRAFT-Black%20%2F%20Emerald-00E676?style=for-the-badge&labelColor=111111)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Stars](https://img.shields.io/github/stars/soroushtechcraft/From-Scratch-ML?style=for-the-badge)
![Issues](https://img.shields.io/github/issues/soroushtechcraft/From-Scratch-ML?style=for-the-badge)

**Classic and modern machine learning algorithms implemented from scratch in pure Python.**

No scikit-learn / TensorFlow / PyTorch for the core logic.  
The goal is deep understanding of the mathematics and engineering decisions behind each algorithm.

**Languages:** [English](README.md) · [فارسی](README.fa.md) · [Русский](README.ru.md)

## Philosophy

- Clean, readable reference implementations
- Explicit contracts and edge-case handling
- Unit tests that verify correctness
- Complexity notes and numerical stability considerations

## Algorithms

| ID | Algorithm | Status |
|----|-----------|--------|
| ML-001 | Linear Regression (GD + Normal Equation) | ✅ |
| ML-002 | Logistic Regression | ✅ |
| ML-003 | K-Means Clustering | ✅ |
| ML-004 | PCA (via SVD) | ✅ |
| ML-005 | Gaussian Naive Bayes | ✅ |
| ML-006 | Decision Tree (CART) | 🚧 |
| ML-007 | Random Forest | Planned |
| ML-008 | k-NN | Planned |
| ML-009 | Soft-Margin SVM | Planned |
| ML-010 | MLP + Backpropagation | Planned |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## License

MIT © [SoroushTechCraft](https://github.com/soroushtechcraft)

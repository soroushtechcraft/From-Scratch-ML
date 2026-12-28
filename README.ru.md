# ML с нуля | SoroushTechCraft

![SoroushTechCraft](https://img.shields.io/badge/SOROUSH%20TECH%20CRAFT-Black%20%2F%20Emerald-00E676?style=for-the-badge&labelColor=111111)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Классические и современные алгоритмы машинного обучения, реализованные с нуля на чистом Python.**

Без scikit-learn / TensorFlow / PyTorch в ядре.  
Цель — глубокое понимание математики и инженерных решений за каждым алгоритмом.

**Языки:** [English](README.md) · [فارسی](README.fa.md) · [Русский](README.ru.md)

## Философия

- Чистые и читаемые эталонные реализации
- Явные контракты и обработка крайних случаев
- Модульные тесты для проверки корректности
- Заметки о сложности и численной устойчивости

## Алгоритмы

| ID | Алгоритм | Статус |
|----|----------|--------|
| ML-001 | Линейная регрессия (GD + нормальные уравнения) | ✅ |
| ML-002 | Логистическая регрессия | ✅ |
| ML-003 | Кластеризация K-Means | ✅ |
| ML-004 | PCA (через SVD) | ✅ |
| ML-005 | Дерево решений (CART) | 🚧 |
| ML-006 | Случайный лес | Планируется |
| ML-007 | Naive Bayes | Планируется |
| ML-008 | k-NN | Планируется |
| ML-009 | SVM с мягким зазором | Планируется |
| ML-010 | MLP + обратное распространение | Планируется |

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## Лицензия

MIT © [SoroushTechCraft](https://github.com/soroushtechcraft)

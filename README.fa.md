# یادگیری ماشین از صفر | SoroushTechCraft

![SoroushTechCraft](https://img.shields.io/badge/SOROUSH%20TECH%20CRAFT-Black%20%2F%20Emerald-00E676?style=for-the-badge&labelColor=111111)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**پیاده‌سازی الگوریتم‌های کلاسیک و مدرن یادگیری ماشین از صفر با پایتون خالص.**

بدون استفاده از scikit-learn / TensorFlow / PyTorch در هسته اصلی.  
هدف، درک عمیق ریاضیات و تصمیم‌های مهندسی پشت هر الگوریتم است.

**زبان‌ها:** [English](README.md) · [فارسی](README.fa.md) · [Русский](README.ru.md)

## فلسفه

- پیاده‌سازی‌های مرجع تمیز و خوانا
- قراردادهای صریح و مدیریت حالت‌های مرزی
- تست واحد برای صحت‌سنجی
- نکات پیچیدگی و پایداری عددی

## الگوریتم‌ها

| شناسه | الگوریتم | وضعیت |
|-------|----------|--------|
| ML-001 | رگرسیون خطی (گرادیان نزولی + معادله نرمال) | ✅ |
| ML-002 | رگرسیون لجستیک | ✅ |
| ML-003 | خوشه‌بندی K-Means | ✅ |
| ML-004 | تحلیل مؤلفه‌های اصلی (PCA) | ✅ |
| ML-005 | درخت تصمیم (CART) | 🚧 |
| ML-006 | جنگل تصادفی | برنامه‌ریزی‌شده |
| ML-007 | Naive Bayes | برنامه‌ریزی‌شده |
| ML-008 | k-NN | برنامه‌ریزی‌شده |
| ML-009 | SVM با حاشیه نرم | برنامه‌ریزی‌شده |
| ML-010 | شبکه عصبی + پس‌انتشار | برنامه‌ریزی‌شده |

## شروع سریع

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## لایسنس

MIT © [SoroushTechCraft](https://github.com/soroushtechcraft)

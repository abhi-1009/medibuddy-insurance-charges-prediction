<div align="center">

# 🏥 MediBuddy Insurance Charges: Analysis and Prediction

[![Video](https://img.shields.io/badge/🎥_VIDEO-Watch_(6_min)-1757AC?style=for-the-badge)](https://youtu.be/REPLACE_WITH_VIDEO_ID)
[![Report](https://img.shields.io/badge/📄_REPORT-PDF-F47230?style=for-the-badge)](docs/MediBuddy_Project_Report.pdf)
[![Code](https://img.shields.io/badge/🐍_CODE-Python_script-2E7D32?style=for-the-badge)](medibuddy_insurance_capstone.py)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)

</div>

**Problem:** what drives the amount MediBuddy spends on each health insurance policy, and can we predict it?<br>
**Data:** 2 Excel files (price and personal details), 1,338 policies, merged on policy number.<br>
**Method:** cleaning → merge → 14 EDA charts → feature engineering → 4 models + GridSearchCV (5-fold CV).<br>
**Result:** tuned **Ridge regression**, CV R² **0.85**, CV RMSE **INR 4,602**, test MAE **INR 2,003**.<br>
**Top insight:** smokers are **20.5%** of policies but **49.5%** of all charges, costing **3.8×** as much.

<p align="center"><img src="charts/figure_09.png" width="75%" alt="BMI matters mainly for smokers"></p>

---

## 💡 Answers to the 8 business questions

| Question | Answer | Charts |
|---|---|---|
| 1. Does gender matter? | No. Men cost more only because more men smoke | 2, 3 |
| 2. Average spend per policy? | INR 13,270 mean, INR 9,382 median | 1 |
| 3. Separate policies by region? | No. Southeast costs more due to more smokers and higher BMI | 4, 5 |
| 4. Do dependents matter? | A minor factor (correlation 0.07) | 6 |
| 5. Does BMI help? | Yes, with smoking: obese smokers average INR 41,558 | 9, 10 |
| 6. Is smoking status needed? | Yes, the most important fact | 7, 8 |
| 7. Is age a barrier? | No, a pricing factor: cost doubles from 18–25 to 56–64 | 11, 12 |
| 8. BMI-based discount? | Not on BMI alone. Non-smokers first, BMI below 30 as a bonus | 10, 13 |

## 🚀 Recommendations

| # | Recommendation | Evidence |
|---|---|---|
| 1 | Record and verify smoking status | 20.5% of policies, 49.5% of charges |
| 2 | Treat obese smokers as the priority risk group | INR 41,558 average |
| 3 | Discount non-smokers, BMI below 30 as an extra reward | Normal-weight smoker INR 19,942 vs obese non-smoker INR 8,843 |
| 4 | Use age bands; not gender or region as eligibility rules | Age doubles cost; gender and region effects come from smoking |
| 5 | Use the model as a first estimate; review high predictions | Average error about INR 2,000 |

---

<details>
<summary><b>🤖 Model results and method checks</b></summary>

| Model | CV R² | CV RMSE (INR) | Test R² | Test MAE (INR) |
|---|---|---|---|---|
| Mean baseline (predicts the average) | 0.00 | 12,098 | – | – |
| **Ridge (tuned linear)** ⭐ | **0.850** | **4,602** | 0.921 | 2,003 |
| XGBoost | 0.844 | 4,701 | 0.920 | 2,114 |
| Random Forest | 0.841 | 4,733 | 0.922 | 2,101 |
| Decision Tree | 0.827 | 4,923 | 0.911 | 2,177 |

- ✅ **Baseline:** every model cuts the error by more than half against always predicting the average.
- ✅ **No leakage:** fixed 0/1 and one-hot encoding; scaling fitted inside a pipeline on training folds only; repeated record removed before the split.
- ✅ **Cross-validation:** GridSearchCV, 5-fold; the model is chosen on CV error, and the test set is used only once.
- ✅ **Residuals:** checked in Charts 16–17; large misses are rare, unusual claims.
- ✅ **Stability:** R² over 20 different splits averaged 0.86 (0.80 to 0.93).
- **Feature engineering** gave the biggest gain: `smoker_bmi`, `obese`, `smoker_obese`, `age_squared` raised Linear Regression from R² 0.72 to 0.85.

</details>

<details>
<summary><b>🔍 Data checks</b></summary>

| Check | Result |
|---|---|
| Missing values, duplicate rows | ✅ 0 in both files |
| Policy numbers unique and all matched | ✅ 1,338 of 1,338 |
| Row order of the two files | Different, so merged on the key, not by position |
| High-charge outliers | 139 kept: 136 are smokers, so real costs |

</details>

<details>
<summary><b>🚀 How to run</b></summary>

```bash
git clone https://github.com/abhi-1009/medibuddy-insurance-charges-prediction.git
cd medibuddy-insurance-charges-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python medibuddy_insurance_capstone.py
```

The data files are not included. Place the two Excel files in the project folder first. The script saves the charts in `charts/` and the model as `medibuddy_model.joblib`.

```
├── charts/                          # 18 charts (Charts 16–17 share figure_16)
├── docs/MediBuddy_Project_Report.pdf
├── medibuddy_insurance_capstone.py
├── medibuddy_model.joblib
└── requirements.txt
```

</details>

<details>
<summary><b>⚠️ Limitations</b></summary>

- One snapshot with no dates, premium, medical history or claim type.
- Results show association, not cause.
- Less reliable for large unexpected claims; untested outside ages 18–64.

</details>

---

<div align="center">

**Abhijit Sinha** ·
[![GitHub](https://img.shields.io/badge/GitHub-abhi--1009-181717?logo=github)](https://github.com/abhi-1009)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Abhijit_Sinha-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abhijit-sinha-053b159a)
[![Email](https://img.shields.io/badge/Email-sinhaabhijit12@yahoo.com-6001D2?logo=yahoo&logoColor=white)](mailto:sinhaabhijit12@yahoo.com)

</div>
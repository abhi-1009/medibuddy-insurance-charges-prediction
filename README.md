<div align="center">

# 🏥 MediBuddy Insurance Charges: Analysis and Prediction

### Health insurance analytics: what drives the cost of a policy, and how much will the next one cost?

**From two raw Excel files to 18 business charts and a tuned machine learning model that predicts insurance charges.**

[![Video](https://img.shields.io/badge/🎥_VIDEO-Watch_the_walkthrough-1757AC?style=for-the-badge)](docs/MediBuddy_Video_Explanation.mp4)
[![Report](https://img.shields.io/badge/📄_REPORT-Project_report_PDF-F47230?style=for-the-badge)](docs/MediBuddy_Project_Report.pdf)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data_cleaning-150458?logo=pandas&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-18_charts-4C72B0)
![SciPy](https://img.shields.io/badge/SciPy-Statistical_tests-8CAAE6?logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Models_&_GridSearchCV-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-189FDD)
![Model](https://img.shields.io/badge/Best_model-Ridge_CV_R²_0.85-2E7D32)

**[📄 Project report](docs/MediBuddy_Project_Report.pdf)** ·
**[🐍 Analysis code](medibuddy_insurance_capstone.py)** ·
**[📊 Charts](charts/)**

</div>

---

## 📖 Overview

MediBuddy is a digital healthcare platform from Medi Assist, based in Bangalore. This project studies **1,338 health insurance policies** to find what drives the amount the company spends on each policy, and builds a model that predicts it:

1. **Clean and check** the two provided Excel files with Python (pandas).
2. **Merge** them into one analytical dataset using **policy number** as the key.
3. **Explore** the data with **14 EDA charts** that answer 8 business questions.
4. **Encode and engineer** features based on what the EDA showed.
5. **Train and tune** 4 regression models with **GridSearchCV and 5-fold cross-validation**.
6. **Evaluate** the final model, and **recommend** changes to policies and discounts.

### 🎯 Business questions
| # | Question | Charts |
|---|---|---|
| 1 | 👫 Does gender matter as a constraint for extending policies? | 2, 3 |
| 2 | 💰 What is the average amount spent per policy? | 1 |
| 3 | 🗺️ Should separate policies be offered by region? | 4, 5 |
| 4 | 👨‍👩‍👧 Does the number of dependents change the amount claimed? | 6 |
| 5 | ⚖️ Does BMI help estimate the claim? | 9, 10 |
| 6 | 🚬 Does the company need to know whether a person smokes? | 7, 8 |
| 7 | 🎂 Is age a barrier to insurance claims? | 11, 12 |
| 8 | 🏷️ Can discounts be given after checking BMI? | 10, 13 |

---

## 📊 Headline numbers

| KPI | Value |
|---|---|
| Policies analysed | **1,338** |
| Average charge per policy | **INR 13,270** (median INR 9,382) |
| Smoker vs non-smoker average | **INR 32,050 vs INR 8,434** (3.8×) |
| Smokers' share of policies / of charges | **20.5% / 49.5%** |
| Obese smokers' average charge | **INR 41,558** |
| Final model | **Ridge regression**, CV R² **0.850** |
| Average prediction error (test MAE) | **INR 2,003** |

---

## ✨ Charts

| Section | Charts |
|---|---|
| 💰 **Spend** | Distribution of charges with mean and median |
| 👫 **Gender** | Charges by sex; sex × smoker averages |
| 🗺️ **Region** | Average charge by region; smokers and BMI by region |
| 🚬 **Smoking** | Smoker vs non-smoker charges; share of policies vs share of spend |
| ⚖️ **BMI** | BMI vs charges by smoker; BMI group × smoker averages |
| 🎂 **Age** | Age vs charges; average by age group; age × BMI heatmap |
| 🤖 **Model** | Tuning before/after, actual vs predicted, residuals, feature importance |

### 📸 Screenshots

<p align="center">
  <img src="charts/figure_01.png" width="48%" alt="Distribution of charges">
  <img src="charts/figure_07.png" width="48%" alt="Smokers vs non-smokers">
</p>
<p align="center">
  <img src="charts/figure_08.png" width="48%" alt="Smokers share of policies and charges">
  <img src="charts/figure_09.png" width="48%" alt="BMI vs charges by smoker">
</p>
<p align="center">
  <img src="charts/figure_10.png" width="48%" alt="Charges by BMI group and smoker">
  <img src="charts/figure_12.png" width="48%" alt="Charges by age group">
</p>
<p align="center">
  <img src="charts/figure_15.png" width="48%" alt="Tuning before and after">
  <img src="charts/figure_17.png" width="48%" alt="Feature importance">
</p>
<p align="center">
  <img src="charts/figure_16.png" width="97%" alt="Actual vs predicted and residuals">
</p>

> Charts 16 and 17 are saved together in `figure_16.png`, so `figure_17.png` holds Chart 18.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Price file: age, sex, BMI, charges"] --> C["Clean and check: missing, duplicates, keys, text"]
    B["Personal file: children, smoker, region"] --> C
    C --> D["Merge on policy number: 1,338 rows, 8 columns"]
    D --> E["EDA: 14 charts, 8 business questions"]
    D --> F["Feature encoding and engineering"]
    F --> G["4 models + GridSearchCV, 5-fold CV"]
    G --> H["Evaluation and feature importance"]
    E --> I["Insights and recommendations"]
    H --> I
    H --> J["medibuddy_model.joblib"]
```

### 📦 Data at a glance
| File | Rows | Columns |
|---|---|---|
| Medibuddy_Insurance_Data_Price.xlsx | 1,338 | Policy no., age, sex, BMI, charges in INR |
| Medibuddy_insurance_data_personal_details.xlsx | 1,338 | Policy no., children, smoker, region |

Ages 18 to 64 · 4 regions · 0 to 5 children · 0 missing values

> 🔒 The data files are **not included** in this repository. Place the two Excel files in the project folder before running the code.

---

## 🧮 Feature engineering

| Feature | Why |
|---|---|
| `sex`, `smoker` → 0/1 | Two values each |
| `region` → one-hot (first level dropped) | Four values with no order |
| `obese` (BMI ≥ 30) | Charges jump above BMI 30 for smokers (Chart 9) |
| `smoker_bmi`, `smoker_obese` | BMI matters mainly for smokers (Charts 9 and 10) |
| `age_squared` | Costs rise faster at older ages (Chart 12) |
| `policy_no` dropped | It is only an ID |

---

## 🤖 Model results

| Model | CV R² | CV RMSE (INR) | Test R² | Test MAE (INR) |
|---|---|---|---|---|
| ⭐ **Ridge (tuned linear)** | **0.850** | **4,602** | 0.921 | 2,003 |
| XGBoost | 0.844 | 4,701 | 0.920 | 2,114 |
| Random Forest | 0.841 | 4,733 | 0.922 | 2,101 |
| Decision Tree | 0.827 | 4,923 | 0.911 | 2,177 |

<details>
<summary><b>Click to see the tuning details</b></summary>

| Model | Best settings (GridSearchCV, 5-fold) | CV RMSE before → after |
|---|---|---|
| Ridge | alpha = 1 | 4,602 → 4,602 |
| Decision Tree | max_depth = 6, min_samples_leaf = 10 | 6,950 → 4,923 |
| Random Forest | n_estimators = 200, max_depth = 6, max_features = 0.5, min_samples_leaf = 5 | 5,070 → 4,733 |
| XGBoost | n_estimators = 300, max_depth = 2, learning_rate = 0.03 | 5,369 → 4,701 |

- The final model is chosen by the **lowest cross-validated RMSE**; the test set is used only at the end.
- **Feature engineering gave the biggest gain:** Linear Regression improved from a CV R² of 0.722 to 0.849.
- Over 20 different train/test splits, R² averaged **0.86** (range 0.80 to 0.93), so **0.85** is the fair estimate.

</details>

---

## 📁 Project structure

```
medibuddy-insurance-charges-prediction/
├── charts/                              # 17 chart images (18 charts)
├── docs/
│   ├── MediBuddy_Project_Report.pdf     # full project report
│   └── MediBuddy_Video_Explanation.mp4  # video walkthrough
├── medibuddy_insurance_capstone.py      # full analysis and model code
├── medibuddy_model.joblib               # trained Ridge model
├── requirements.txt
├── .gitignore
└── README.md
```

> 🔒 **Local only, never committed:** the two Excel files, `medibuddy_merged.csv` and `venv/`.

---

## 🚀 Getting started (local)

**Prerequisites:** Python 3.11+ and VS Code (with the Python and Jupyter extensions to run it section by section).

```bash
# 1. Get the code
git clone https://github.com/abhi-1009/medibuddy-insurance-charges-prediction.git
cd medibuddy-insurance-charges-prediction

# 2. Create a virtual environment and install packages
python -m venv venv
venv\Scripts\activate            # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 3. Add the two Excel files to this folder, then run
python medibuddy_insurance_capstone.py
```

The script prints every table, saves the charts in `charts/`, and writes `medibuddy_merged.csv` and `medibuddy_model.joblib`.

**Run it step by step:** open the file in VS Code, choose the `venv` kernel, and click **Run Cell** above each `# %%` section.

---

## 🔍 Data quality checks

| Check | Result |
|---|---|
| Missing values in both files | ✅ 0 |
| Duplicate rows | ✅ 0 |
| Policy numbers unique in both files | ✅ 1,338 of 1,338 |
| Every policy matched in the merge | ✅ 1,338 matched, 0 left over |
| Text categories consistent | ✅ 2 sexes, 2 smoker values, 4 regions |
| Repeated record (same details, different policy no.) | ✅ 1 pair found, one removed before modelling |
| High-charge outliers | ✅ 139 found, 136 are smokers, kept as real costs |

---

## 💡 Key insights

- 🚬 **Smoking drives cost:** smokers cost **3.8×** as much and are 20.5% of policies but **49.5% of charges**.
- ⚖️ **BMI matters for smokers:** correlation **0.81** for smokers, only **0.08** for non-smokers; obese smokers average **INR 41,558**.
- 🎂 **Age is a pricing factor:** the average doubles from INR 9,087 (18–25) to INR 18,796 (56–64).
- 👫 **Gender does not matter:** men cost more on average only because more men smoke (23.5% vs 17.4%).
- 🗺️ **Region does not need separate policies:** the Southeast costs more because it has more smokers and higher BMI (Kruskal-Wallis p = 0.19).
- 👨‍👩‍👧 **Dependents are a minor factor:** correlation only **0.07**.

## 🚀 Recommendations

| # | Recommendation | Evidence |
|---|---|---|
| 1 | Record and verify smoking status on every application | Smokers are 20.5% of policies but 49.5% of charges |
| 2 | Treat obese smokers as the priority risk group, with quit-smoking and weight programmes | Obese smokers average INR 41,558 |
| 3 | Give non-smokers a healthy-lifestyle discount, with BMI below 30 as an extra reward | A normal-weight smoker (INR 19,942) costs over twice an obese non-smoker (INR 8,843) |
| 4 | Use age bands in pricing, but not gender or region as eligibility rules | Age doubles the average; gender and region effects disappear after smoking |
| 5 | Use the model as a first estimate, and send high predictions for review | CV R² 0.85, average error about INR 2,000 |

---

## 🧗 Challenges and how they were solved

| Challenge | Solution |
|---|---|
| The two files list policies in a different order (0 rows match by position) | Merged on policy number with a one-to-one check, instead of copying columns side by side |
| One pair of policies was identical in every field except policy number | Kept both for EDA, removed one before modelling so it could not appear in both train and test |
| 139 very high charges looked like outliers | Checked them first: 136 are smokers, so they were kept as real costs |
| BMI looked weak overall (correlation 0.20) | Split by smoking status, then added `smoker_bmi` and `obese` features |
| Untuned trees overfitted (train R² 0.998, CV R² 0.647) | GridSearchCV with 5-fold cross-validation limited tree depth and leaf size |
| Test R² (0.92) looked better than cross-validation (0.85) | Repeated the split 20 times and reported the fair range |
| VS Code's Interactive window used the main Python, not `venv` | Selected the `venv` kernel so every library was found |

---

## ✅ Evaluation checklist

| Requirement from the project brief | How this project meets it |
|---|---|
| Data preprocessing | Missing value, duplicate, key and category checks; outlier review |
| Merge the two datasets on policy number | One-to-one merge, all 1,338 policies matched |
| Feature encoding | 0/1 encoding, one-hot region, 4 engineered features |
| EDA with 10 to 15 charts answering the business questions | 14 EDA charts covering all 8 questions |
| Linear Regression, Decision Tree, Random Forest, XGBoost | All 4 trained and compared |
| Hyperparameter tuning with cross-validation or grid search | GridSearchCV with 5-fold cross-validation |
| Model evaluation | R², RMSE, MAE, actual vs predicted, residuals, feature importance |
| Insights and recommendations | 8 answered questions and 5 recommendations with evidence |
| Video explanation | Walkthrough of the code, steps, insights and recommendations |

---

## ⚠️ Limitations and future work

- ⏳ One snapshot of 1,338 policies with no dates, so trends cannot be studied.
- 💰 No premium, medical history, claim type or policy type, so profit and discount size cannot be calculated.
- 🔗 The results show association, not proof of cause.
- 🎯 The model is less reliable for large unexpected claims and is untested outside ages 18 to 64.

**Ideas:** add medical history and claim type, deploy the model in a small web app, log predictions against actual charges, and retrain when the error grows.

---

## 🙏 Acknowledgements

- **MediBuddy** for the business problem and datasets
- The mentors and project sessions that guided the work
- The open-source communities behind Python, pandas, seaborn, SciPy, scikit-learn and XGBoost

---

<div align="center">

### 👤 Author

**Abhijit Sinha**

[![GitHub](https://img.shields.io/badge/GitHub-abhi--1009-181717?style=flat&logo=github)](https://github.com/abhi-1009)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Abhijit_Sinha-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abhijit-sinha-053b159a)
[![Email](https://img.shields.io/badge/Email-sinhaabhijit12@yahoo.com-6001D2?style=flat&logo=yahoo&logoColor=white)](mailto:sinhaabhijit12@yahoo.com)

⭐ If you found this project useful, please star the repository.

</div>

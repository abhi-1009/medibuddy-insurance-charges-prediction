# %% [markdown]
# # MediBuddy Insurance Charges: Analysis and Prediction
# **Capstone project | Abhijit Sinha**
#
# **Goal:** find what drives the amount spent on each policy, answer the 8 business questions, and build a model that predicts the amount.
#
# **Stages:** load → clean → merge → EDA (14 charts) → feature encoding → 4 models → tuning → evaluation → recommendations

# %% [markdown]
# ## 1. Setup

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import joblib

from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

BLUE, ORANGE = "#257de0", "#f47230"          # blue = non-smoker / default, orange = smoker
SMOKER_COLORS = {"no": BLUE, "yes": ORANGE}
sns.set_theme(style="white", rc={"figure.figsize": (8, 4.5), "figure.dpi": 100,
              "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})

def label_bars(ax):
    """Write the value on top of every bar."""
    for c in ax.containers:
        ax.bar_label(c, fmt="{:,.0f}", padding=3, fontsize=9)
    ax.margins(y=0.15)

pd.set_option("display.width", 160, "display.max_columns", 20)
os.makedirs("charts", exist_ok=True)
SHOW_CHARTS = False      # True = also show each chart
chart_no = 0

def show_chart():
    """Save the current chart in the 'charts' folder."""
    global chart_no
    chart_no += 1
    path = f"charts/figure_{chart_no:02d}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("Saved", path)
    if SHOW_CHARTS:
        plt.show()
    plt.close()

def display(*tables):
    """Print tables in the terminal."""
    for t in tables:
        print(t.to_string(), "\n")

# %% [markdown]
# ## 2. Load the data

# %%
price = pd.read_excel("Medibuddy_Insurance_Data_Price.xlsx")
personal = pd.read_excel("Medibuddy_insurance_data_personal_details.xlsx")
print("price:", price.shape, "| personal:", personal.shape)
display(price.head(3), personal.head(3))

# %% [markdown]
# ## 3. Data preprocessing
# Check missing values, duplicates, key uniqueness, categories and value ranges **before** merging.

# %%
for name, t in {"price": price, "personal": personal}.items():
    print(f"--- {name} ---")
    print("missing values:", int(t.isna().sum().sum()),
          "| duplicate rows:", int(t.duplicated().sum()),
          "| unique policy numbers:", t["Policy no."].nunique(), "of", len(t))

# Standardise column names and text so that ' Male' and 'male' can never become two categories
price = price.rename(columns={"Policy no.": "policy_no", "charges in INR": "charges"})
personal = personal.rename(columns={"Policy no.": "policy_no"})
for t in (price, personal):
    for col in t.columns:
        if not pd.api.types.is_numeric_dtype(t[col]):
            t[col] = t[col].str.strip()
for t, col in [(price, "sex"), (personal, "smoker"), (personal, "region")]:
    t[col] = t[col].str.lower()
    print(col, "->", sorted(t[col].unique()))
display(price.describe().round(2))

# %% [markdown]
# ## 4. Merge on policy number
# The two files list the policies in a **different order**. Pasting them side by side would attach one person's smoking status to another person's bill, so we join on the key.

# %%
print("Rows where both files have the same policy in the same position:",
      int((price["policy_no"] == personal["policy_no"]).sum()))

df = price.merge(personal, on="policy_no", how="outer", validate="one_to_one", indicator=True)
print(df["_merge"].value_counts().to_string())
df = df[df["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)
print("merged shape:", df.shape, "| missing:", int(df.isna().sum().sum()))
df.to_csv("medibuddy_merged.csv", index=False)
display(df.head())

# %%
# Records identical in everything except policy number
same = df[df.duplicated(df.columns.drop("policy_no"), keep=False)]
display(same)

# Outliers in charges (IQR rule)
q1, q3 = df["charges"].quantile([0.25, 0.75])
high = df[df["charges"] > q3 + 1.5 * (q3 - q1)]
print(f"High-charge outliers: {len(high)}, of which smokers: {(high['smoker'] == 'yes').sum()}")

# %% [markdown]
# **Decisions**
# - Nothing to fill: there are no missing values.
# - One pair of policies is identical in every field. The policy numbers differ, so both stay in the EDA, but one is removed before modelling so the same record cannot sit in both train and test.
# - High charges are **kept**. 136 of the 139 are smokers, so they are a real expensive group and not errors.

# %%
# Helper groups for the charts
df["bmi_group"] = pd.cut(df["bmi"], [0, 18.5, 25, 30, 100], right=False,
                         labels=["Underweight", "Normal", "Overweight", "Obese"])
df["age_group"] = pd.cut(df["age"], [17, 25, 35, 45, 55, 64],
                         labels=["18-25", "26-35", "36-45", "46-55", "56-64"])

# %% [markdown]
# ## 5. Exploratory data analysis

# ### Q2. What is the average amount spent per policy?

# %%
mean, median = df["charges"].mean(), df["charges"].median()
print(f"Total: INR {df['charges'].sum():,.0f} | mean: INR {mean:,.0f} | median: INR {median:,.0f}")
ax = sns.histplot(df["charges"], bins=40, color=BLUE)
ax.axvline(mean, color="black", ls="--"); ax.axvline(median, color="grey", ls=":")
ax.margins(y=0.2); top = ax.get_ylim()[1]
ax.text(mean + 600, top * 0.82, f"Mean {mean:,.0f}")
ax.text(median + 600, top * 0.92, f"Median {median:,.0f}", color="dimgrey")
ax.set(title="Chart 1. Most policies cost little; a few cost a lot", xlabel="Charges (INR)", ylabel="Policies")
show_chart()

# %% [markdown]
# **Insight:** Chart 1 shows how the policy charges are spread. The mean is INR 13,270
# but the median is INR 9,382. Most policies cost less than about INR 15,000, while a
# small number cost INR 35,000 to 50,000, and these pull the average up. The company
# should use both the mean and the median when planning costs, and find out who the
# high-cost customers are.

# ### Q1. Does gender matter?

# %%
ax = sns.boxplot(data=df, x="sex", y="charges", color=BLUE, width=0.45, fliersize=3, saturation=1)
ax.set(title="Chart 2. Typical charges are almost equal for men and women", xlabel="", ylabel="Charges (INR)")
show_chart()

m, f = df.loc[df.sex == "male", "charges"], df.loc[df.sex == "female", "charges"]
print(f"Mean   male {m.mean():,.0f} | female {f.mean():,.0f}")
print(f"Median male {m.median():,.0f} | female {f.median():,.0f}")
print(f"Welch t-test p = {stats.ttest_ind(m, f, equal_var=False).pvalue:.3f} | Mann-Whitney p = {stats.mannwhitneyu(m, f).pvalue:.3f}")
print("Smoker share:", df.groupby("sex")["smoker"].apply(lambda s: f"{(s == 'yes').mean():.1%}").to_dict())

# %%
ax = sns.barplot(data=df, x="smoker", y="charges", order=["no", "yes"], hue="sex", hue_order=["female", "male"], palette=[BLUE, "#00b894"], errorbar=None, saturation=1, gap=0.05)
label_bars(ax)
ax.set(title="Chart 3. Smoking separates charges; gender barely does", xlabel="Smoker", ylabel="Average charges (INR)")
show_chart()

# %% [markdown]
# **Insight:** On average, men cost about INR 1,387 more than women, but Chart 2 shows
# that their medians are nearly the same. Chart 3 explains the gap: 23.5% of men smoke
# against 17.4% of women, and smokers cost far more. Among non-smokers, women actually
# cost slightly more (INR 8,762 against INR 8,087). So the difference comes from smoking,
# not gender, and gender should not be a constraint for extending policies.

# ### Q3. Are separate policies needed by region?

# %%
order = df.groupby("region")["charges"].mean().sort_values(ascending=False).index
ax = sns.barplot(data=df, x="region", y="charges", order=order, color=BLUE, errorbar=None, saturation=1, width=0.6)
label_bars(ax)
ax.set(title="Chart 4. Southeast has the highest average charge", xlabel="", ylabel="Average charges (INR)")
show_chart()

groups = [g["charges"] for _, g in df.groupby("region")]
print(f"ANOVA p = {stats.f_oneway(*groups).pvalue:.3f} | Kruskal-Wallis p = {stats.kruskal(*groups).pvalue:.3f}")
display(df.groupby("region").agg(policies=("charges", "size"), mean=("charges", "mean"), median=("charges", "median"),
        avg_bmi=("bmi", "mean"), smoker_pct=("smoker", lambda s: (s == "yes").mean() * 100)).round(1))

# %%
share = df.groupby("region")["smoker"].apply(lambda s: (s == "yes").mean() * 100).loc[order]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].bar(share.index, share, color=ORANGE, width=0.6)
axes[0].bar_label(axes[0].containers[0], fmt="{:.0f}%", padding=3); axes[0].margins(y=0.15)
axes[0].set(title="Smokers (% of policies)", ylabel="%")
bmi = df.groupby("region")["bmi"].mean().loc[order]
axes[1].bar(bmi.index, bmi, color=BLUE, width=0.6)
axes[1].bar_label(axes[1].containers[0], fmt="{:.1f}", padding=3); axes[1].margins(y=0.15)
axes[1].set(title="Average BMI", ylabel="BMI")
fig.suptitle("Chart 5. Southeast also has the most smokers and the highest BMI", fontweight="bold")
plt.tight_layout(); show_chart()

# %% [markdown]
# **Insight:** Chart 4 shows that the Southeast has the highest average charge,
# INR 14,735 against INR 12,347 in the Southwest. Chart 5 explains why: the Southeast
# also has the most smokers (25%) and the highest average BMI (33.4), and both raise
# charges. The typical charges do not differ significantly between regions
# (Kruskal-Wallis p = 0.19). So instead of separate regional policies, the company
# should run wellness and quit-smoking campaigns in the Southeast.

# ### Q4. Does the number of dependents matter?

# %%
g = df.groupby("children")["charges"].agg(["size", "mean", "median"])
fig, ax = plt.subplots()
ax.bar([f"{i}\n(n={n})" for i, n in g["size"].items()], g["mean"], color=BLUE, width=0.6)
label_bars(ax)
ax.set(title="Chart 6. Charges rise slightly up to 3 children", xlabel="Children (number of policies)", ylabel="Average charges (INR)")
show_chart()
print("Correlation of children with charges:", round(df["children"].corr(df["charges"]), 3))

# %% [markdown]
# **Insight:** Chart 6 shows that charges rise slightly with the number of children,
# from INR 12,366 (0 children) to INR 15,355 (3 children). The link is weak, with a
# correlation of only 0.07. The 4- and 5-children groups are very small (25 and 18
# policies), so the drop at 5 children should not be trusted. Dependents should be
# used as a minor factor only.

# ### Q6. Does the company need to know smoking status?

# %%
ax = sns.boxplot(data=df, x="smoker", y="charges", hue="smoker", order=["no", "yes"], palette=SMOKER_COLORS, legend=False, width=0.45, fliersize=3, saturation=1)
ax.set(title="Chart 7. Smokers cost far more than non-smokers", xlabel="Smoker", ylabel="Charges (INR)")
show_chart()
s = df.groupby("smoker")["charges"].mean()
print(s.round(0).to_dict(), "| ratio:", round(s["yes"] / s["no"], 2))
print("Welch t-test p =", stats.ttest_ind(df.loc[df.smoker == "yes", "charges"], df.loc[df.smoker == "no", "charges"], equal_var=False).pvalue)

# %%
sm = df["smoker"].eq("yes")
pct = pd.Series({"Share of policies": sm.mean() * 100, "Share of total charges": df.loc[sm, "charges"].sum() / df["charges"].sum() * 100})
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(pct.index, pct, color=ORANGE, height=0.5); ax.bar_label(ax.containers[0], fmt="{:.1f}%", padding=4)
ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set(title="Chart 8. Smokers: one fifth of policies, half of the spend", xlabel="%")
show_chart()

# %% [markdown]
# **Insight:** Chart 7 shows that smokers cost INR 32,050 on average against INR 8,434
# for non-smokers, which is 3.8 times as much. Chart 8 shows that smokers are only
# 20.5% of policies but account for 49.5% of total charges, almost half. Smoking status
# is the most important fact for the company to collect, and it should be verified
# on every application.

# ### Q5. Does BMI help estimate the claim?

# %%
ax = sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", hue_order=["no", "yes"], palette=SMOKER_COLORS, s=28, alpha=0.75)
ax.axvline(30, color="grey", ls=":"); ax.text(30.3, 62500, "BMI 30", color="dimgrey")
ax.set(title="Chart 9. BMI matters mainly for smokers", xlabel="BMI", ylabel="Charges (INR)")
show_chart()
print("Correlation of BMI with charges:", {k: round(x["bmi"].corr(x["charges"]), 2) for k, x in df.groupby("smoker")},
      "| everyone:", round(df["bmi"].corr(df["charges"]), 2))

# %%
ax = sns.barplot(data=df, x="bmi_group", y="charges", hue="smoker", hue_order=["no", "yes"], palette=SMOKER_COLORS, errorbar=None, saturation=1, gap=0.05)
label_bars(ax)
ax.set(title="Chart 10. Charges jump for obese smokers", xlabel="", ylabel="Average charges (INR)")
show_chart()
display(pd.crosstab(df["bmi_group"], df["smoker"]))

# %% [markdown]
# **Insight:** On its own, BMI has a weak link with charges (correlation 0.20). Chart 9
# shows why: for smokers, charges jump once BMI passes 30, while non-smokers stay low at
# every BMI. The correlation is 0.81 for smokers but only 0.08 for non-smokers. Chart 10
# shows that obese smokers average INR 41,558, against INR 22,496 for overweight smokers.
# BMI is useful when read together with smoking, and obese smokers should be treated
# as the highest-risk group.

# ### Q7. Does age matter?

# %%
ax = sns.scatterplot(data=df, x="age", y="charges", hue="smoker", hue_order=["no", "yes"], palette=SMOKER_COLORS, s=28, alpha=0.75)
ax.set(title="Chart 11. Charges rise steadily with age", xlabel="Age", ylabel="Charges (INR)")
show_chart()
print("Correlation of age with charges:", round(df["age"].corr(df["charges"]), 2),
      "| non-smokers only:", round(df[~sm]["age"].corr(df[~sm]["charges"]), 2))

# %%
ax = sns.barplot(data=df, x="age_group", y="charges", color=BLUE, errorbar=None, saturation=1, width=0.6)
label_bars(ax)
ax.set(title="Chart 12. The 56-64 group costs twice as much as 18-25", xlabel="Age group", ylabel="Average charges (INR)")
show_chart()

# %% [markdown]
# **Insight:** Chart 11 shows that charges rise steadily with age for both smokers and
# non-smokers. Chart 12 gives the numbers: the average climbs from INR 9,087 (18-25)
# to INR 18,796 (56-64), about twice as much. Every age from 18 to 64 is covered, so
# age is a pricing factor, not a barrier. The company should use age bands in pricing.
# The data says nothing about people below 18 or above 64.

# ### Q8. Can discounts be given after checking BMI?

# %%
heat = df[~sm].pivot_table(index="bmi_group", columns="age_group", values="charges", observed=True)
count = df[~sm].pivot_table(index="bmi_group", columns="age_group", values="charges", aggfunc="size", observed=True)
ax = sns.heatmap(heat, annot=heat.round(0).map("{:,.0f}".format), fmt="", cmap="Blues", cbar_kws={"label": "Average charges (INR)"})
ax.set(title="Chart 13. Non-smokers: cost follows age far more than BMI", xlabel="Age group", ylabel="")
ax.tick_params(axis="y", rotation=0)
show_chart()
print("Policies behind each cell:"); display(count)

# %% [markdown]
# **Insight:** A discount based on BMI alone is weakly supported. Chart 10 shows that a
# normal-weight smoker (INR 19,942) costs more than twice an obese non-smoker
# (INR 8,843), so smoking matters far more than BMI. Chart 13 shows that for
# non-smokers, cost follows age much more than BMI. The company should offer the
# discount to non-smokers first, with BMI below 30 as an extra wellness reward.
# We have no premium data, so the size of the discount cannot be calculated here.

# ### Correlation summary

# %%
num = df.assign(smoker=sm.astype(int), sex_male=(df["sex"] == "male").astype(int))[["age", "bmi", "children", "sex_male", "smoker", "charges"]]
ax = sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
ax.set_title("Chart 14. Smoking has the strongest link with charges")
show_chart()

# %% [markdown]
# **Note:** Chart 14 shows the correlation between every pair of columns. Smoking has
# the strongest link with charges (0.79), then age (0.30) and BMI (0.20). Children and
# sex are close to 0. BMI looks weak here only because its effect depends on smoking:
# for smokers alone, the correlation is 0.81 (Chart 9).

# %% [markdown]
# ## 6. Feature encoding and feature engineering
# - `sex` and `smoker` have two values each, so they become 0/1.
# - `region` has four values with no order, so it is one-hot encoded (first level dropped).
# - Charts 9 and 10 showed that BMI and smoking work **together**, so we add `obese`, `smoker_bmi` and `smoker_obese`.
# - Chart 12 shows bigger steps at older ages, so `age_squared` lets a linear model follow a slight curve.
# - `policy_no` is only an ID and is dropped.

# %%
BASE = ["age", "sex", "bmi", "children", "smoker", "region_northwest", "region_southeast", "region_southwest"]
ENGINEERED = BASE + ["age_squared", "obese", "smoker_bmi", "smoker_obese"]

def make_features(data):
    """Turn raw customer details into the model's input columns (also works for one new customer)."""
    X = data[["age", "bmi", "children"]].copy()
    X["sex"] = (data["sex"] == "male").astype(int)
    X["smoker"] = (data["smoker"] == "yes").astype(int)
    for r in ["northwest", "southeast", "southwest"]:      # northeast is the reference level
        X[f"region_{r}"] = (data["region"] == r).astype(int)
    X["age_squared"] = X["age"] ** 2
    X["obese"] = (X["bmi"] >= 30).astype(int)              # standard BMI cut-off for obesity
    X["smoker_bmi"] = X["smoker"] * X["bmi"]
    X["smoker_obese"] = X["smoker"] * X["obese"]
    return X[ENGINEERED]

raw = df[["age", "sex", "bmi", "children", "smoker", "region", "charges"]].drop_duplicates()
X, y = make_features(raw), raw["charges"]
print("Modelling rows:", len(X), "| features:", X.shape[1])
display(X.head(3))

# %% [markdown]
# ## 7. Train/test split and baseline models
# 80% train, 20% test. `stratify` keeps the same smoker share in both parts. The **test set is not used for choosing anything**; model choices use 5-fold cross-validation on the training set.
#
# **No data leakage:** the encoding above is fixed row by row (0/1 and one-hot), so it learns nothing from the data. The only fitted step, `StandardScaler` for Ridge, sits inside a pipeline, so it is fitted on the training folds only. The repeated record was removed before the split.
#
# **Simple baseline:** a model that always predicts the average charge shows how much the real models add.

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=X["smoker"])
cv = KFold(n_splits=5, shuffle=True, random_state=42)

def cv_scores(model, cols):
    rmse = -cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="neg_root_mean_squared_error").mean()
    r2 = cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="r2").mean()
    return {"CV R2": r2, "CV RMSE": rmse, "Train R2": model.fit(X_train[cols], y_train).score(X_train[cols], y_train)}

baseline = {
    "Mean baseline (always predicts the average)": (DummyRegressor(strategy="mean"), BASE),
    "Linear Regression (original features)": (LinearRegression(), BASE),
    "Linear Regression": (LinearRegression(), ENGINEERED),
    "Decision Tree": (DecisionTreeRegressor(random_state=42), ENGINEERED),
    "Random Forest": (RandomForestRegressor(random_state=42), ENGINEERED),
    "XGBoost": (XGBRegressor(random_state=42), ENGINEERED),
}
base_table = pd.DataFrame({name: cv_scores(m, cols) for name, (m, cols) in baseline.items()}).T
display(base_table.round(3))

# %% [markdown]
# **Reading the table:** the mean baseline has a CV R² of about 0 and an error of about INR 12,000, so every real model adds a lot. An untuned tree scores almost 1.0 on training data and much lower in cross-validation. That gap is **overfitting**, and it is what tuning should fix. Linear Regression improves sharply once the smoking and BMI features are added.
# ## 8. Hyperparameter tuning (GridSearchCV, 5-fold)
# Plain Linear Regression has nothing to tune, so we tune **Ridge**, which is linear regression with a penalty strength `alpha`. This step takes about a minute.

# %%
grids = {
    "Ridge (tuned linear)": (make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [0.01, 0.1, 1, 3, 10, 30, 100]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=42),
        {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [1, 5, 10, 20], "min_samples_split": [2, 10, 20]}),
    "Random Forest": (RandomForestRegressor(random_state=42),
        {"n_estimators": [200], "max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 5, 10], "max_features": [0.5, 0.8, 1.0]}),
    "XGBoost": (XGBRegressor(random_state=42),
        {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.05, 0.1],
         "subsample": [0.7, 1.0], "min_child_weight": [1, 10]}),
}
tuned, rows = {}, {}
for name, (model, grid) in grids.items():
    gs = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_train, y_train)
    tuned[name] = gs.best_estimator_
    rows[name] = cv_scores(gs.best_estimator_, ENGINEERED)
    print(f"{name}: {gs.best_params_}")
tuned_table = pd.DataFrame(rows).T.sort_values("CV RMSE")
display(tuned_table.round(3))

# %%
before = base_table.drop(["Mean baseline (always predicts the average)", "Linear Regression (original features)"]).rename(index={"Linear Regression": "Ridge (tuned linear)"})["CV RMSE"]
comp = pd.DataFrame({"Before tuning": before, "After tuning": tuned_table["CV RMSE"]}).loc[tuned_table.index]
ax = comp.plot.bar(color=["#b8b8b8", BLUE], rot=0, width=0.7, figsize=(9, 4.5))
label_bars(ax); ax.legend(frameon=False, loc="upper left", ncol=2); ax.margins(y=0.25)
ax.set(title="Chart 15. Tuning cuts the error of all three tree models", ylabel="Cross-validated RMSE (INR), lower is better")
show_chart()

# %% [markdown]
# **Note:** Chart 15 compares the cross-validated error (RMSE) before and after tuning.
# Lower is better. Tuning cut the error of all three tree models, most of all the
# Decision Tree (6,950 to 4,923), because it stopped them overfitting. Ridge did not
# change, as it was not overfitting. Ridge has the lowest error, so it is the final
# model, though XGBoost and Random Forest are close behind.

# ## 9. Final evaluation on the test set
# The final model is the one with the **lowest cross-validated RMSE**. Only now do we look at the test set.

# %%
final_name = tuned_table.index[0]
final_model = tuned[final_name]
print("Selected by cross-validation:", final_name)

def test_scores(model):
    p = model.predict(X_test)
    return {"Test R2": r2_score(y_test, p), "Test RMSE": mean_squared_error(y_test, p) ** 0.5, "Test MAE": mean_absolute_error(y_test, p)}

test_table = pd.DataFrame({n: test_scores(m) for n, m in tuned.items()}).T.loc[tuned_table.index]
display(tuned_table.join(test_table).round(3))

# %%
pred = final_model.predict(X_test)
smoker_label = X_test["smoker"].map({0: "no", 1: "yes"}).rename("smoker")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.scatterplot(x=y_test, y=pred, hue=smoker_label, hue_order=["no", "yes"], palette=SMOKER_COLORS, s=28, alpha=0.75, ax=axes[0])
axes[0].plot([0, 65000], [0, 65000], color="black", ls="--", lw=1)
axes[0].set(title="Chart 16. Actual vs predicted", xlabel="Actual charges (INR)", ylabel="Predicted charges (INR)")
sns.scatterplot(x=pred, y=y_test - pred, hue=smoker_label, hue_order=["no", "yes"], palette=SMOKER_COLORS, s=28, alpha=0.75, legend=False, ax=axes[1])
axes[1].axhline(0, color="black", ls="--", lw=1)
axes[1].set(title="Chart 17. Residuals (actual minus predicted)", xlabel="Predicted charges (INR)", ylabel="Error (INR)")
plt.tight_layout(); show_chart()

err = pd.DataFrame({"smoker": smoker_label, "abs_error": (y_test - pred).abs(), "actual": y_test})
display(err.groupby("smoker").agg(policies=("actual", "size"), mean_actual=("actual", "mean"), MAE=("abs_error", "mean"), median_error=("abs_error", "median")).round(0))

# %% [markdown]
# **Note:** In Chart 16, a dot on the dashed line is a perfect prediction, and most
# dots sit close to it. The typical error (MAE) is INR 2,003. Chart 17 shows the
# errors: a few policies, mostly non-smokers, cost far more than predicted. Their
# details look ordinary, so the cause is probably something missing from our data,
# such as medical history or claim type.
#
# **Which score to quote?** The test R² is higher than the cross-validated R² because this particular test split is an easier one. The next block repeats the split 20 times to show the normal range.

# %%
scores = []
for seed in range(20):
    a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=X["smoker"])
    scores.append(clone(final_model).fit(a, ya).score(b, yb))
print(f"R2 over 20 different splits: mean {np.mean(scores):.3f}, lowest {min(scores):.3f}, highest {max(scores):.3f}")

# %% [markdown]
# **Honest headline:** quote the cross-validated R² as the expected performance, and the test R² as the result on this split.

# %%
# Shuffle one RAW customer detail at a time and measure how much the error grows
raw_cols = ["age", "sex", "bmi", "children", "smoker", "region"]
raw_test = raw.loc[X_test.index, raw_cols]
base_rmse = mean_squared_error(y_test, pred) ** 0.5
rng = np.random.default_rng(42)
imp = {}
for col in raw_cols:
    runs = []
    for _ in range(30):
        shuffled = raw_test.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        runs.append(mean_squared_error(y_test, final_model.predict(make_features(shuffled))) ** 0.5 - base_rmse)
    imp[col] = np.mean(runs)
imp = pd.Series(imp).round(0).add(0.0).sort_values()
ax = imp.plot.barh(color=BLUE, width=0.6)
ax.bar_label(ax.containers[0], fmt="{:,.0f}", padding=4); ax.margins(x=0.15)
ax.set(title="Chart 18. Smoking matters most, then BMI and age", xlabel="Increase in RMSE when the column is shuffled (INR)")
show_chart()

# %% [markdown]
# **Note:** Chart 18 shows which customer details the model relies on. Shuffling
# smoking status raises the error by INR 11,736, more than any other column. BMI
# (3,965) and age (3,038) come next, while children, region and sex make almost no
# difference. This matches the EDA findings.

# %% [markdown]
# ## 10. Save the model and predict for a new customer

# %%
joblib.dump(final_model, "medibuddy_model.joblib")

def predict_charge(age, sex, bmi, children, smoker, region):
    row = pd.DataFrame([dict(age=age, sex=sex, bmi=bmi, children=children, smoker=smoker, region=region)])
    return float(final_model.predict(make_features(row))[0])

print(f"40-year-old man, BMI 32, 2 children, smoker    : INR {predict_charge(40, 'male', 32, 2, 'yes', 'southeast'):,.0f}")
print(f"Same person as a non-smoker                    : INR {predict_charge(40, 'male', 32, 2, 'no', 'southeast'):,.0f}")

# %% [markdown]
# ## 11. Recommendations
# 1. Record and verify smoking status on every application, as smokers are 20% of
#    policies but about half of total charges.
# 2. Treat obese smokers as the priority risk group, and offer them quit-smoking and
#    weight programmes first.
# 3. Give non-smokers a healthy-lifestyle discount, with BMI below 30 as an extra
#    reward. Do not give a discount on BMI alone.
# 4. Use age bands in pricing, but do not use gender or region as eligibility rules.
# 5. Use the model as a first estimate, and send high predicted charges to a person
#    for review.
#
# ## 12. Limitations
# - Trends cannot be studied, as the file has only one snapshot of 1,338 policies
#   with no dates.
# - There is no premium, medical history, claim type or policy type, so profit and
#   the right discount size cannot be calculated.
# - The results show association, so they do not prove that changing one factor will
#   change a person's charges by that amount.
# - The model is less reliable for large unexpected claims, and it is untested on
#   ages outside 18 to 64.
# - After deployment, predictions should be compared with actual charges regularly,
#   and the model should be retrained when the error grows.
# Project: Student Performance Analysis
**Student:** Alshaykhah Alfaqir

**Course:** Programming for Data Science 

This notebook investigates the association between weekly study time and final grade among Portuguese secondary school students.

## 1. Dataset and Research Question


### 1.1 Dataset source

- **Description of the full dataset:** The original dataset has 649 student records and 33 columns from the Portuguese language course in two secondary schools. Each row is one student. The columns cover the school, student background (such as age, sex and family), study habits (such as study time and past failures), school attendance (absences), free-time and social habits, and three grades: G1 (first period), G2 (second period) and G3 (final grade).
- **Columns used in this project (6):** `G3` (final grade), `studytime` (weekly study time), `school`, `failures` (past class failures), `absences` and `higher` (wants higher education). The other 27 columns are not used because they are not needed for the research question.
  
- **Source:** UCI Machine Learning Repository: *Student Performance* (Portuguese course).
- **File:** `student-por.csv`
- **Link:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Context:** Data from two Portuguese secondary schools (Gabriel Pereira and Mousinho da Silveira), 2005-2006 school year.

### 1.2 Research question
> **Among Portuguese secondary school students, what is the association between weekly study time (`studytime`) and final grade (`G3`), and is this association also found within groups defined by school (`school`), prior failures (`failures`), absences (`absences`), and aspiration for higher education (`higher`)?**

### 1.3 Scope
- **Design:** descriptive and correlational (no causal claims).
- **Variables used:** 6 columns (studytime, G3, school, failures, absences, higher).

### 1.4 Data dictionary (columns used)

| Column | Type | Range / Values | Description |
|---|---|---|---|
| `G3` | Numeric | 0–20 | Final grade **(the outcome)** |
| `studytime` | Ordinal | 1 (<2h), 2 (2–5h), 3 (5–10h), 4 (>10h) | Weekly study time |
| `school` | Categorical | `GP`, `MS` | Gabriel Pereira / Mousinho da Silveira |
| `failures` | Ordinal | 0–3 (3 = "3 or more") | Number of past class failures |
| `absences` | Numeric | 0–32 | Number of school absences |
| `higher` | Categorical | `yes`, `no` | Wants to take higher education |

**System:** Python 3 in Jupyter Notebook, with NumPy, Pandas, Matplotlib and SciPy (spearmanr, pearsonr, skew). 

**Steps:**
1. Loaded the CSV and kept the original unchanged in `original`. All changes were made on a copy, `df`.
2. Inspected the data: shape, data types, missing values, duplicates and outliers (IQR rule).
3. Prepared the data: kept the 6 columns needed for the research question and created 4 new columns (failures_group, G3_pass, high_absentee, studytime_label).
4. Calculated descriptive statistics for G3 overall and by school, failures, higher education and study time.
5. Compared groups and calculated Spearman correlations between study time and G3, and within each subgroup.
6. Made 5 figures: boxplots, histogram, scatter plot, grouped bars and a correlation heatmap.
7. Wrote 3 findings, the limitations and a recommendation. The data is observational, so no causal claims are made.

## Imports and data loading


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr, skew

# Show all columns and a wider output 
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
```

## 2. Load and inspect


```python
# Load the semicolon-separated file
original = pd.read_csv("student-por.csv", sep=";")

print("Dataset loaded:", original.shape)
original.head()
```

    Dataset loaded: (649, 33)
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>school</th>
      <th>sex</th>
      <th>age</th>
      <th>address</th>
      <th>famsize</th>
      <th>Pstatus</th>
      <th>Medu</th>
      <th>Fedu</th>
      <th>Mjob</th>
      <th>Fjob</th>
      <th>reason</th>
      <th>guardian</th>
      <th>traveltime</th>
      <th>studytime</th>
      <th>failures</th>
      <th>schoolsup</th>
      <th>famsup</th>
      <th>paid</th>
      <th>activities</th>
      <th>nursery</th>
      <th>higher</th>
      <th>internet</th>
      <th>romantic</th>
      <th>famrel</th>
      <th>freetime</th>
      <th>goout</th>
      <th>Dalc</th>
      <th>Walc</th>
      <th>health</th>
      <th>absences</th>
      <th>G1</th>
      <th>G2</th>
      <th>G3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>GP</td>
      <td>F</td>
      <td>18</td>
      <td>U</td>
      <td>GT3</td>
      <td>A</td>
      <td>4</td>
      <td>4</td>
      <td>at_home</td>
      <td>teacher</td>
      <td>course</td>
      <td>mother</td>
      <td>2</td>
      <td>2</td>
      <td>0</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>4</td>
      <td>3</td>
      <td>4</td>
      <td>1</td>
      <td>1</td>
      <td>3</td>
      <td>4</td>
      <td>0</td>
      <td>11</td>
      <td>11</td>
    </tr>
    <tr>
      <th>1</th>
      <td>GP</td>
      <td>F</td>
      <td>17</td>
      <td>U</td>
      <td>GT3</td>
      <td>T</td>
      <td>1</td>
      <td>1</td>
      <td>at_home</td>
      <td>other</td>
      <td>course</td>
      <td>father</td>
      <td>1</td>
      <td>2</td>
      <td>0</td>
      <td>no</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>no</td>
      <td>5</td>
      <td>3</td>
      <td>3</td>
      <td>1</td>
      <td>1</td>
      <td>3</td>
      <td>2</td>
      <td>9</td>
      <td>11</td>
      <td>11</td>
    </tr>
    <tr>
      <th>2</th>
      <td>GP</td>
      <td>F</td>
      <td>15</td>
      <td>U</td>
      <td>LE3</td>
      <td>T</td>
      <td>1</td>
      <td>1</td>
      <td>at_home</td>
      <td>other</td>
      <td>other</td>
      <td>mother</td>
      <td>1</td>
      <td>2</td>
      <td>0</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
      <td>no</td>
      <td>4</td>
      <td>3</td>
      <td>2</td>
      <td>2</td>
      <td>3</td>
      <td>3</td>
      <td>6</td>
      <td>12</td>
      <td>13</td>
      <td>12</td>
    </tr>
    <tr>
      <th>3</th>
      <td>GP</td>
      <td>F</td>
      <td>15</td>
      <td>U</td>
      <td>GT3</td>
      <td>T</td>
      <td>4</td>
      <td>2</td>
      <td>health</td>
      <td>services</td>
      <td>home</td>
      <td>mother</td>
      <td>1</td>
      <td>3</td>
      <td>0</td>
      <td>no</td>
      <td>yes</td>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
      <td>yes</td>
      <td>3</td>
      <td>2</td>
      <td>2</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>0</td>
      <td>14</td>
      <td>14</td>
      <td>14</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GP</td>
      <td>F</td>
      <td>16</td>
      <td>U</td>
      <td>GT3</td>
      <td>T</td>
      <td>3</td>
      <td>3</td>
      <td>other</td>
      <td>other</td>
      <td>home</td>
      <td>father</td>
      <td>1</td>
      <td>2</td>
      <td>0</td>
      <td>no</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>yes</td>
      <td>yes</td>
      <td>no</td>
      <td>no</td>
      <td>4</td>
      <td>3</td>
      <td>2</td>
      <td>1</td>
      <td>2</td>
      <td>5</td>
      <td>0</td>
      <td>11</td>
      <td>13</td>
      <td>13</td>
    </tr>
  </tbody>
</table>
</div>



### 2.1 Structural inspection
I examine the shape, column names, and data types of the full dataset, then narrow down to the six analysis columns.


```python
# Shape, column names, data types and a preview of the analysis columns

# Full dataset structure
print("Shape:", original.shape)

print("\nColumn names:")
print(original.columns.tolist())

print("\nData types:")
print(original.dtypes)

# Preview the columns I will use
cols_used = ["G3", "studytime", "school", "failures", "absences", "higher"]
print("\nFirst 5 rows (analysis columns only):")
print(original[cols_used].head())
```

    Shape: (649, 33)
    
    Column names:
    ['school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2', 'G3']
    
    Data types:
    school        object
    sex           object
    age            int64
    address       object
    famsize       object
    Pstatus       object
    Medu           int64
    Fedu           int64
    Mjob          object
    Fjob          object
    reason        object
    guardian      object
    traveltime     int64
    studytime      int64
    failures       int64
    schoolsup     object
    famsup        object
    paid          object
    activities    object
    nursery       object
    higher        object
    internet      object
    romantic      object
    famrel         int64
    freetime       int64
    goout          int64
    Dalc           int64
    Walc           int64
    health         int64
    absences       int64
    G1             int64
    G2             int64
    G3             int64
    dtype: object
    
    First 5 rows (analysis columns only):
       G3  studytime school  failures  absences higher
    0  11          2     GP         0         4    yes
    1  11          2     GP         0         2    yes
    2  12          2     GP         0         6    yes
    3  14          3     GP         0         0    yes
    4  13          2     GP         0         0    yes
    

### 2.2 Check quality


```python
#Summary statistics, missing values, duplicates and value counts.

print("Summary statistics:")
print(original[cols_used].describe(include="all"))

print("\nMissing values per used column:")
print(original[cols_used].isna().sum())

print("\nDuplicated rows (full dataset):", original.duplicated().sum())

print("\nValue counts for categorical/ordinal columns:")
for col in ["school", "higher", "studytime", "failures"]:
    print(f"\n\t {col} ")
    print(original[col].value_counts().sort_index())
```

    Summary statistics:
                    G3   studytime school    failures    absences higher
    count   649.000000  649.000000    649  649.000000  649.000000    649
    unique         NaN         NaN      2         NaN         NaN      2
    top            NaN         NaN     GP         NaN         NaN    yes
    freq           NaN         NaN    423         NaN         NaN    580
    mean     11.906009    1.930663    NaN    0.221880    3.659476    NaN
    std       3.230656    0.829510    NaN    0.593235    4.640759    NaN
    min       0.000000    1.000000    NaN    0.000000    0.000000    NaN
    25%      10.000000    1.000000    NaN    0.000000    0.000000    NaN
    50%      12.000000    2.000000    NaN    0.000000    2.000000    NaN
    75%      14.000000    2.000000    NaN    0.000000    6.000000    NaN
    max      19.000000    4.000000    NaN    3.000000   32.000000    NaN
    
    Missing values per used column:
    G3           0
    studytime    0
    school       0
    failures     0
    absences     0
    higher       0
    dtype: int64
    
    Duplicated rows (full dataset): 0
    
    Value counts for categorical/ordinal columns:
    
    	 school 
    school
    GP    423
    MS    226
    Name: count, dtype: int64
    
    	 higher 
    higher
    no      69
    yes    580
    Name: count, dtype: int64
    
    	 studytime 
    studytime
    1    212
    2    305
    3     97
    4     35
    Name: count, dtype: int64
    
    	 failures 
    failures
    0    549
    1     70
    2     16
    3     14
    Name: count, dtype: int64
    


```python
# chick Invalid Values
print(original['G3'].between(0, 20).all())
print(original['studytime'].isin([1,2,3,4]).all())
print(original['school'].isin(['GP','MS']).all())
print(original['failures'].between(0,4).all())
print((original['absences'] >= 0).all())
print(original['higher'].isin(['yes','no']).all())
```

    True
    True
    True
    True
    True
    True
    

### 2.3 Justification: data preparation decisions

- **Missing values:** No missing values were found in the six selected variables (G3, studytime, school, failures, absences, and higher).
- **Duplicates:** No duplicate rows were detected in the dataset.
- **Validity checks:** All values were within their documented ranges and categories. G3 values ranged from 0 to 19 (within the expected 0-20 scale), studytime from 1 to 4, failures from 0 to 3, absences from 0 to 32, school contained only GP and MS, and higher contained only yes/no values.
- **Decision:** Since the dataset contained no missing values, duplicate records, or invalid values, no rows were removed and no values were modified. so no imputation or additional data cleaning was required.


### 2.4 Outlier detection (IQR)


```python
# Outlier detection: IQR rule

def iqr_report(series, name):
    """Report Tukey's fences and count outliers for one column."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    # Boolean mask of values outside the fences
    mask = (series < lower) | (series > upper)
    print(f"\t{name} ")
    print(f"  Q1={q1} | Q3={q3} | IQR={iqr}")
    print(f"  Fences: [{lower:.2f}, {upper:.2f}]")
    print(f"  Outliers: {mask.sum()} ({mask.sum()/len(series)*100:.2f}%)")
    if mask.sum() > 0:
        print(f"  Values: {sorted(series[mask].unique().tolist())}")
    print()

for col in ["G3", "absences"]:
    iqr_report(original[col], col)
```

    	G3 
      Q1=10.0 | Q3=14.0 | IQR=4.0
      Fences: [4.00, 20.00]
      Outliers: 16 (2.47%)
      Values: [0, 1]
    
    	absences 
      Q1=0.0 | Q3=6.0 | IQR=6.0
      Fences: [-9.00, 15.00]
      Outliers: 21 (3.24%)
      Values: [16, 18, 21, 22, 24, 26, 30, 32]
    
    


```python
print("G3 == 0:", (original["G3"] == 0).sum())
```

    G3 == 0: 15
    

**Results and decision**

I apply the IQR rule (Tukey's fences: Q1 - 1.5·IQR, Q3 + 1.5·IQR) to G3 and absences, the two numeric columns.

**Interpretation:**
- **G3:** 16 outliers, all with final grades of 0 or 1 (15 of them are 0). These are inside the valid grading range, and the dataset documentation does not say what a 0 means, so I treat them as valid records and keep them.
- **absences:** 21 students had 16 to 32 absences. These are real long absences.

**Decision: keep all outliers.** They are real outcomes, not measurement errors, and removing them would hide the lowest-performing students.

### 2.5 Feature engineering


```python
# Working copy: select columns, then engineer features
# `original` is never touched; all changes happen on `df`.

# Step 1: keep only the 6 columns used in the research question
df = original[cols_used].copy()

# Step 2: derived variable 1, failures_group (ordinal -> binary)
df["failures_group"] = np.where(df["failures"] == 0, "No failures", "1+ failures")

# Step 3: derived variable 2, G3_pass (numeric -> binary, 10/20 threshold)
df["G3_pass"] = (df["G3"] >= 10).astype(int)

# Step 4: derived variable 3, high_absentee (numeric -> binary, IQR fence = 15)
df["high_absentee"] = (df["absences"] > 15).astype(int)

# Step 5: label for visualization only
studytime_labels = {1: "<2h", 2: "2-5h", 3: "5-10h", 4: ">10h"}
df["studytime_label"] = df["studytime"].map(studytime_labels)

# Verification
print("original columns:", len(original.columns), "  (unchanged, 33)")
print("df columns:", len(df.columns), "  (6 selected + 4 derived)")
print("df columns list:", df.columns.tolist())
print()
print("G3_pass distribution:")
print(df["G3_pass"].value_counts().rename({0: "Fail (<10)", 1: "Pass (>=10)"}))
print()
print("high_absentee distribution:")
print(df["high_absentee"].value_counts().rename({0: "Regular", 1: "Chronic (>15)"}))
df.head()
```

    original columns: 33   (unchanged, 33)
    df columns: 10   (6 selected + 4 derived)
    df columns list: ['G3', 'studytime', 'school', 'failures', 'absences', 'higher', 'failures_group', 'G3_pass', 'high_absentee', 'studytime_label']
    
    G3_pass distribution:
    G3_pass
    Pass (>=10)    549
    Fail (<10)     100
    Name: count, dtype: int64
    
    high_absentee distribution:
    high_absentee
    Regular          628
    Chronic (>15)     21
    Name: count, dtype: int64
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>G3</th>
      <th>studytime</th>
      <th>school</th>
      <th>failures</th>
      <th>absences</th>
      <th>higher</th>
      <th>failures_group</th>
      <th>G3_pass</th>
      <th>high_absentee</th>
      <th>studytime_label</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>11</td>
      <td>2</td>
      <td>GP</td>
      <td>0</td>
      <td>4</td>
      <td>yes</td>
      <td>No failures</td>
      <td>1</td>
      <td>0</td>
      <td>2-5h</td>
    </tr>
    <tr>
      <th>1</th>
      <td>11</td>
      <td>2</td>
      <td>GP</td>
      <td>0</td>
      <td>2</td>
      <td>yes</td>
      <td>No failures</td>
      <td>1</td>
      <td>0</td>
      <td>2-5h</td>
    </tr>
    <tr>
      <th>2</th>
      <td>12</td>
      <td>2</td>
      <td>GP</td>
      <td>0</td>
      <td>6</td>
      <td>yes</td>
      <td>No failures</td>
      <td>1</td>
      <td>0</td>
      <td>2-5h</td>
    </tr>
    <tr>
      <th>3</th>
      <td>14</td>
      <td>3</td>
      <td>GP</td>
      <td>0</td>
      <td>0</td>
      <td>yes</td>
      <td>No failures</td>
      <td>1</td>
      <td>0</td>
      <td>5-10h</td>
    </tr>
    <tr>
      <th>4</th>
      <td>13</td>
      <td>2</td>
      <td>GP</td>
      <td>0</td>
      <td>0</td>
      <td>yes</td>
      <td>No failures</td>
      <td>1</td>
      <td>0</td>
      <td>2-5h</td>
    </tr>
  </tbody>
</table>
</div>




```python
print("Derived only in df:",
      [c for c in df.columns if c not in original.columns])
```

    Derived only in df: ['failures_group', 'G3_pass', 'high_absentee', 'studytime_label']
    

**Changes made and why:**

The original DataFrame `original` (33 columns) is preserved **untouched** throughout the notebook. All processing happens on a separate working copy `df`.

**Building the working copy in two steps:**

**Step 1: Column selection.** Only the 6 columns relevant to the research question are kept: `G3`, `studytime`, `school`, `failures`, `absences`, `higher`.

**Step 2: Feature engineering.** Four new columns are derived from the selected columns using NumPy/Pandas:

| # | Variable | Formula | Justification |
|---|---|---|---|
| 1 | `failures_group` | `np.where(df["failures"] == 0,"No failures", "1+ failures")` | Collapses the ordinal `failures` into two comparable groups for clear group comparisons (Figure 1 in Section 4.1). |
| 2 | `G3_pass` | `(G3 >= 10).astype(int)` | **10/20 is the official Portuguese pass threshold.** Enables pass-rate analysis, which is more interpretable than averages alone. |
| 3 | `high_absentee` | `(absences > 15).astype(int)` | **15 is the IQR upper fence** computed in Section 2.4. Identifies chronic absenteeism as a distinct group. |
| 4 | `studytime_label` | `studytime.map({1:"<2h", ...})` | Readable labels for tables and figures. |

**Why these choices?**

- **Column selection first** focuses the analysis on the exact variables in the research question and keeps the code readable.
- Two of the three analytical derived variables (`G3_pass`, `high_absentee`) are grounded in an external or statistical threshold. `failures_group` simply separates students with and without any past failure. All three enable binary group comparisons (pass/fail, chronic/regular, failures/no failures) that complement the mean-based analysis.
- **`studytime_label`** gives readable names to the study-time categories in the tables and figures; it adds no new information.
- Any variable not needed here remains fully accessible in `original` if required.

## 3. Analysis

### 3.1 Descriptive statistics (mean, median, std, min, max, skewness)


```python
# Descriptive statistics for G3 + skewness

def describe_g3(series):
    """Return summary statistics plus skewness in one Series."""
    return pd.Series({
        "count":  series.count(),
        "mean":   round(series.mean(), 2),
        "median": series.median(),
        "std":    round(series.std(), 2),
        "min":    series.min(),
        "max":    series.max(),
        "skew":   round(skew(series), 3)
    })

print("Overall G3")
display(describe_g3(df["G3"]).to_frame("Value"))

print("G3 by school")
school_stats = df.groupby("school")["G3"].apply(describe_g3).unstack().round(2)
display(school_stats)

print("G3 by failures_group")
fail_stats = df.groupby("failures_group")["G3"].apply(describe_g3).unstack().round(2)
display(fail_stats)

print("G3 by higher")
higher_stats = df.groupby("higher")["G3"].apply(describe_g3).unstack().round(2)
display(higher_stats)

print("G3 by studytime category")
studytime_stats = df.groupby("studytime_label")["G3"].apply(describe_g3).unstack().round(2).loc[["<2h", "2-5h", "5-10h", ">10h"]]

display(studytime_stats)

print("Skewness of numeric analysis columns")
skew_df = pd.DataFrame({
    "Skewness": [round(skew(df[col]), 3)
                 for col in ["G3", "absences", "studytime", "failures"]]
}, index=["G3", "absences", "studytime", "failures"])
display(skew_df)

rates_df = pd.DataFrame({
    "Metric": ["Pass Rate", "Chronic Absenteeism"],
    "Percentage (%)": [
        round(df["G3_pass"].mean()*100, 1),
        round(df["high_absentee"].mean()*100, 1)
    ]
})
print("Pass rate & chronic absenteeism")
display(rates_df)

print("Pass rate by failures_group (%)")
pass_rate_failures = (
    df.groupby("failures_group")["G3_pass"]
      .mean()
      .mul(100)
      .round(1)
      .to_frame("Pass Rate (%)")
)
display(pass_rate_failures)

# Chronic absenteeism by failures_group: rate + raw counts 
print("Chronic absenteeism by failures_group")
abs_summary = pd.DataFrame({
    "students": df.groupby("failures_group")["high_absentee"].count(),
    "Chronic absent (count)": df.groupby("failures_group")["high_absentee"].sum(),
    "Chronic absenteeism rate (%)":
        df.groupby("failures_group")["high_absentee"].mean().mul(100).round(1)
})
display(abs_summary)
```

    Overall G3
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>649.000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>11.910</td>
    </tr>
    <tr>
      <th>median</th>
      <td>12.000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>3.230</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>19.000</td>
    </tr>
    <tr>
      <th>skew</th>
      <td>-0.911</td>
    </tr>
  </tbody>
</table>
</div>


    G3 by school
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>median</th>
      <th>std</th>
      <th>min</th>
      <th>max</th>
      <th>skew</th>
    </tr>
    <tr>
      <th>school</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>GP</th>
      <td>423.0</td>
      <td>12.58</td>
      <td>13.0</td>
      <td>2.63</td>
      <td>0.0</td>
      <td>19.0</td>
      <td>-0.34</td>
    </tr>
    <tr>
      <th>MS</th>
      <td>226.0</td>
      <td>10.65</td>
      <td>11.0</td>
      <td>3.83</td>
      <td>0.0</td>
      <td>19.0</td>
      <td>-0.82</td>
    </tr>
  </tbody>
</table>
</div>


    G3 by failures_group
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>median</th>
      <th>std</th>
      <th>min</th>
      <th>max</th>
      <th>skew</th>
    </tr>
    <tr>
      <th>failures_group</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1+ failures</th>
      <td>100.0</td>
      <td>8.59</td>
      <td>10.0</td>
      <td>3.30</td>
      <td>0.0</td>
      <td>16.0</td>
      <td>-1.4</td>
    </tr>
    <tr>
      <th>No failures</th>
      <td>549.0</td>
      <td>12.51</td>
      <td>12.0</td>
      <td>2.83</td>
      <td>0.0</td>
      <td>19.0</td>
      <td>-0.7</td>
    </tr>
  </tbody>
</table>
</div>


    G3 by higher
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>median</th>
      <th>std</th>
      <th>min</th>
      <th>max</th>
      <th>skew</th>
    </tr>
    <tr>
      <th>higher</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>no</th>
      <td>69.0</td>
      <td>8.80</td>
      <td>10.0</td>
      <td>2.97</td>
      <td>0.0</td>
      <td>14.0</td>
      <td>-1.72</td>
    </tr>
    <tr>
      <th>yes</th>
      <td>580.0</td>
      <td>12.28</td>
      <td>12.0</td>
      <td>3.06</td>
      <td>0.0</td>
      <td>19.0</td>
      <td>-0.92</td>
    </tr>
  </tbody>
</table>
</div>


    G3 by studytime category
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>median</th>
      <th>std</th>
      <th>min</th>
      <th>max</th>
      <th>skew</th>
    </tr>
    <tr>
      <th>studytime_label</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>&lt;2h</th>
      <td>212.0</td>
      <td>10.84</td>
      <td>11.0</td>
      <td>3.22</td>
      <td>0.0</td>
      <td>18.0</td>
      <td>-1.07</td>
    </tr>
    <tr>
      <th>2-5h</th>
      <td>305.0</td>
      <td>12.09</td>
      <td>12.0</td>
      <td>3.24</td>
      <td>0.0</td>
      <td>19.0</td>
      <td>-1.02</td>
    </tr>
    <tr>
      <th>5-10h</th>
      <td>97.0</td>
      <td>13.23</td>
      <td>13.0</td>
      <td>2.50</td>
      <td>8.0</td>
      <td>18.0</td>
      <td>-0.19</td>
    </tr>
    <tr>
      <th>&gt;10h</th>
      <td>35.0</td>
      <td>13.06</td>
      <td>13.0</td>
      <td>3.04</td>
      <td>6.0</td>
      <td>19.0</td>
      <td>0.20</td>
    </tr>
  </tbody>
</table>
</div>


    Skewness of numeric analysis columns
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Skewness</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>G3</th>
      <td>-0.911</td>
    </tr>
    <tr>
      <th>absences</th>
      <td>2.016</td>
    </tr>
    <tr>
      <th>studytime</th>
      <td>0.698</td>
    </tr>
    <tr>
      <th>failures</th>
      <td>3.086</td>
    </tr>
  </tbody>
</table>
</div>


    Pass rate & chronic absenteeism
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Metric</th>
      <th>Percentage (%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Pass Rate</td>
      <td>84.6</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Chronic Absenteeism</td>
      <td>3.2</td>
    </tr>
  </tbody>
</table>
</div>


    Pass rate by failures_group (%)
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Pass Rate (%)</th>
    </tr>
    <tr>
      <th>failures_group</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1+ failures</th>
      <td>51.0</td>
    </tr>
    <tr>
      <th>No failures</th>
      <td>90.7</td>
    </tr>
  </tbody>
</table>
</div>


    Chronic absenteeism by failures_group
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>students</th>
      <th>Chronic absent (count)</th>
      <th>Chronic absenteeism rate (%)</th>
    </tr>
    <tr>
      <th>failures_group</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1+ failures</th>
      <td>100</td>
      <td>6</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>No failures</th>
      <td>549</td>
      <td>15</td>
      <td>2.7</td>
    </tr>
  </tbody>
</table>
</div>


**Interpretation**

Among 649 students, the average final grade (G3) is 11.91 (median = 12, SD = 3.23), and grades range from 0 to 19. The distribution is moderately left-skewed (skew = -0.91): a few very low grades pull the mean a little below the median. In total, 84.6% of students passed (G3 ≥ 10).

Study time is slightly right-skewed (skew = +0.70). Absences (skew = +2.02) and failures (skew = +3.09) are strongly right-skewed, so the mean describes them less well than the median.

GP students have a higher mean grade (12.58) than MS students (10.65). MS grades are also more spread out (SD = 3.83 vs 2.63).

Past failures show the largest gap in mean G3. Students with no failures have a mean of 12.51 (median = 12, SD = 2.83), and students with one or more failures have 8.59 (median = 10, SD = 3.30). Their pass rate is also lower (51.0% vs 90.7%). The highest grade is 19 in the no-failures group and 16 in the failures group.

Students who want to continue to higher education have a higher mean (12.28) than those who do not (8.80), and no student in the higher = no group scored above 14. This group is small (n = 69), so its numbers are less reliable.

Mean G3 goes up with study time: 10.84 for less than 2 hours a week, 12.09 for 2-5 hours, and 13.23 for 5-10 hours. For more than 10 hours it is 13.06, so it does not rise further. The study-time groups have 212, 305, 97 and 35 students, from less than 2 hours to more than 10 hours. The last group is the smallest, so this value is less stable.

Chronic absence (more than 15 absences) is rare (3.2%). It is more than twice as high with past failures (6.0%, 6 of 100) than without (2.7%, 15 of 549), but the counts are small.

**Conclusion:** students who study more tend to have higher grades, and the mean does not rise further after about 5-10 hours a week. Mean G3 also differs by school, past failures and higher-education aspiration, with the largest gap for past failures (12.51 vs 8.59). These are descriptive results and show association only, not cause and effect.

### 3.2 Compare groups

The G3 comparisons by `school`, `failures_group`, `higher` and `studytime` are computed in the descriptive statistics cell above (Section 3.1).

Mean G3 differs across all four groupings:
- School: Gabriel Pereira 12.58, Mousinho da Silveira 10.65.
- Past failures: no failures 12.51, one or more failures 8.59.
- Wants higher education: yes 12.28, no 8.80.
- Study time: 10.84 (less than 2 hours), 12.09 (2-5 hours), 13.23 (5-10 hours) and 13.06 (more than 10 hours).

**Conclusion:** Students with past failures had a mean G3 about 3.92 points lower than students with no failures. This is the largest difference among all the factors. Students who want higher education had a mean G3 about 3.48 higher. Mean G3 rises with study time up to 5-10 hours and is slightly lower after that. The group with more than 10 hours is small (n = 35), so its mean is less reliable. These are differences in means only. They show association, not cause and effect.

### 3.3 Relationship between numeric variables


```python
# Correlation coefficients

rho_st, p_st = spearmanr(df["studytime"], df["G3"])
rho_ab, p_ab = spearmanr(df["absences"],  df["G3"])
r_ab,   p_ab2 = pearsonr(df["absences"],  df["G3"])
rho_sa, p_sa = spearmanr(df["studytime"], df["absences"])


print(f"studytime vs G3 (Spearman): rho = {rho_st:.3f}, p = {p_st:.2g}")
print(f"absences  vs G3 (Spearman): rho = {rho_ab:.3f}, p = {p_ab:.2g}")
print(f"absences  vs G3 (Pearson) : r    = {r_ab:.3f}, p = {p_ab2:.2g}")
print(f"studytime vs absences (Spearman): rho = {rho_sa:.3f}, p = {p_sa:.2g}")
```

    studytime vs G3 (Spearman): rho = 0.275, p = 1.1e-12
    absences  vs G3 (Spearman): rho = -0.159, p = 5e-05
    absences  vs G3 (Pearson) : r    = -0.091, p = 0.02
    studytime vs absences (Spearman): rho = -0.117, p = 0.0028
    

**Interpretation**

Study time and final grade have a significant weak positive correlation (Spearman ρ = 0.275, p < 0.001): students who study more tend to have higher grades.

Absences and final grade have a significant weak negative correlation (ρ = -0.159, p < 0.001): students with more absences tend to have lower grades. Because absences are strongly right-skewed (skew = +2.02, Section 3.1), Spearman is the more suitable measure here. Pearson gives a weaker value (r = -0.091, p = 0.020).

Study time and absences have a weak negative correlation (ρ = -0.117, p = 0.003). The relationship is weak.

#### **Sensitivity check: students with G3 = 0.**


```python
# Sensitivity check: studytime vs G3 without G3 = 0

zeros = df[df["G3"] == 0]
print("Students with G3 = 0:", len(zeros))
print("By studytime:", zeros["studytime"].value_counts().sort_index().to_dict())

nz = df[df["G3"] > 0]

rho_nz,  p_nz  = spearmanr(nz["studytime"], nz["G3"])

print("\nstudytime vs G3 (Spearman)")
print(f"  all students      (n={len(df)}): rho = {rho_st:.3f}, p = {p_st:.2g}")
print(f"  excluding G3 = 0  (n={len(nz)}): rho = {rho_nz:.3f}, p = {p_nz:.2g}")
```

    Students with G3 = 0: 15
    By studytime: {1: 8, 2: 7}
    
    studytime vs G3 (Spearman)
      all students      (n=649): rho = 0.275, p = 1.1e-12
      excluding G3 = 0  (n=634): rho = 0.264, p = 1.5e-11
    

Fifteen students have G3 = 0 (8 with studytime = 1 and 7 with studytime = 2). The dataset does not say what a zero means. It could mean the student withdrew or missed the final assessment, so I recalculated the studytime-G3 correlation without them.

Without the zero grades, the correlation is slightly lower (ρ = 0.264 instead of 0.275) but still positive and significant (p < 0.001), so the main result does not depend on these 15 students.

**Relation to the research question:** study time has a significant weak positive correlation with final grade.

**Conclusion:** study time and final grade have a positive correlation (ρ = 0.275, p < 0.001). Absences and final grade have a weaker negative correlation (ρ = -0.159, p < 0.001). These are correlational results and do not show cause and effect.

### 3.4 Is the association found within school / failures / absences / higher?


```python
# Is the studytime–G3 association found within each subgroup?
# Spearman correlation within school, failures, higher and absence groups

for group_col in ["school", "failures_group", "higher", "high_absentee"]:
    print(f"\n\t studytime vs G3 within {group_col}")
    for grp, sub in df.groupby(group_col):
        rho, p = spearmanr(sub["studytime"], sub["G3"])
        print(f"  {grp:<10}  ρ = {rho:+.3f}  (p = {p:.3g}, n = {len(sub)})")
```

    
    	 studytime vs G3 within school
      GP          ρ = +0.268  (p = 2.29e-08, n = 423)
      MS          ρ = +0.177  (p = 0.00755, n = 226)
    
    	 studytime vs G3 within failures_group
      1+ failures  ρ = +0.109  (p = 0.282, n = 100)
      No failures  ρ = +0.256  (p = 1.2e-09, n = 549)
    
    	 studytime vs G3 within higher
      no          ρ = +0.188  (p = 0.122, n = 69)
      yes         ρ = +0.228  (p = 2.69e-08, n = 580)
    
    	 studytime vs G3 within high_absentee
      0           ρ = +0.278  (p = 1.39e-12, n = 628)
      1           ρ = -0.016  (p = 0.944, n = 21)
    

To answer the second part of the research question directly, Spearman correlations between studytime and G3 were computed within each subgroup.

| Subgroup | ρ | p-value | Significant? |
|---|---|---|---|
| No prior failures | +0.256 | < 0.001 | Yes |
| 1+ prior failures | +0.109 | 0.282 | No |
| Gabriel Pereira | +0.268 | < 0.001 | Yes |
| Mousinho da Silveira | +0.177 | 0.008 | Yes |
| higher = yes | +0.228 | < 0.001 | Yes |
| higher = no | +0.188 | 0.122 | No |
| Absences ≤ 15 | +0.278 | < 0.001 | Yes |
| Chronic absence | -0.016 | 0.944 | No |

**Interpretation:**
- Significant means p < 0.05.
- The association is positive in seven of the eight subgroups. It is significant in five: no prior failures (ρ = 0.256), Gabriel Pereira (ρ = 0.268), Mousinho da Silveira (ρ = 0.177), higher = yes (ρ = 0.228) and absences ≤ 15 (ρ = 0.278). These values are weak.
- It is not significant in three subgroups: 1+ failures (ρ = 0.109, p = 0.282, n = 100), higher = no (ρ = 0.188, p = 0.122, n = 69) and chronic absence (ρ = -0.016, p = 0.944, n = 21). These groups are small, so there is not enough data to say whether the association is present or absent.

**Conclusion:** Students who study more tend to have higher grades in most subgroups. The association is weak and it is not clear in the three small subgroups. These results show association only, not cause and effect.

## 4. Visualizations

Five figures are used. Each plot type was chosen for what it shows best:
- Figure 1 (boxplots): compares the distribution of G3 by school and by prior failure history.
- Figure 2 (histogram): shows how G3 is distributed across all students.
- Figure 3 (scatter plot with a trend line): shows the relationship between study time and G3, the two variables in the research question.
- Figure 4 (grouped bars): compares mean G3 across study-time categories for students with higher = yes and higher = no.
- Figure 5 (correlation heatmap): shows the Spearman correlations between G3 and all the other variables in one view.

### 4.1 Figure 1: Group comparison


```python
#Figure 1: Group comparison (boxplots)

school_names = {
    "GP": "Gabriel Pereira",
    "MS": "Mousinho da Silveira"
}

df_plot = df.copy()
df_plot["school"] = df_plot["school"].map(school_names)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: G3 by failures group
df.boxplot(column="G3", by="failures_group", ax=axes[0],
           grid= False, patch_artist=True,
           boxprops= dict(facecolor="#AED6F1"),
           medianprops= dict(color="red", linewidth=2))
axes[0].set_title("Distribution of Final Grades by Prior Failure History")
axes[0].set_xlabel("Prior failures group")
axes[0].set_ylabel("Final grade (G3)")
axes[0].set_ylim(-1, 21)

# Right panel: G3 by school
df_plot.boxplot(column="G3", by="school", ax=axes[1],
           grid=False, patch_artist=True,
           boxprops=dict(facecolor="#A9DFBF"),
           medianprops=dict(color="red", linewidth=2))
axes[1].set_title("Distribution of Final Grades by School")
axes[1].set_xlabel("School")
axes[1].set_ylabel("Final grade (G3)")
axes[1].set_ylim(-1, 21)

fig.suptitle("Figure 1: Comparison of Final Grade Distributions by School and Prior Failure History",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig1_group_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](output_41_0.png)
    


#### Interpretation

Figure 1 uses boxplots to compare final grades (G3) across two groupings: prior failure history (left panel) and school (right panel). Each box covers the middle 50% of students in that group, the red line is the median, and the whiskers show the range of typical scores. The small circles are outliers, many of them at G3 = 0, which are kept (Section 2.4).

Left panel: prior failure history. The box for students with no prior failures sits clearly higher than the box for students with 1+ prior failures, and its median is 2 grade points higher (12 vs 10). The gap is visible in the whole box, not only at the median.

Right panel: school. Students at Gabriel Pereira also have a higher median than students at Mousinho da Silveira (13 vs 11). The Mousinho da Silveira box is wider (about 9 to 13, against 11 to 14 at Gabriel Pereira), so its grades are more spread out.

**Relation to the research question:** both groupings show visible differences in G3. The medians differ by 2 points in both panels, but the difference in mean G3 is larger for prior failures (3.9 points) than for school (1.9 points). Both are used as subgroups for the association between study time and final grade in Section 3.4.

Conclusion: Students with no prior failures and students at Gabriel Pereira have higher final grades. This is an association only, not cause and effect.

### 4.2 Figure 2: Distribution of Final Grades


```python
# Figure 2: Distribution of G3


fig, ax = plt.subplots(figsize=(10, 5))

# One bin per integer grade
ax.hist(df["G3"], bins=np.arange(-0.5, 20.5, 1),
        edgecolor="white", color="#5DADE2", alpha=0.85)

# Mean and median reference lines
mean_g3, median_g3 = df["G3"].mean(), df["G3"].median()
ax.axvline(mean_g3,   color="red",   linestyle="--", linewidth=2,
           label=f"Mean = {mean_g3:.2f}")
ax.axvline(median_g3, color="green", linestyle=":",  linewidth=2,
           label=f"Median = {median_g3:.0f}")

ax.set_title("Figure 2: Distribution of Final Portuguese Grades (G3)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Final Portuguese Grade (G3)")
ax.set_ylabel("Number of students")
ax.set_xticks(range(0, 21, 2))
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig2_distribution_g3.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](output_44_0.png)
    


#### Interpretation

Figure 2 shows the distribution of final grades (G3) for all students in the dataset. Most grades are between 10 and 14, and the mean (11.91) is almost the same as the median (12). A small group of students have very low grades (0 to 1), which stretches the left side of the distribution. This matches the negative skewness reported in Section 3.1 (skew = −0.91).

**Relation to the research question:** G3 is the outcome in the research question, and this figure shows its shape before it is compared across study time, school, prior failures, absences and higher education aspiration.

### 4.3 Figure 3: Relationship studytime vs final grade


```python
# Figure 3: studytime vs G3 (scatter + trend)

fig, ax = plt.subplots(figsize=(10, 5.5))

# Jitter to reduce overplotting (studytime has only 4 values)
np.random.seed(42)
jitter = np.random.uniform(-0.15, 0.15, size=len(df))
ax.scatter(df["studytime"] + jitter, df["G3"],
           alpha=0.45, color="#34495E", edgecolor="white",
           s=35, label="Students")

# Linear trend line (visual aid only — not causal)
m, b = np.polyfit(df["studytime"], df["G3"], 1)
x_line = np.array([0.7, 4.3])
ax.plot(x_line, m * x_line + b, color="red", linewidth=2,
        label=f"Trend line (slope = {m:.2f})")

# Overlay group means as orange markers
means = df.groupby("studytime")["G3"].mean()
for i, (st, val) in enumerate(means.items()):
    ax.scatter(st, val, color="orange", s=110, zorder=5,
               edgecolor="black",
               label="Group mean" if i == 0 else "")

ax.set_title("Figure 3: Relationship Between Weekly Study Time and Final Grade (G3)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Weekly Study Time Category")
ax.set_ylabel("Final grade (G3)")
ax.set_xticks([1, 2, 3, 4])
ax.set_xticklabels(["<2h", "2–5h", "5–10h", ">10h"])
ax.set_ylim(-1, 21)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.28),
          ncol=3, frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig("fig3_relationship_studytime_g3.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](output_47_0.png)
    


#### Interpretation

Figure 3 shows the relationship between weekly study time and final grade (G3). Each grey point is one student, spread horizontally a little to reduce overlap. The red line is the linear trend. Its slope is 0.97, so on average, moving up one study-time category goes with about one more grade point.

The orange markers are the mean grade in each study-time category. The mean rises from the <2h group to the 5–10h group and is almost the same for the >10h group. The trend line is a straight line, so it does not show this flattening. The >10h group has few students, so its mean is less stable.

Within each category, the grades are spread over a wide range, so the groups overlap a lot.

**Relation to the research question:** the figure shows a positive association between weekly study time and G3. This agrees with the weak to moderate Spearman correlation in Section 3.3 (ρ = 0.275).

Note: the trend line is a visual summary, not a causal claim.

### 4.4 Figure 4: grouped comparison studytime × higher (grouped bars)


```python
#Figure 4: studytime × higher (grouped bars)

order = ["<2h", "2-5h", "5-10h", ">10h"]

# Mean G3 for each (studytime, higher) cell, in logical order
grouped = (df.groupby(["studytime_label", "higher"])["G3"]
             .mean().unstack().reindex(order))

fig, ax = plt.subplots(figsize=(10, 5.5))
x, width = np.arange(len(order)), 0.35

bars_yes = ax.bar(x - width/2, grouped["yes"], width,
                  label="higher = yes", color="#2E86C1")
bars_no  = ax.bar(x + width/2, grouped["no"],  width,
                  label="higher = no",  color="#E67E22")

counts = df.groupby(["studytime_label","higher"]).size().unstack().reindex(order)

# Annotate each bar with its value
for bars in (bars_yes, bars_no):
    for bar in bars:
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.15,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=8)

ax.set_title("Figure 4: Mean G3 by Study Time and Higher-Education Aspiration",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Weekly study time")
ax.set_ylabel("Mean final grade (G3)")
ax.set_xticks(x); ax.set_xticklabels(order)
ax.set_ylim(0, 18)
ax.legend(title="Wants higher education")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig4_mean_g3_by_studytime_and_higher.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](output_50_0.png)
    


#### Interpretation
Figure 4 compares mean final grades (G3) across study-time categories for students who do and do not want to continue to higher education. In every study-time category, students with higher = yes have a higher mean G3 than students with higher = no. The gap ranges from 2.8 to 4.8 grade points.

Among students with higher = yes, the mean G3 rises from 11.5 in the <2h group to 13.4 in the 5–10h group and is 13.3 in the >10h group. Among students with higher = no, the mean G3 starts at 8.4 in the <2h group, reaches a highest value of 9.5, and is 8.5 in the >10h group.

**Relation to the research question:** the gap between the two groups is present in every study-time category. The two groups show different patterns, but the higher = no group is small (n = 69). The figure shows that higher-education aspiration is linked to higher G3 at every study-time level. It does not show whether aspiration changes the studytime-G3 relationship.

Conclusion: Students with higher = yes have a higher mean G3 than students with higher = no in every study-time category. The higher = no group is small, so its values rest on few students. This is an association only, not cause and effect.

### 4.5 Figure 5: Correlation


```python
# Figure 5: Spearman correlation heatmap

# Build a numeric frame from the analysis columns
corr_df = pd.DataFrame({
    "Final grade (G3)":       df["G3"],
    "Study time":             df["studytime"],
    "Absences":               df["absences"],
    "Past failures":          df["failures"],
    "Wants higher education": (df["higher"] == "yes").astype(int),
    "School":          (df["school"] == "GP").astype(int),
})

# Spearman because studytime is ordinal and absences is skewed
corr = corr_df.corr(method="spearman")

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

ax.set_xticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)))
ax.set_yticklabels(corr.columns)

# Annotate every cell with its coefficient
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}",
                ha="center", va="center", fontsize=9)

plt.colorbar(im, ax=ax, label="Spearman ρ")
ax.set_title("Figure 5: Correlations Among Final Grade and Contextual Factors", fontweight="bold")
plt.tight_layout()
plt.savefig("fig5_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

print(corr.round(2))
```


    
![png](output_53_0.png)
    


                            Final grade (G3)  Study time  Absences  Past failures  Wants higher education  School
    Final grade (G3)                    1.00        0.27     -0.16          -0.45                    0.35    0.29
    Study time                          0.27        1.00     -0.12          -0.16                    0.21    0.14
    Absences                           -0.16       -0.12      1.00           0.12                   -0.10    0.13
    Past failures                      -0.45       -0.16      0.12           1.00                   -0.32   -0.16
    Wants higher education              0.35        0.21     -0.10          -0.32                    1.00    0.14
    School                              0.29        0.14      0.13          -0.16                    0.14    1.00
    

#### Interpretation

Figure 5 shows Spearman correlations between final grade (G3), study time, absences, prior failures, wanting higher education and school. Red cells are positive correlations and blue cells are negative correlations. A darker colour means a stronger correlation. The dark red diagonal is each variable with itself (ρ = 1). Values are rounded to two decimals.

In the G3 row, prior failures has the largest correlation (ρ = -0.45): students with more prior failures have lower final grades. Wanting higher education (ρ = 0.35) and school (ρ = 0.29) have positive correlations with G3. Study time has a weak positive correlation with G3 (ρ = 0.27), and absences has the smallest correlation (ρ = -0.16).

The other variables are also correlated with each other. Students who want higher education have fewer prior failures (ρ = −0.32). Study time is weakly correlated with wanting higher education (ρ = 0.21) and with absences (ρ = −0.12). School is weakly correlated with prior failures (ρ = −0.16): Gabriel Pereira students have fewer prior failures than Mousinho da Silveira students.

**Relation to the research question:** study time is positively associated with final grade, but prior failures, wanting higher education and school have larger correlations with G3.

Note: school is coded 1 = Gabriel Pereira and 0 = Mousinho da Silveira, and higher is coded 1 = yes and 0 = no, so a positive correlation means higher G3 for Gabriel Pereira and for students who want higher education. Correlations show association, not cause and effect.

## 5. Findings

### 5.1 Patterns and Relationships

The analysis shows these patterns:
- Final grade (G3) is positively associated with study time and wanting higher education, and negatively associated with prior failures and absences.
- Prior failures have the strongest correlation with G3 (ρ = −0.45), followed by wanting higher education (ρ = +0.35), school (ρ = +0.29), study time (ρ = +0.27) and absences (ρ = −0.16).
- The studytime–G3 association is positive in seven of the eight subgroups. It is smaller among students with prior failures and among chronically absent students, but these groups are small (Section 3.4).
- The explanatory variables are also related to each other. For example, students who want higher education have fewer prior failures (ρ = −0.32).

Together, these patterns show that G3 is associated with several factors, and study time is not the strongest of them.

#### Finding 1: Prior failures have the strongest association with final grade

Students with no prior failures have a mean G3 of 12.51 (median = 12, SD = 2.83). Students with one or more prior failures have a mean G3 of 8.59 (median = 10, SD = 3.30). The gap is 3.92 points, the largest among the group comparisons in this study (Section 3.1; Figure 1). The correlation heatmap shows prior failures as the largest correlate of G3 (ρ = -0.45; Figure 5), larger than study time (ρ = +0.27). Students with a history of failure tend to have lower final grades.

Implication: students with prior failures may be worth paying attention to early. This analysis cannot show which kind of support would work.

#### Finding 2: Study time is positively associated with final grade, and the association is positive in most subgroups

Study time has a weak positive association with final grade (ρ = 0.275, p < 0.001). Mean G3 rises from 10.84 in the <2h category to 13.23 in the 5-10h category and is 13.06 in the >10h category (Figure 3). The >10h category has only 35 students.

The association is positive in seven of the eight subgroups and significant in five. It is positive and significant among students with no prior failures (ρ = 0.256), with 15 or fewer absences (ρ = 0.278), who want higher education (ρ = 0.228), and in both schools (ρ = 0.268 and ρ = 0.177). It is smaller and not significant among students with prior failures (ρ = 0.109, p = 0.282), students who do not want higher education (ρ = 0.188, p = 0.122) and chronically absent students (ρ = -0.016, p = 0.944), but these groups are small (n = 100, n = 69 and n = 21).

Students who study more tend to get higher grades, but the association is weak, so study time alone does not explain the final grade. The association appears in most subgroups, so it is unlikely to be chance. The small subgroups are not enough to draw a conclusion. This is an association only, and it does not show that study time causes higher grades.

#### Finding 3: Students who want higher education have higher final grades, and the studytime–G3 association is positive in both groups

Students who want higher education have a mean G3 of 12.28, compared with 8.80 for students who do not, a gap of 3.48 points. Figure 4 shows that this gap is present in every study-time category (2.8 to 4.8 points). The studytime-G3 association is positive in both groups, but it is significant only among students who want higher education (ρ = 0.228, p < 0.001). Among students who do not, it is not significant (ρ = 0.188, p = 0.122).
study time and wanting higher education can be described together when looking at student grades. This analysis cannot say whether changing either would change grades.

Caveat: the higher = no group is small (n = 69). The correlation in this group (ρ = 0.188) is not significant (p = 0.122), and the values at the highest study-time levels in Figure 4 rest on very few students.

### 5.2 Limitations

**1. Observational design.**
The study is based on observational data, so it cannot establish causal relationships. Although study time is positively associated with final grade, it cannot be concluded that more study time causes better grades.

**2. Small subgroup sizes.**
Several analyses rely on small subgroups, including students without higher-education aspirations (n = 69), students studying more than 10 hours per week (n = 35), and chronically absent students (n = 21). Findings involving these groups should be interpreted cautiously, because correlations in small groups are less precise.

**3. Zero grades.**
Fifteen students have G3 = 0. The dataset does not say what a zero means. It may reflect withdrawal or a missed final assessment rather than a very low score. These students were kept. They lower the mean G3 mainly in the low study-time categories, which may widen the gap between low and moderate study time. As a sensitivity check (Section 3.3), the studytime–G3 Spearman correlation without them is ρ = 0.264 (p < 0.001, n = 634), close to the full-sample value of 0.275. Other outliers in G3 and absences were also kept, and they may influence some summary statistics.

**4. Study time is measured in categories.**
Study time has four ordered categories (<2h, 2–5h, 5–10h, >10h) and is not exact hours. Slopes and correlations treat it as a category scale, so they describe a step between categories, not a change in hours.

**5. Limited generalizability.**
The dataset represents students from two Portuguese secondary schools during a single academic period. Results may not generalize to other educational systems, countries or time periods.

### 5.3 Recommendation

For further analysis: fit a multiple linear regression model with G3 as the dependent variable and studytime, failures, absences, higher and school as predictors. This would estimate the association of each variable with G3 while the others are held constant, and show whether the studytime-G3 association remains after accounting for these factors.

For future data collection: collect information on study quality, reasons for absences and teacher-level characteristics, and gather data across multiple years to check whether the relationships stay stable over time.

For subgroups: the studytime-G3 association is smaller and not significant among students with prior failures and chronically absent students, but these groups are small. Future research with larger samples could check whether the association is found in these groups.

### 5.4 Key Conclusion

1. Prior failures are the main warning sign. Students with prior failures have a much lower mean G3 (8.59 compared with 12.51), and this is the largest gap in the study. Early attention to these students may be worthwhile.
2. Study time matters, but only a little. Students who study more tend to get higher grades (ρ = 0.275), but the association is weak, so study time alone is not a good predictor of the final grade.
3. The study-time pattern is consistent. It is positive in seven of the eight subgroups, so it is unlikely to be chance.
4. Motivation is linked to grades. Students who want higher education have a higher mean G3 (12.28 compared with 8.80) in every study-time category.
5. Grades have several related factors, and no single factor explains them. A multiple regression is the next step to separate their effects.
6. All results are associations only. The data are observational, so they do not show that any factor causes higher or lower grades.
7. The small subgroups (n = 69, n = 35 and n = 21) need cautious interpretation.

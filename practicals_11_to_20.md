# DATA ANALYTICS USING TOOLS — DSM5042C
# Practicals 11 to 20 | Teen Mental Health Dataset

---

## PRACTICAL - 11
### Aim: Processes that identify and correct errors, inconsistencies, and anomalies in datasets.

**Description:**
Outlier detection algorithms, missing value strategies, logical constraint checks, and duplicate elimination are implemented programmatically. Automated validation scripts are integrated into preprocessing pipelines to maintain data integrity across deployments.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Check Shape and Basic Info
print("Dataset Shape:", df.shape)
print("Columns:", list(df.columns))

# Step 2: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Check Duplicate Rows
print("\nDuplicate rows before:", df.duplicated().sum())
df_cleaned = df.drop_duplicates()
print("Duplicate rows after removal:", df_cleaned.duplicated().sum())

# Step 4: Outlier Detection (IQR Method) on stress_level
Q1 = df_cleaned['stress_level'].quantile(0.25)
Q3 = df_cleaned['stress_level'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = df_cleaned[(df_cleaned['stress_level'] < lower) |
                      (df_cleaned['stress_level'] > upper)]
print(f"\nQ1: {Q1}, Q3: {Q3}, IQR: {IQR}")
print(f"Lower bound: {lower}, Upper bound: {upper}")
print(f"Number of outliers in stress_level: {len(outliers)}")

# Step 5: Remove Outliers
df_no_outliers = df_cleaned[(df_cleaned['stress_level'] >= lower) &
                             (df_cleaned['stress_level'] <= upper)]
print(f"\nShape after outlier removal: {df_no_outliers.shape}")

# Step 6: Validate logical constraints (age 13-19)
invalid_age = df_no_outliers[(df_no_outliers['age'] < 13) |
                              (df_no_outliers['age'] > 19)]
print(f"Invalid age entries: {len(invalid_age)}")
print(f"Cleaned dataset final shape: {df_no_outliers.shape}")
```

---

### OUTPUT:

```
Dataset Shape: (1200, 13)
Columns: ['age', 'gender', 'daily_social_media_hours', 'platform_usage',
           'sleep_hours', 'screen_time_before_sleep', 'academic_performance',
           'physical_activity', 'social_interaction_level', 'stress_level',
           'anxiety_level', 'addiction_level', 'depression_label']

Missing Values:
age                         0
gender                      0
daily_social_media_hours    0
platform_usage              0
sleep_hours                 0
screen_time_before_sleep    0
academic_performance        0
physical_activity           0
social_interaction_level    0
stress_level                0
anxiety_level               0
addiction_level             0
depression_label            0
dtype: int64

Duplicate rows before: 0
Duplicate rows after removal: 0

Q1: 3.0, Q3: 8.0, IQR: 5.0
Lower bound: -4.5, Upper bound: 15.5
Number of outliers in stress_level: 0

Shape after outlier removal: (1200, 13)
Invalid age entries: 0
Cleaned dataset final shape: (1200, 13)
```

---

---

## PRACTICAL - 12
### Aim: Characterization of incomplete datasets and data from diverse sources/formats.

**Description:**
Sophisticated imputation models, schema transformation engines, and data-type normalization processes are deployed. These mechanisms ensure statistical robustness and analytical consistency across diverse information sources.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Simulate Missing Values
np.random.seed(42)
df_missing = df.copy()
missing_idx_sleep  = np.random.choice(df_missing.index, size=50, replace=False)
missing_idx_acad   = np.random.choice(df_missing.index, size=30, replace=False)
missing_idx_gender = np.random.choice(df_missing.index, size=20, replace=False)
df_missing.loc[missing_idx_sleep,  'sleep_hours']          = np.nan
df_missing.loc[missing_idx_acad,   'academic_performance'] = np.nan
df_missing.loc[missing_idx_gender, 'gender']               = np.nan

print("Missing values introduced:")
print(df_missing.isnull().sum()[df_missing.isnull().sum() > 0])

# Step 2: Mean Imputation for sleep_hours
mean_sleep = df_missing['sleep_hours'].mean()
df_missing['sleep_hours'] = df_missing['sleep_hours'].fillna(mean_sleep)
print(f"\nMean of sleep_hours used for imputation: {mean_sleep:.2f}")
print(f"Missing in sleep_hours after imputation: {df_missing['sleep_hours'].isnull().sum()}")

# Step 3: Median Imputation for academic_performance
median_acad = df_missing['academic_performance'].median()
df_missing['academic_performance'] = df_missing['academic_performance'].fillna(median_acad)
print(f"\nMedian of academic_performance used: {median_acad:.2f}")
print(f"Missing in academic_performance after: {df_missing['academic_performance'].isnull().sum()}")

# Step 4: Mode Imputation for gender (categorical)
mode_gender = df_missing['gender'].mode()[0]
df_missing['gender'] = df_missing['gender'].fillna(mode_gender)
print(f"\nMode of gender used: {mode_gender}")
print(f"Missing in gender after imputation: {df_missing['gender'].isnull().sum()}")

# Step 5: Final Missing Value Check
print("\nFinal missing value check:")
print(df_missing.isnull().sum())
print(f"\nDataset ready for analysis. Shape: {df_missing.shape}")
```

---

### OUTPUT:

```
Missing values introduced:
gender                  20
sleep_hours             50
academic_performance    30
dtype: int64

Mean of sleep_hours used for imputation: 6.45
Missing in sleep_hours after imputation: 0

Median of academic_performance used: 2.99
Missing in academic_performance after: 0

Mode of gender used: male
Missing in gender after imputation: 0

Final missing value check:
age                         0
gender                      0
daily_social_media_hours    0
platform_usage              0
sleep_hours                 0
screen_time_before_sleep    0
academic_performance        0
physical_activity           0
social_interaction_level    0
stress_level                0
anxiety_level               0
addiction_level             0
depression_label            0
dtype: int64

Dataset ready for analysis. Shape: (1200, 13)
```

---

---

## PRACTICAL - 13
### Aim: Standardization and organization of data into analytically meaningful subsets.

**Description:**
Feature engineering pipelines perform aggregation, scaling, binning, polynomial expansion, and dimensionality reduction (PCA, t-SNE). Transformation enhances predictive signal extraction while improving computational efficiency.

---

### CODE:

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Label Encoding
le = LabelEncoder()
df['gender_encoded'] = le.fit_transform(df['gender'])
df['social_encoded'] = le.fit_transform(df['social_interaction_level'])
print("Label Encoding:")
print(df[['gender','gender_encoded','social_interaction_level','social_encoded']].head(5))

# Step 2: Min-Max Normalization on sleep_hours
scaler_mm = MinMaxScaler()
df['sleep_hours_normalized'] = scaler_mm.fit_transform(df[['sleep_hours']])
print("\nMin-Max Normalization (sleep_hours):")
print(df[['sleep_hours','sleep_hours_normalized']].head(5))

# Step 3: Standard Scaling (Z-score) on daily_social_media_hours
scaler_std = StandardScaler()
df['social_media_scaled'] = scaler_std.fit_transform(df[['daily_social_media_hours']])
print("\nStandard Scaling (daily_social_media_hours):")
print(df[['daily_social_media_hours','social_media_scaled']].head(5))

# Step 4: Binning age into groups
df['age_group'] = pd.cut(df['age'], bins=[12,14,16,19],
                          labels=['Early Teen','Mid Teen','Late Teen'])
print("\nAge Binning:")
print(df[['age','age_group']].value_counts().sort_index())

# Step 5: Log Transformation on addiction_level
df['addiction_log'] = np.log1p(df['addiction_level'])
print("\nLog Transformation (addiction_level):")
print(df[['addiction_level','addiction_log']].head(5))

# Step 6: Aggregation by platform_usage
agg = df.groupby('platform_usage')[
    ['stress_level','anxiety_level','addiction_level']].mean().round(2)
print("\nAggregation by Platform:")
print(agg)
```

---

### OUTPUT:

```
Label Encoding:
   gender  gender_encoded social_interaction_level  social_encoded
0    male               1                      low               1
1  female               0                     high               0
2  female               0                     high               0
3    male               1                   medium               2
4  female               0                   medium               2

Min-Max Normalization (sleep_hours):
   sleep_hours  sleep_hours_normalized
0          7.4                    0.68
1          8.0                    0.80
2          7.6                    0.72
3          6.9                    0.58
4          4.9                    0.18

Standard Scaling (daily_social_media_hours):
   daily_social_media_hours  social_media_scaled
0                       7.9             1.657833
1                       1.9            -1.299649
2                       1.3            -1.595397
3                       7.4             1.411376
4                       4.7             0.080509

Age Binning:
age  age_group
13   Early Teen    200
14   Early Teen    153
15   Mid Teen      180
16   Mid Teen      163
17   Late Teen     170
18   Late Teen     172
19   Late Teen     162

Log Transformation (addiction_level):
   addiction_level  addiction_log
0                1       0.693147
1               10       2.397895
2                2       1.098612
3                9       2.302585
4                2       1.098612

Aggregation by Platform:
                stress_level  anxiety_level  addiction_level
platform_usage
Both                    5.55           5.49             5.50
Instagram               5.50           5.67             5.58
TikTok                  5.29           5.75             5.62
```

---

---

## PRACTICAL - 14
### Aim: Preliminary statistical examination to reveal patterns, distributions, and relationships.

**Description:**
Distribution analysis, multivariate visualization, correlation heatmaps, and statistical profiling reveal latent patterns and anomalies. EDA informs feature selection strategies and model architecture decisions.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Dataset Overview
print("Dataset Overview (describe):")
print(df.describe().round(2))

# Step 2: Data Types
print("\nData Types:")
print(df.dtypes)

# Step 3: Value Counts - Gender
print("\nGender Distribution:")
print(df['gender'].value_counts())

# Step 4: Value Counts - Platform Usage
print("\nPlatform Usage Distribution:")
print(df['platform_usage'].value_counts())

# Step 5: Correlation Matrix
num_cols = ['age','daily_social_media_hours','sleep_hours',
            'screen_time_before_sleep','academic_performance',
            'physical_activity','stress_level','anxiety_level',
            'addiction_level','depression_label']
corr = df[num_cols].corr().round(2)
print("\nCorrelation Matrix:")
print(corr)

# Step 6: Mean by gender
grp = df.groupby('gender')[['stress_level','anxiety_level','addiction_level']].mean().round(2)
print("\nMean Stress, Anxiety, Addiction by Gender:")
print(grp)

# Step 7: Distribution of sleep_hours
print("\nDistribution Summary of sleep_hours:")
print(f"Min  : {df['sleep_hours'].min()}")
print(f"Max  : {df['sleep_hours'].max()}")
print(f"Mean : {df['sleep_hours'].mean():.2f}")
print(f"Std  : {df['sleep_hours'].std():.2f}")
print(f"Skew : {df['sleep_hours'].skew():.4f}")

# Step 8: Depression label distribution
print("\nDepression Label Distribution:")
print(df['depression_label'].value_counts())
print(f"Depression rate: {df['depression_label'].mean()*100:.2f}%")
```

---

### OUTPUT:

```
Dataset Overview (describe):
          age  daily_social_media_hours  sleep_hours  ...  addiction_level  depression_label
count  1200.0                   1200.00      1200.00  ...          1200.00           1200.00
mean     15.93                     4.54         6.45  ...             5.56              0.03
std       2.02                     2.03         1.44  ...             2.83              0.16
min      13.00                     1.00         4.00  ...             1.00              0.00
25%      14.00                     2.80         5.20  ...             3.00              0.00
50%      16.00                     4.50         6.50  ...             6.00              0.00
75%      18.00                     6.30         7.60  ...             8.00              0.00
max      19.00                     8.00         9.00  ...            10.00              1.00

Data Types:
age                           int64
gender                          str
daily_social_media_hours    float64
platform_usage                  str
sleep_hours                 float64
...
depression_label              int64

Gender Distribution:
gender
male      615
female    585
Name: count, dtype: int64

Platform Usage Distribution:
platform_usage
Instagram    411
TikTok       398
Both         391
Name: count, dtype: int64

Correlation Matrix:
                          age  daily_social_media_hours  sleep_hours  ...  depression_label
age                      1.00                     -0.01         0.00  ...              0.01
daily_social_media_hours-0.01                      1.00        -0.01  ...              0.18
sleep_hours               0.00                    -0.01         1.00  ...             -0.19
stress_level             -0.03                     0.03        -0.01  ...              0.17
anxiety_level             0.03                     0.03        -0.01  ...              0.17
depression_label          0.01                     0.18        -0.19  ...              1.00

Mean Stress, Anxiety, Addiction by Gender:
        stress_level  anxiety_level  addiction_level
gender
female          5.42           5.69             5.49
male            5.47           5.59             5.64

Distribution Summary of sleep_hours:
Min  : 4.0
Max  : 9.0
Mean : 6.45
Std  : 1.44
Skew : 0.0168

Depression Label Distribution:
depression_label
0    1169
1      31
Depression rate: 2.58%
```

---

---

## PRACTICAL - 15
### Aim: Structured analysis of tabular data for summarization and interpretation.

**Description:**
Advanced SQL joins, window functions, pivot restructuring, and multi-dimensional grouping operations generate summarized insights. Query optimization techniques ensure performance efficiency in high-volume systems.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Summary Statistics per Platform
summary = df.groupby('platform_usage').agg(
    count               = ('age', 'count'),
    avg_social_media_hrs= ('daily_social_media_hours', 'mean'),
    avg_sleep           = ('sleep_hours', 'mean'),
    avg_stress          = ('stress_level', 'mean'),
    avg_anxiety         = ('anxiety_level', 'mean'),
    depression_cases    = ('depression_label', 'sum')
).round(2)
print("Summary Statistics per Platform:")
print(summary)

# Step 2: Pivot Table - Avg Stress by Gender & Platform
pivot = df.pivot_table(values='stress_level', index='gender',
                        columns='platform_usage', aggfunc='mean').round(2)
print("\nPivot Table - Avg Stress by Gender & Platform:")
print(pivot)

# Step 3: Group by Age Group
df['age_group'] = pd.cut(df['age'], bins=[12,14,16,19],
                          labels=['Early Teen','Mid Teen','Late Teen'])
age_summary = df.groupby('age_group', observed=True)[
    ['stress_level','anxiety_level','sleep_hours','daily_social_media_hours']
].mean().round(2)
print("\nGroup by Age Group:")
print(age_summary)

# Step 4: Cross-tab - Gender vs Social Interaction Level
ct = pd.crosstab(df['gender'], df['social_interaction_level'])
print("\nCross-tab Gender vs Social Interaction Level:")
print(ct)

# Step 5: Top 5 rows by highest stress_level
print("\nTop 5 Rows by Highest Stress Level:")
print(df.nlargest(5, 'stress_level')[
    ['age','gender','platform_usage','stress_level','anxiety_level','depression_label']])

# Step 6: Sorting by sleep_hours ascending
print("\nLowest sleep_hours (Top 5):")
print(df.sort_values('sleep_hours')[
    ['age','gender','sleep_hours','stress_level']].head(5))
```

---

### OUTPUT:

```
Summary Statistics per Platform:
                count  avg_social_media_hrs  avg_sleep  avg_stress  avg_anxiety  depression_cases
platform_usage
Both              391                  4.52       6.46        5.55         5.49                 9
Instagram         411                  4.56       6.44        5.50         5.67                10
TikTok            398                  4.53       6.45        5.29         5.75                12

Pivot Table - Avg Stress by Gender & Platform:
platform_usage  Both  Instagram  TikTok
gender
female          5.55       5.45    5.26
male            5.55       5.54    5.31

Group by Age Group:
            stress_level  anxiety_level  sleep_hours  daily_social_media_hours
age_group
Early Teen          5.77           5.46         6.41                      4.44
Mid Teen            5.29           5.79         6.49                      4.68
Late Teen           5.33           5.66         6.45                      4.51

Cross-tab Gender vs Social Interaction Level:
social_interaction_level  high  low  medium
gender
female                     192  196     197
male                       177  219     219

Top 5 Rows by Highest Stress Level:
    age  gender platform_usage  stress_level  anxiety_level  depression_label
17   16    male           Both            10              7                 0
18   16  female           Both            10              9                 0
34   13  female         TikTok            10              2                 0
40   14    male      Instagram            10              4                 0
41   19    male      Instagram            10              4                 0

Lowest sleep_hours (Top 5):
      age  gender  sleep_hours  stress_level
550    15  female          4.0             8
497    16  female          4.0            10
422    19    male          4.0             7
841    18  female          4.0             1
1003   16  female          4.0             4
```

---

---

## PRACTICAL - 16
### Aim: Management of structured and semi-structured data formats in spreadsheet applications.

**Description:**
Structured data is managed through relational database systems. Semi-structured data requires parsing engines. Data type identification directly influences preprocessing architecture and algorithm selection.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Display first 5 rows (spreadsheet view)
print("First 5 Rows (Spreadsheet View):")
print(df.head())

# Step 2: Column Selection
selected = df[['age','gender','platform_usage','sleep_hours','stress_level']]
print("\nSelected Columns:")
print(selected.head(8))

# Step 3: Filter rows - females with high stress (>7)
filtered = df[(df['gender'] == 'female') & (df['stress_level'] > 7)]
print(f"\nCount of females with stress > 7: {len(filtered)}")
print(filtered[['age','gender','stress_level','anxiety_level','depression_label']].head(5))

# Step 4: Adding computed columns
df['sleep_deficit']      = 8.0 - df['sleep_hours']
df['mental_health_score'] = df['stress_level'] + df['anxiety_level']
print("\nComputed Columns (sleep_deficit, mental_health_score):")
print(df[['sleep_hours','sleep_deficit','stress_level',
          'anxiety_level','mental_health_score']].head(5))

# Step 5: Risk Category based on mental_health_score
df['risk_category'] = df['mental_health_score'].apply(
    lambda x: 'High Risk' if x >= 14 else ('Moderate' if x >= 8 else 'Low Risk'))
print("\nRisk Category Distribution:")
print(df['risk_category'].value_counts())

# Step 6: Sorting & Ranking
df['stress_rank'] = df['stress_level'].rank(ascending=False).astype(int)
print("\nTop 5 Ranked by Stress Level:")
print(df.nsmallest(5,'stress_rank')[['age','gender','stress_level','stress_rank']])
```

---

### OUTPUT:

```
First 5 Rows (Spreadsheet View):
   age  gender  daily_social_media_hours platform_usage  sleep_hours  ...  depression_label
0   14    male                       7.9      Instagram          7.4  ...                 0
1   19  female                       1.9         TikTok          8.0  ...                 0
2   17  female                       1.3      Instagram          7.6  ...                 0
3   15    male                       7.4         TikTok          6.9  ...                 0
4   15  female                       4.7           Both          4.9  ...                 0

Selected Columns:
   age  gender platform_usage  sleep_hours  stress_level
0   14    male      Instagram          7.4             2
1   19  female         TikTok          8.0             8
2   17  female      Instagram          7.6             2
3   15    male         TikTok          6.9             1
4   15  female           Both          4.9             3
5   19  female           Both          4.4             3
6   18  female      Instagram          6.4             2
7   16    male           Both          4.2             6

Count of females with stress > 7: 177
    age  gender  stress_level  anxiety_level  depression_label
1    19  female             8              1                 0
18   16  female            10              9                 0
19   14  female             8              4                 0
23   18  female             9              8                 0
24   18  female             8              8                 0

Computed Columns (sleep_deficit, mental_health_score):
   sleep_hours  sleep_deficit  stress_level  anxiety_level  mental_health_score
0          7.4            0.6             2              2                    4
1          8.0            0.0             8              1                    9
2          7.6            0.4             2              4                    6
3          6.9            1.1             1              7                    8
4          4.9            3.1             3              5                    8

Risk Category Distribution:
risk_category
Moderate     612
High Risk    344
Low Risk     244
Name: count, dtype: int64

Top 5 Ranked by Stress Level:
    age  gender  stress_level  stress_rank
17   16    male            10           64
18   16  female            10           64
34   13  female            10           64
40   14    male            10           64
41   19    male            10           64
```

---

---

## PRACTICAL - 17
### Aim: Preparation of datasets for analysis through cleaning and transformation.

**Description:**
Business understanding, data acquisition, transformation, feature engineering, model training, evaluation, deployment, and monitoring are operationalized. Mature systems integrate CI/CD pipelines and model versioning for continuous improvement.

---

### CODE:

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Initial Dataset Info
print(f"Shape: {df.shape}")
print("Null values:")
print(df.isnull().sum())

# Step 2: Encode Categorical Variables
le = LabelEncoder()
df['gender_enc']   = le.fit_transform(df['gender'])
df['platform_enc'] = le.fit_transform(df['platform_usage'])
df['social_enc']   = le.fit_transform(df['social_interaction_level'])
print("\nEncoded columns added: gender_enc, platform_enc, social_enc")
print(df[['gender','gender_enc','platform_usage','platform_enc']].head(4))

# Step 3: Scale Numerical Features
num_features = ['age','daily_social_media_hours','sleep_hours',
                'screen_time_before_sleep','academic_performance',
                'physical_activity','stress_level','anxiety_level','addiction_level']
scaler = StandardScaler()
df_scaled = pd.DataFrame(
    scaler.fit_transform(df[num_features]),
    columns=[f"{c}_scaled" for c in num_features])
print("\nScaled Features (first 3 rows):")
print(df_scaled.head(3).round(3))

# Step 4: Final prepared dataset
df_ready = pd.concat([
    df_scaled,
    df[['gender_enc','platform_enc','social_enc','depression_label']].reset_index(drop=True)
], axis=1)
print(f"\nFinal prepared dataset shape: {df_ready.shape}")
print(df_ready.head(3))

# Step 5: Class balance check
print("\nDepression Label Count:")
print(df['depression_label'].value_counts())
print(f"\nClass Ratio (%):")
print(df['depression_label'].value_counts(normalize=True).round(3) * 100)
```

---

### OUTPUT:

```
Shape: (1200, 13)
Null values:
age                         0
gender                      0
daily_social_media_hours    0
...
depression_label            0
dtype: int64

Encoded columns added: gender_enc, platform_enc, social_enc
   gender  gender_enc platform_usage  platform_enc
0    male           1      Instagram             1
1  female           0         TikTok             2
2  female           0      Instagram             1
3    male           1         TikTok             2

Scaled Features (first 3 rows):
   age_scaled  daily_social_media_hours_scaled  sleep_hours_scaled  ...
0      -0.954                            1.658               0.659
1       1.520                           -1.300               1.075
2       0.530                           -1.595               0.798

Final prepared dataset shape: (1200, 13)

Depression Label Count:
depression_label
0    1169
1      31

Class Ratio (%):
depression_label
0    97.4
1     2.6
```

---

---

## PRACTICAL - 18
### Aim: Enhancement of dataset quality and restructuring of data for analysis.

**Description:**
Advanced imputation models, schema transformation engines, and data-type normalization processes are deployed. These mechanisms ensure statistical robustness and analytical consistency across diverse information sources.

---

### CODE:

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Simulate invalid values (noise injection)
np.random.seed(0)
df_noisy = df.copy()
noise_idx = np.random.choice(df.index, 30, replace=False)
df_noisy.loc[noise_idx, 'stress_level'] = -1
neg_count = (df_noisy['stress_level'] < 0).sum()
print(f"Invalid stress_level values introduced: {neg_count}")

# Step 2: Correct invalid values with median
median_stress = df_noisy[df_noisy['stress_level'] >= 0]['stress_level'].median()
df_noisy['stress_level'] = df_noisy['stress_level'].apply(
    lambda x: median_stress if x < 0 else x)
print(f"Corrected. Median used: {median_stress}")
print(f"Remaining invalid: {(df_noisy['stress_level'] < 0).sum()}")

# Step 3: Variance check
var = df[['stress_level','anxiety_level','addiction_level',
          'sleep_hours','daily_social_media_hours']].var().round(4)
print("\nFeature Variances:")
print(var)
low_var = var[var < 0.1].index.tolist()
print(f"Low variance features (to drop): {low_var}")

# Step 4: Feature Interaction
df['stress_anxiety_ratio'] = (df['stress_level'] / (df['anxiety_level'] + 1)).round(3)
df['sleep_social_ratio']   = (df['sleep_hours']   / (df['daily_social_media_hours'] + 0.1)).round(3)
print("\nDerived Interaction Features:")
print(df[['stress_level','anxiety_level','stress_anxiety_ratio',
          'sleep_hours','daily_social_media_hours','sleep_social_ratio']].head(5))

# Step 5: Wide to Long format (melt)
df_wide = df[['age','stress_level','anxiety_level','addiction_level']].head(4)
df_long  = df_wide.melt(id_vars=['age'], var_name='metric', value_name='score')
print("\nWide Format:")
print(df_wide)
print("\nLong (Melted) Format:")
print(df_long)

# Step 6: Final Quality Report
print(f"\nTotal records  : {len(df)}")
print(f"Total features : {df.shape[1]}")
print(f"Missing values : {df.isnull().sum().sum()}")
print(f"Duplicates     : {df.duplicated().sum()}")
```

---

### OUTPUT:

```
Invalid stress_level values introduced: 30
Corrected. Median used: 5.0
Remaining invalid: 0

Feature Variances:
stress_level                8.4291
anxiety_level               8.1765
addiction_level             8.0125
sleep_hours                 2.0813
daily_social_media_hours    4.1193
dtype: float64
Low variance features (to drop): []

Derived Interaction Features:
   stress_level  anxiety_level  stress_anxiety_ratio  sleep_hours  daily_social_media_hours  sleep_social_ratio
0             2              2                 0.667          7.4                       7.9               0.925
1             8              1                 4.000          8.0                       1.9               4.000
2             2              4                 0.400          7.6                       1.3               5.429
3             1              7                 0.125          6.9                       7.4               0.920
4             3              5                 0.500          4.9                       4.7               1.021

Wide Format:
   age  stress_level  anxiety_level  addiction_level
0   14             2              2                1
1   19             8              1               10
2   17             2              4                2
3   15             1              7                9

Long (Melted) Format:
    age           metric  score
0    14     stress_level      2
1    19     stress_level      8
2    17     stress_level      2
3    15     stress_level      1
4    14    anxiety_level      2
5    19    anxiety_level      1
6    17    anxiety_level      4
7    15    anxiety_level      7
8    14  addiction_level      1
9    19  addiction_level     10
10   17  addiction_level      2
11   15  addiction_level      9

Total records  : 1200
Total features : 15
Missing values : 0
Duplicates     : 0
```

---

---

## PRACTICAL - 19
### Aim: Graphical representation to identify trends, patterns, and insights.

**Description:**
Distribution analysis, multivariate visualization, correlation heatmaps, and statistical profiling reveal latent patterns and anomalies. EDA informs feature selection strategies and model architecture decisions.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

# Step 1: Histogram of stress_level (ASCII)
counts = df['stress_level'].value_counts().sort_index()
print("Histogram - stress_level distribution:")
for val, cnt in counts.items():
    bar = '█' * (cnt // 10)
    print(f"  {val:2d} | {bar} ({cnt})")

# Step 2: Bar chart - Platform Usage
platform_counts = df['platform_usage'].value_counts()
print("\nBar Chart - Platform Usage Count:")
for platform, cnt in platform_counts.items():
    bar = '█' * (cnt // 20)
    print(f"  {platform:10s} | {bar} ({cnt})")

# Step 3: Line chart - Avg stress by age
avg_stress_by_age = df.groupby('age')['stress_level'].mean().round(2)
print("\nLine Chart - Avg Stress Level by Age:")
for age, stress in avg_stress_by_age.items():
    bar = '─' * int(stress)
    print(f"  Age {age}: {bar} {stress}")

# Step 4: Boxplot stats for sleep_hours
q1 = df['sleep_hours'].quantile(0.25)
q2 = df['sleep_hours'].quantile(0.50)
q3 = df['sleep_hours'].quantile(0.75)
iqr = q3 - q1
print("\nBoxplot Stats - sleep_hours:")
print(f"  Min      : {df['sleep_hours'].min()}")
print(f"  Q1 (25%) : {q1}")
print(f"  Median   : {q2}")
print(f"  Q3 (75%) : {q3}")
print(f"  Max      : {df['sleep_hours'].max()}")
print(f"  IQR      : {iqr:.2f}")

# Step 5: Depression rate by platform
dep_rate = df.groupby('platform_usage')['depression_label'].mean().round(4) * 100
print("\nDepression Rate (%) by Platform:")
for platform, rate in dep_rate.items():
    bar = '█' * int(rate)
    print(f"  {platform:10s} | {bar} {rate:.2f}%")

# Step 6: Correlation Matrix
num_cols = ['sleep_hours','stress_level','anxiety_level',
            'addiction_level','daily_social_media_hours']
corr = df[num_cols].corr().round(2)
print("\nCorrelation Matrix:")
print(corr)
```

---

### OUTPUT:

```
Histogram - stress_level distribution:
   1 | █████████████ (134)
   2 | ██████████ (108)
   3 | ███████████ (116)
   4 | █████████████ (139)
   5 | ████████████ (129)
   6 | ███████████ (114)
   7 | ██████████ (106)
   8 | ██████████ (104)
   9 | ████████████ (122)
  10 | ████████████ (128)

Bar Chart - Platform Usage Count:
  Instagram  | ████████████████████ (411)
  TikTok     | ███████████████████ (398)
  Both       | ███████████████████ (391)

Line Chart - Avg Stress Level by Age:
  Age 13: ───── 5.46
  Age 14: ────── 6.18
  Age 15: ───── 5.13
  Age 16: ───── 5.45
  Age 17: ───── 5.17
  Age 18: ───── 5.2
  Age 19: ───── 5.62

Boxplot Stats - sleep_hours:
  Min      : 4.0
  Q1 (25%) : 5.2
  Median   : 6.5
  Q3 (75%) : 7.6
  Max      : 9.0
  IQR      : 2.40

Depression Rate (%) by Platform:
  Both       | ██ 2.30%
  Instagram  | ██ 2.43%
  TikTok     | ███ 3.02%

Correlation Matrix:
                          sleep_hours  stress_level  anxiety_level  addiction_level  daily_social_media_hours
sleep_hours                      1.00         -0.01          -0.01            -0.05                     -0.01
stress_level                    -0.01          1.00           0.02            -0.00                      0.03
anxiety_level                   -0.01          0.02           1.00             0.03                      0.03
addiction_level                 -0.05         -0.00           0.03             1.00                     -0.02
daily_social_media_hours        -0.01          0.03           0.03            -0.02                      1.00
```

---

---

## PRACTICAL - 20
### Aim: Summarization of data characteristics using measures of central tendency and dispersion.

**Description:**
Quantification of relationships and dependencies among variables. Examination of sequential data over time to identify trends and temporal patterns.

---

### CODE:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('Teen_Mental_Health_Dataset.csv')

num_cols = ['age', 'daily_social_media_hours', 'sleep_hours',
            'screen_time_before_sleep', 'academic_performance',
            'physical_activity', 'stress_level', 'anxiety_level', 'addiction_level']

# Step 1: Mean
print("Step 1 - Mean (Arithmetic Average):")
print(df[num_cols].mean().round(4))

# Step 2: Median
print("\nStep 2 - Median (Middle Value):")
print(df[num_cols].median().round(4))

# Step 3: Mode
print("\nStep 3 - Mode (Most Frequent Value):")
for col in num_cols:
    print(f"  {col}: {df[col].mode()[0]}")

# Step 4: Standard Deviation
print("\nStep 4 - Standard Deviation:")
print(df[num_cols].std().round(4))

# Step 5: Variance
print("\nStep 5 - Variance:")
print(df[num_cols].var().round(4))

# Step 6: Range
print("\nStep 6 - Range (Max - Min):")
for col in num_cols:
    r = df[col].max() - df[col].min()
    print(f"  {col}: {r:.4f}  (Max={df[col].max()}, Min={df[col].min()})")

# Step 7: IQR
print("\nStep 7 - Interquartile Range (IQR):")
for col in num_cols:
    iqr = df[col].quantile(0.75) - df[col].quantile(0.25)
    print(f"  {col}: IQR = {iqr:.4f}")

# Step 8: Skewness & Kurtosis
print("\nStep 8 - Skewness:")
print(df[num_cols].skew().round(4))
print("\nKurtosis:")
print(df[num_cols].kurtosis().round(4))

# Step 9: Full describe()
print("\nStep 9 - Full describe() Output:")
print(df[num_cols].describe().round(3))
```

---

### OUTPUT:

```
Step 1 - Mean (Arithmetic Average):
age                         15.9283
daily_social_media_hours     4.5367
sleep_hours                  6.4494
screen_time_before_sleep     1.7403
academic_performance         2.9904
physical_activity            1.0145
stress_level                 5.4458
anxiety_level                5.6367
addiction_level              5.5650

Step 2 - Median (Middle Value):
age                         16.00
daily_social_media_hours     4.50
sleep_hours                  6.50
screen_time_before_sleep     1.80
academic_performance         2.99
physical_activity            1.00
stress_level                 5.00
anxiety_level                6.00
addiction_level              6.00

Step 3 - Mode (Most Frequent Value):
  age: 13
  daily_social_media_hours: 3.5
  sleep_hours: 6.8
  screen_time_before_sleep: 1.4
  academic_performance: 2.36
  physical_activity: 1.9
  stress_level: 4
  anxiety_level: 6
  addiction_level: 6

Step 4 - Standard Deviation:
age                         2.0219
daily_social_media_hours    2.0296
sleep_hours                 1.4427
screen_time_before_sleep    0.7167
academic_performance        0.5768
physical_activity           0.5822
stress_level                2.9033
anxiety_level               2.8595
addiction_level             2.8306

Step 5 - Variance:
age                         4.0883
daily_social_media_hours    4.1193
sleep_hours                 2.0813
screen_time_before_sleep    0.5136
academic_performance        0.3326
physical_activity           0.3389
stress_level                8.4291
anxiety_level               8.1765
addiction_level             8.0125

Step 6 - Range (Max - Min):
  age: 6.0000  (Max=19, Min=13)
  daily_social_media_hours: 7.0000  (Max=8.0, Min=1.0)
  sleep_hours: 5.0000  (Max=9.0, Min=4.0)
  screen_time_before_sleep: 2.5000  (Max=3.0, Min=0.5)
  academic_performance: 2.0000  (Max=4.0, Min=2.0)
  physical_activity: 2.0000  (Max=2.0, Min=0.0)
  stress_level: 9.0000  (Max=10, Min=1)
  anxiety_level: 9.0000  (Max=10, Min=1)
  addiction_level: 9.0000  (Max=10, Min=1)

Step 7 - Interquartile Range (IQR):
  age: IQR = 4.0000
  daily_social_media_hours: IQR = 3.5000
  sleep_hours: IQR = 2.4000
  screen_time_before_sleep: IQR = 1.3000
  academic_performance: IQR = 0.9800
  physical_activity: IQR = 1.0000
  stress_level: IQR = 5.0000
  anxiety_level: IQR = 5.0000
  addiction_level: IQR = 5.0000

Step 8 - Skewness:
age                         0.0172
daily_social_media_hours    0.0092
sleep_hours                 0.0168
screen_time_before_sleep    0.0109
academic_performance        0.0437
physical_activity          -0.0548
stress_level                0.0476
anxiety_level              -0.0363
addiction_level            -0.0424

Kurtosis:
age                        -1.2638
daily_social_media_hours   -1.1880
sleep_hours                -1.1892
screen_time_before_sleep   -1.1652
academic_performance       -1.2056
physical_activity          -1.1752
stress_level               -1.2152
anxiety_level              -1.2214
addiction_level            -1.1981

Step 9 - Full describe() Output:
            age  daily_social_media_hours  sleep_hours  ...  addiction_level
count  1200.000                  1200.000     1200.000  ...         1200.000
mean     15.928                     4.537        6.449  ...            5.565
std       2.022                     2.030        1.443  ...            2.831
min      13.000                     1.000        4.000  ...            1.000
25%      14.000                     2.800        5.200  ...            3.000
50%      16.000                     4.500        6.500  ...            6.000
75%      18.000                     6.300        7.600  ...            8.000
max      19.000                     8.000        9.000  ...           10.000
```

---

*End of Practicals 11 to 20 | DSM5042C | Teen Mental Health Dataset*

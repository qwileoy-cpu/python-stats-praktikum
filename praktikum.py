

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


datasets_dir = "datasets"
filename = "fifa.csv.csv"
df = pd.read_csv(os.path.join(datasets_dir, filename))


column = 'Overall'
col1 = 'Overall'
col2 = 'Potential'
cat_column = 'Position'

# РАЗДЕЛ 1
print("\n--- РАЗДЕЛ 1: Описательная статистика ---")

# Задание 1: Сводка с квантилями
print("\nСводка describe с квантилями:")
print(df.describe(percentiles=[.25, .5, .75]))

# Задание 2
col_age = 'Age'
print(f"\nМеры центра для {col_age}:")
print("Среднее:", df[col_age].mean())
print("Медиана:", df[col_age].median())
print("Мода:", df[col_age].mode()[0])

# Задание 3
print("\nРазброс (std, var):")
print("Overall:", df['Overall'].std(), df['Overall'].var())
print("Potential:", df['Potential'].std(), df['Potential'].var())

# Задание 4
print("\nКвартили для Overall:")
quartiles = df['Overall'].quantile([0.25, 0.5, 0.75])
print(quartiles)
print("Межквартильный размах:", quartiles.loc[0.75] - quartiles.loc[0.25])

# Задание 5
print("\nАсимметрия и эксцесс:")
for col in ['Age', 'Overall']:
    print(f"{col}: skew={df[col].skew():.2f}, kurt={df[col].kurt():.2f}")

# Задание 6
print("\nЧастоты позиций (Position):")
print(df['Position'].value_counts().head(5))



# РАЗДЕЛ 2.

print("\n--- РАЗДЕЛ 2: Визуализация распределений ---")
print("Строим графики... (закройте окно графика, чтобы продолжить)")

# Задание 1: 
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', bins=20, kde=True)
plt.title('Распределение возраста (Age)')
plt.show()

# Задание 2:
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, y='Overall')
plt.title('Ящик с усами для рейтинга (Overall)')
plt.show()

# Задание 3: 
plt.figure(figsize=(10, 6))
sns.violinplot(data=df, y='Overall', inner="box")
plt.title('Скрипичная диаграмма рейтинга')
plt.show()

# Задание 4: 
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x='Overall', fill=True, bw_adjust=0.5)
plt.title('Плотность рейтинга')
plt.show()

# Задание 5: Axvline (Среднее и медиана)
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Overall', kde=True)
plt.axvline(df['Overall'].mean(), color="red", linestyle="--", label="Среднее")
plt.axvline(df['Overall'].median(), color="blue", linestyle="-", label="Медиана")
plt.legend()
plt.title('Среднее и медиана рейтинга')
plt.show()

# РАЗДЕЛ 3. 

print("\n--- РАЗДЕЛ 3: Сравнение групп ---")

# Задание 1: 
plt.figure(figsize=(10, 6))
sns.boxplot(x='Position', y='Overall', data=df)
plt.xticks(rotation=45)
plt.title('Рейтинг по позициям')
plt.show()

# Задание 2: 
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='Position', y='Overall', estimator=np.median)
plt.xticks(rotation=45)
plt.title('Медианный рейтинг по позициям')
plt.show()

# Задание 3:
print("\nt-тест независимых выборок (t-test ind):")
groups = [group['Overall'].dropna() for _, group in df.groupby('Position') if group['Overall'].notna().sum() > 1]
result = stats.ttest_ind(groups[0], groups[1], equal_var=False)
print(result)

# Задание 4:
print("\nПарный t-тест (t-test rel):")
paired = df[['Overall', 'Potential']].dropna()
result = stats.ttest_rel(paired['Overall'], paired['Potential'])
print(result)

# Задание 5:
print("\nANOVA (f_oneway):")
groups = [group['Overall'].dropna() for _, group in df.groupby('Position') if group['Overall'].notna().sum() > 1]
result = stats.f_oneway(*groups[:3])
print(result)


# РАЗДЕЛ 4. СВЯЗЬ МЕЖДУ ПЕРЕМЕННЫМИ

print("\n--- РАЗДЕЛ 4: Связь между переменными ---")

# Задание 1:
print("\nМатрица корреляций (Pearson):")
cols = ['Overall', 'Potential', 'Age']
print(df[cols].corr(method='pearson'))

# Задание 2: 
plt.figure(figsize=(8, 6))
sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Матрица корреляций")
plt.show()

# Задание 3:
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Overall', y='Potential', hue='Position')
plt.title('Связь рейтинга и потенциала')
plt.show()

# Задание 4:
print("\nКоэффициенты корреляции (Pearson и Spearman):")
paired = df[['Overall', 'Potential']].dropna()
print("Pearson:", stats.pearsonr(paired['Overall'], paired['Potential']))
print("Spearman:", stats.spearmanr(paired['Overall'], paired['Potential']))

# Задание 5:
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='Overall', y='Potential', ci=95, scatter_kws={'alpha':0.5})
plt.title('Линейная связь (регрессия)')
plt.show()

print("\n--- КОД ДЛЯ РАЗДЕЛОВ 1-

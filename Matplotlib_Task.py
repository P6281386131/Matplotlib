import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("train.csv")

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# 1. Survival Rate by Passenger Class
pclass_df = df.dropna(subset=['Pclass'])
survival_rate = pclass_df.groupby('Pclass')['Survived'].mean()

plt.bar(survival_rate.index, survival_rate.values)
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.title("Survival Rate by Passenger Class")
plt.xticks([1, 2, 3])
plt.show()

# 2. Gender Survival Countplot (FIXED PALETTE)
sns.countplot(
    x='Sex',
    hue='Survived',
    data=df,
    order=['male', 'female'],
    palette=['#66c2a5', '#fc8d62']
)
plt.title("Survival Count by Gender")
plt.show()

# 3. Age Histogram
df['Age'] = df['Age'].fillna(df['Age'].median())

plt.hist(df['Age'], bins=20, alpha=0.5, label='All')
plt.hist(df[df['Survived'] == 1]['Age'], bins=20,
         alpha=0.7, color='red', label='Survivors')
plt.legend()
plt.title("Age Distribution")
plt.show()

# 4. Embarkation Port Pointplot (FIXED errorbar)
embarked_df = df.dropna(subset=['Embarked'])

sns.pointplot(
    x='Embarked',
    y='Survived',
    data=embarked_df,
    errorbar=('ci', 68)
)
plt.title("Survival Rate by Embarkation Port")
plt.show()

# 5. Fare vs Survival Scatter
fare_df = df[df['Fare'] < 300]
colors = fare_df['Survived'].map({0: 'red', 1: 'green'})

plt.scatter(fare_df['Fare'], fare_df['Survived'], c=colors, alpha=0.5)
plt.ylim(-0.1, 1.1)
plt.title("Fare vs Survival")
plt.show()

# 6. Catplot
sns.catplot(
    x='Pclass',
    y='Survived',
    hue='Sex',
    kind='bar',
    data=df
)
plt.show()

# 7. Violin Plot
df['SurvivedLabel'] = df['Survived'].map({0: 'No', 1: 'Yes'})

sns.violinplot(
    x='SurvivedLabel',
    y='Age',
    data=df,
    inner='quartiles'
)
plt.show()

# 8. Correlation Heatmap
corr = df[['Age', 'Fare', 'Pclass', 'Survived']].corr()

sns.heatmap(corr, annot=True, cmap='viridis')
plt.show()

# 9. Survival by Family Size
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df.groupby('FamilySize')['Survived'].mean().plot(kind='bar')
plt.show()

# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Twitter Collusion Dataset 1.csv")

X = df.drop(columns=["User_ID", "Annotation"])
y = df["Annotation"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

top_n = 10
top_features = [(X.columns[i], importances[i]) for i in indices[:top_n]]

print("\nTop 10 Most Important Features for distinguishing between all 4 types of twitter users:")
for feature, score in top_features:
    print(f"{feature}: {score:.4f}")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Twitter Collusion Dataset 1.csv')

label_map = {0: 'Bot', 1: 'Freemium', 2: 'Premium', 3: 'Genuine'}
df['User_Type'] = df['Annotation'].map(label_map)

features = [
    'Botometer_score',
    'Longevity',
    'Direct_mentions_per_tweet',
    'Tweets_per_day',
    'Tweet_steadiness'
]

user_palette = dict(
    Bot=sns.color_palette("Set2")[0],
    Freemium=sns.color_palette("Set2")[1],
    Premium=sns.color_palette("Set2")[2],
    Genuine=sns.color_palette("Set2")[3],
)

user_order = ['Bot', 'Freemium', 'Premium', 'Genuine']

for feature in features:
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        x='User_Type',
        y=feature,
        data=df,
        hue='User_Type',
        palette=user_palette,
        order=user_order,
        hue_order=user_order,
        legend=False
    )
    plt.title(f'{feature} - Boxplot by User Type', fontsize=13)
    plt.xlabel('User Type')
    plt.ylabel(feature)
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df,
        x=feature,
        hue='User_Type',
        kde=True,
        palette=user_palette,
        element='step',
        common_norm=False,
        hue_order=user_order
    )
    plt.title(f'{feature} - Distribution by User Type', fontsize=13)
    plt.xlabel(feature)
    plt.ylabel('Density')
    plt.show()
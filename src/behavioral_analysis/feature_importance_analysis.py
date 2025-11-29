# %%
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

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
# %%
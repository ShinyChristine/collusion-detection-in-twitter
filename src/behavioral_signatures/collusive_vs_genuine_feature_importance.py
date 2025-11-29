# %%
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df['Annotation'].isin([1, 2, 3])]

df['label'] = df['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)

X = df.drop(columns=['Annotation', 'label', 'User_ID'])
y = df['label']

rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight='balanced'
    )

rf.fit(X, y)

importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

print("\nTop 10 Most Important Features for distinguishing between Collusive and Genuine twitter users:")
print(top_features)
# %%

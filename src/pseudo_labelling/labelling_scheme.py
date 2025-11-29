# %%
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df["Annotation"].isin([1, 2, 3])].copy()

if "Annotation" in df.columns:
    df["label"] = df["Annotation"].apply(lambda x: 1 if x in [1, 2] else 0)

features = [
    "Botometer_score",
    "Direct_mentions_per_tweet",
    "Longevity",
    "Tweet_steadiness",
    "Tweets_per_day",
]

direction = {
    "Botometer_score": "high",
    "Direct_mentions_per_tweet": "low",
    "Longevity": "low",
    "Tweet_steadiness": "high",
    "Tweets_per_day": "high",
}

importance = {
    "Botometer_score":5,
    "Direct_mentions_per_tweet":4,
    "Longevity":3,
    "Tweet_steadiness":2,
    "Tweets_per_day":1
}

default_threshold = 0.50

quantiles = {}
for f in features:
    Q1, Q2, Q3 = df[f].quantile([0.25, 0.50, 0.75]).values
    quantiles[f] = {"Q1": Q1, "Q2": Q2, "Q3": Q3}
    #print(f"{f}: Q1={Q1:.4f}, Q2={Q2:.4f}, Q3={Q3:.4f}")

weights = {}
total_importance = sum(importance.values())
for f in features:
    w = importance[f] / total_importance
    weights[f] = w
    #print(f"{f}: {w:.4f}")


def quantile_level(x, Q1, Q2, Q3):
    if x < Q1: return 0
    if x < Q2: return 1
    if x < Q3: return 2
    return 3

def weighted_quantile_score(row):
    total = 0.0
    for f in features:
        Qs = quantiles[f]
        lvl = quantile_level(row[f], Qs["Q1"], Qs["Q2"], Qs["Q3"])
        if direction[f] == "low":
            lvl = 3 - lvl
        total += weights[f] * (lvl / 3.0)
    return total

df["weighted_score"] = df.apply(weighted_quantile_score, axis=1)

df["label_quantile_weighted"] = (df["weighted_score"] >= default_threshold).astype(int)

def evaluate(name, preds):
  print("\nEvaluation:")
  print(classification_report(df["label"], preds, digits=3))
  print("Confusion matrix:\n", confusion_matrix(df["label"], preds))
  try:
    print("ROC-AUC:", roc_auc_score(df["label"], preds))
  except ValueError:
    pass

evaluate("Weighted score", df["label_quantile_weighted"])

out_cols = (["User_ID"] if "User_ID" in df.columns else []) + features + ["weighted_score", "label_quantile_weighted"] + (["label", "Annotation"] if "label" in df.columns else [])

pseudo_labeled = df[out_cols].copy()
print("\n\nPreview of pseudo-labeled data:")
print(pseudo_labeled.head())

pseudo_labeled.to_csv("pseudo_labels_quantile.csv", index=False)
# %%

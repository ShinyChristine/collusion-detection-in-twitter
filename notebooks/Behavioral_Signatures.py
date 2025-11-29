# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('Twitter Collusion Dataset 1.csv')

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

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

d = df.copy()
d = d[d['Annotation'].isin([1, 2, 3])].copy()
if 'label' not in d.columns:
    d['label'] = d['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)  # 1=collusive, 0=genuine

d = d.dropna(subset=['Botometer_score'])
d = d[np.isfinite(d['Botometer_score'])]

viz = d.copy()
q1, q99 = viz['Botometer_score'].quantile([0.01, 0.99])
viz['Botometer_score_clipped'] = viz['Botometer_score'].clip(q1, q99)

print("\nSummary (Botometer_score):")
print(d.groupby('label')['Botometer_score']
        .describe()[['count','mean','50%','std','min','max']]
        .rename(index={0:'Genuine',1:'Collusive'}))

plt.figure(figsize=(6,4))
plt.boxplot([d.loc[d['label']==0,'Botometer_score'],
             d.loc[d['label']==1,'Botometer_score']],
            tick_labels=['Genuine','Collusive'], showfliers=False)
plt.title("Botometer Score: Distribution Summary Plot")
plt.ylabel("Botometer_score")
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Botometer_score_clipped'], bins=40, alpha=0.6, density=True, label='Genuine')
plt.hist(viz[viz['label']==1]['Botometer_score_clipped'], bins=40, alpha=0.6, density=True, label='Collusive')
plt.title("Botometer Score: Distribution")
plt.xlabel("Botometer_score"); plt.ylabel("Density"); plt.legend(); plt.show()

def ecdf(a):
    x = np.sort(a); y = np.arange(1, len(x)+1)/len(x); return x,y
xg, yg = ecdf(d.loc[d['label']==0,'Botometer_score'])
xc, yc = ecdf(d.loc[d['label']==1,'Botometer_score'])
plt.figure(figsize=(6,4))
plt.plot(xg, yg, label='Genuine'); plt.plot(xc, yc, label='Collusive')
plt.title("Botometer Score: ECDF"); plt.xlabel("Botometer_score"); plt.ylabel("Cumulative proportion")
plt.legend(); plt.grid(alpha=0.3); plt.show()

u, p = stats.mannwhitneyu(d.loc[d['label']==1,'Botometer_score'],
                          d.loc[d['label']==0,'Botometer_score'],
                          alternative='two-sided')
def cliffs_delta(x, y):
    x = np.asarray(x); y = np.asarray(y)
    rank = stats.rankdata(np.concatenate([x, y]))
    rx = rank[:len(x)]
    A = (rx.mean() - (len(x)+1)/2) / len(y) + 0.5
    return 2*A - 1
delta = cliffs_delta(d.loc[d['label']==1,'Botometer_score'],
                     d.loc[d['label']==0,'Botometer_score'])
mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U: U={u:.0f}, p={p:.3e}")
print(f"Cliff's delta: {delta:.3f} ({mag} effect)")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

d = df.copy()
d = d[d['Annotation'].isin([1, 2, 3])].copy()
d['label'] = d['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)  # 1 = collusive, 0 = genuine

d = d.dropna(subset=['Direct_mentions_per_tweet'])

viz = d.copy()
low, high = viz['Direct_mentions_per_tweet'].quantile([0.01, 0.99])
viz['DMT_clipped'] = viz['Direct_mentions_per_tweet'].clip(lower=low, upper=high)

print("\nSummary Statistics (Direct_mentions_per_tweet):")
print(d.groupby('label')['Direct_mentions_per_tweet'].describe()
        .rename(index={0: "Genuine", 1: "Collusive"}))

plt.figure(figsize=(6,4))
plt.boxplot([
    d[d['label']==0]['Direct_mentions_per_tweet'],
    d[d['label']==1]['Direct_mentions_per_tweet']
], tick_labels=['Genuine','Collusive'], showfliers=False)
plt.title("Direct Mentions per Tweet: Distribution Summary Plot")
plt.ylabel("Direct_mentions_per_tweet")
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['DMT_clipped'], bins=35, alpha=0.6, label='Genuine')
plt.hist(viz[viz['label']==1]['DMT_clipped'], bins=35, alpha=0.6, label='Collusive')
plt.title("Direct Mentions per Tweet: Distribution")
plt.xlabel("Direct_mentions_per_tweet")
plt.ylabel("Density")
plt.legend()
plt.show()

def ecdf(values):
    vals = np.sort(values)
    return vals, np.arange(1, len(vals)+1) / len(vals)

v_g, y_g = ecdf(d[d['label']==0]['Direct_mentions_per_tweet'])
v_c, y_c = ecdf(d[d['label']==1]['Direct_mentions_per_tweet'])

plt.figure(figsize=(6,4))
plt.plot(v_g, y_g, label='Genuine')
plt.plot(v_c, y_c, label='Collusive')
plt.title("Direct Mentions per Tweet: ECDF")
plt.xlabel("Direct_mentions_per_tweet")
plt.ylabel("Cumulative proportion")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(
    d[d['label']==1]['Direct_mentions_per_tweet'],
    d[d['label']==0]['Direct_mentions_per_tweet'],
    alternative='two-sided'
)

print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

d = df.copy()
d = d[d['Annotation'].isin([1, 2, 3])].copy()
if 'label' not in d.columns:
    d['label'] = d['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)  # 1=collusive, 0=genuine

d = d.dropna(subset=['Longevity'])
d = d[np.isfinite(d['Longevity'])]

viz = d.copy()
q1, q99 = viz['Longevity'].quantile([0.01, 0.99])
viz['Longevity_clipped'] = viz['Longevity'].clip(q1, q99)

print("\nSummary Statistics (Longevity):")
print(d.groupby('label')['Longevity']
      .describe()[['count','mean','50%','std','min','max']]
      .rename(index={0:"Genuine",1:"Collusive"}))

plt.figure(figsize=(6,4))
plt.boxplot([d.loc[d['label']==0,'Longevity'],
             d.loc[d['label']==1,'Longevity']],
            tick_labels=['Genuine','Collusive'], showfliers=False)
plt.ylabel('Longevity (days)')
plt.title('Longevity: Distribution Summary Plot')
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Longevity_clipped'], bins=40, alpha=0.6, density=True, label='Genuine')
plt.hist(viz[viz['label']==1]['Longevity_clipped'], bins=40, alpha=0.6, density=True, label='Collusive')
plt.xlabel('Longevity (days)')
plt.ylabel('Density')
plt.title('Longevity: Distribution')
plt.legend()
plt.show()

def ecdf(a):
    x = np.sort(a)
    y = np.arange(1, len(x)+1) / len(x)
    return x, y

xg, yg = ecdf(d[d['label']==0]['Longevity'])
xc, yc = ecdf(d[d['label']==1]['Longevity'])

plt.figure(figsize=(6,4))
plt.plot(xg, yg, label='Genuine')
plt.plot(xc, yc, label='Collusive')
plt.xlabel('Longevity (days)')
plt.ylabel('Cumulative proportion')
plt.title('Longevity: ECDF')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(d.loc[d['label']==1,'Longevity'],
                          d.loc[d['label']==0,'Longevity'],
                          alternative='two-sided')

def cliffs_delta(x, y):
    x = np.asarray(x); y = np.asarray(y)
    rank = stats.rankdata(np.concatenate([x, y]))
    rx = rank[:len(x)]
    A = (rx.mean() - (len(x)+1)/2) / len(y) + 0.5
    return 2*A - 1

delta = cliffs_delta(d.loc[d['label']==1,'Longevity'],
                     d.loc[d['label']==0,'Longevity'])
mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")
print(f"Cliff's delta = {delta:.3f} ({mag} effect)")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

d = df.copy()
d = d[d['Annotation'].isin([1, 2, 3])].copy()
d['label'] = d['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)  # 1 = collusive, 0 = genuine

d = d.dropna(subset=['Tweet_steadiness'])

viz = d.copy()
low, high = viz['Tweet_steadiness'].quantile([0.01, 0.99])
viz['Tweet_steadiness_clipped'] = viz['Tweet_steadiness'].clip(lower=low, upper=high)

print("\nSummary Statistics (Tweet_steadiness):")
print(
    d.groupby('label')['Tweet_steadiness']
    .describe()
    .rename(index={0: "Genuine", 1: "Collusive"})
)

plt.figure(figsize=(6,4))
plt.boxplot([
    d[d['label']==0]['Tweet_steadiness'],
    d[d['label']==1]['Tweet_steadiness']
], tick_labels=['Genuine','Collusive'], showfliers=False)
plt.ylabel('Tweet_steadiness')
plt.title('Tweet Steadiness: Distribution Summary Plot')
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Tweet_steadiness_clipped'], bins=40, alpha=0.6, label='Genuine')
plt.hist(viz[viz['label']==1]['Tweet_steadiness_clipped'], bins=40, alpha=0.6, label='Collusive')
plt.xlabel('Tweet_steadiness')
plt.ylabel('Density')
plt.title('Tweet Steadiness: Distribution')
plt.legend()
plt.show()

def ecdf(values):
    vals = np.sort(values)
    return vals, np.arange(1, len(vals)+1) / len(vals)

v_g, y_g = ecdf(d[d['label']==0]['Tweet_steadiness'])
v_c, y_c = ecdf(d[d['label']==1]['Tweet_steadiness'])

plt.figure(figsize=(6,4))
plt.plot(v_g, y_g, label='Genuine')
plt.plot(v_c, y_c, label='Collusive')
plt.xlabel('Tweet_steadiness')
plt.ylabel('Cumulative Proportion')
plt.title('Tweet Steadiness: ECDF')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(
    d[d['label']==1]['Tweet_steadiness'],
    d[d['label']==0]['Tweet_steadiness'],
    alternative='two-sided'
)
print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

d = df.copy()
d = d[d['Annotation'].isin([1, 2, 3])].copy()
d['label'] = d['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)  # 1 = collusive, 0 = genuine

d = d.dropna(subset=['Tweets_per_day'])

viz = d.copy()
low, high = viz['Tweets_per_day'].quantile([0.01, 0.99])
viz['Tweets_per_day_clipped'] = viz['Tweets_per_day'].clip(lower=low, upper=high)

print("\nSummary Statistics (Tweets_per_day):")
print(
    d.groupby('label')['Tweets_per_day']
    .describe()
    .rename(index={0: "Genuine", 1: "Collusive"})
)

plt.figure(figsize=(6,4))
plt.boxplot([
    d[d['label']==0]['Tweets_per_day'],
    d[d['label']==1]['Tweets_per_day']
], tick_labels=['Genuine','Collusive'], showfliers=False)
plt.ylabel('Tweets_per_day')
plt.title('Tweets per Day: Distribution Summary Plot')
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Tweets_per_day_clipped'], bins=40, alpha=0.6, label='Genuine')
plt.hist(viz[viz['label']==1]['Tweets_per_day_clipped'], bins=40, alpha=0.6, label='Collusive')
plt.xlabel('Tweets_per_day')
plt.ylabel('Density')
plt.title('Tweets per Day: Distribution')
plt.legend()
plt.show()

def ecdf(values):
    vals = np.sort(values)
    return vals, np.arange(1, len(vals)+1) / len(vals)

v_g, y_g = ecdf(d[d['label']==0]['Tweets_per_day'])
v_c, y_c = ecdf(d[d['label']==1]['Tweets_per_day'])

plt.figure(figsize=(6,4))
plt.plot(v_g, y_g, label='Genuine')
plt.plot(v_c, y_c, label='Collusive')
plt.xlabel('Tweets_per_day')
plt.ylabel('Cumulative proportion')
plt.title('Tweets per Day: ECDF')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(
    d[d['label']==1]['Tweets_per_day'],
    d[d['label']==0]['Tweets_per_day'],
    alternative='two-sided'
)
print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Twitter Collusion Dataset 1.csv")

df = df[df["Annotation"].isin([1, 2, 3])].copy()
df["label"] = df["Annotation"].apply(lambda x: 1 if x in [1, 2] else 0)  # 1=Collusive, 0=Genuine

features = [
    "Botometer_score",
    "Direct_mentions_per_tweet",
    "Longevity",
    "Tweet_steadiness",
    "Tweets_per_day",
]

means = df.groupby("label")[features].mean()

mins = means.min()
maxs = means.max()
scaled = (means - mins) / (maxs - mins + 1e-12)

vals_genuine   = scaled.loc[0].values
vals_collusive = scaled.loc[1].values

labels = features
N = len(labels)

angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]
vals_genuine   = np.r_[vals_genuine,   vals_genuine[:1]]
vals_collusive = np.r_[vals_collusive, vals_collusive[:1]]

c_genuine   = "#4AA9FF"  # blue
c_collusive = "#E0A300"  # orange

plt.figure(figsize=(9, 7.5))
ax = plt.subplot(111, polar=True)

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

ax.set_xticks(np.deg2rad(np.linspace(0, 360, N, endpoint=False)))
ax.set_xticklabels(labels, fontsize=11)

ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#7f7f7f")
ax.grid(color="#d3d3d3", linewidth=1)

ax.plot(angles, vals_genuine, color=c_genuine, linewidth=2.8, marker="o", label="Genuine")
ax.fill(angles, vals_genuine, color=c_genuine, alpha=0.28)

ax.plot(angles, vals_collusive, color=c_collusive, linewidth=2.8, marker="o", label="Collusive")
ax.fill(angles, vals_collusive, color=c_collusive, alpha=0.28)

ax.set_title("Behavioral Radar Plot: Genuine vs Collusive Users", pad=40, fontsize=16)
leg = ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.15), frameon=True)
leg.get_frame().set_linewidth(0.0)

plt.tight_layout()
plt.savefig("behavioral_radar_genuine_vs_collusive.png", dpi=300)
plt.show()
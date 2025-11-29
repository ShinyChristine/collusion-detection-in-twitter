# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df['Annotation'].isin([1, 2, 3])].copy()
if 'label' not in df.columns:
    df['label'] = df['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)

df = df.dropna(subset=['Botometer_score'])
df = df[np.isfinite(df['Botometer_score'])]

viz = df.copy()
q1, q99 = viz['Botometer_score'].quantile([0.01, 0.99])
viz['Botometer_score_clipped'] = viz['Botometer_score'].clip(q1, q99)

print("\nSummary (Botometer_score):")
print(df.groupby('label')['Botometer_score']
        .describe()[['count','mean','50%','std','min','max']]
        .rename(index={0:'Genuine',1:'Collusive'}))

plt.figure(figsize=(6,4))
plt.boxplot(
    [df.loc[df['label']==0,'Botometer_score'],
     df.loc[df['label']==1,'Botometer_score']],
    showfliers=False
)
plt.xticks([1, 2], ['Genuine', 'Collusive'])
plt.title("Botometer Score: Distribution Summary Plot")
plt.ylabel("Botometer_score")
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Botometer_score_clipped'], bins=40, alpha=0.6, density=True, label='Genuine')
plt.hist(viz[viz['label']==1]['Botometer_score_clipped'], bins=40, alpha=0.6, density=True, label='Collusive')
plt.title("Botometer Score: Distribution")
plt.xlabel("Botometer_score")
plt.ylabel("Density")
plt.legend()
plt.show()

def ecdf(a):
    x = np.sort(a)
    y = np.arange(1, len(x)+1)/len(x)
    return x, y

xg, yg = ecdf(df.loc[df['label']==0,'Botometer_score'])
xc, yc = ecdf(df.loc[df['label']==1,'Botometer_score'])

plt.figure(figsize=(6,4))
plt.plot(xg, yg, label='Genuine')
plt.plot(xc, yc, label='Collusive')
plt.title("Botometer Score: ECDF")
plt.xlabel("Botometer_score")
plt.ylabel("Cumulative proportion")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(
    df.loc[df['label']==1,'Botometer_score'],
    df.loc[df['label']==0,'Botometer_score'],
    alternative='two-sided'
)

def cliffs_delta(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    rank = stats.rankdata(np.concatenate([x, y]))
    rx = rank[:len(x)]
    A = (rx.mean() - (len(x)+1)/2) / len(y) + 0.5
    return 2*A - 1

delta = cliffs_delta(
    df.loc[df['label']==1,'Botometer_score'],
    df.loc[df['label']==0,'Botometer_score']
)

mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U: U={u:.0f}, p={p:.3e}")
print(f"Cliff's delta: {delta:.3f} ({mag} effect)")

# %%

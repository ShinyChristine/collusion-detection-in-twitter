# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df['Annotation'].isin([1, 2, 3])].copy()
df['label'] = df['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)

df = df.dropna(subset=['Longevity'])
df = df[np.isfinite(df['Longevity'])]

viz = df.copy()
q1, q99 = viz['Longevity'].quantile([0.01, 0.99])
viz['Longevity_clipped'] = viz['Longevity'].clip(q1, q99)

print("\nSummary Statistics (Longevity):")
print(df.groupby('label')['Longevity']
      .describe()[['count','mean','50%','std','min','max']]
      .rename(index={0:"Genuine",1:"Collusive"}))

plt.figure(figsize=(6,4))
plt.boxplot(
    [df[df['label']==0]['Longevity'],
     df[df['label']==1]['Longevity']],
    showfliers=False
)
plt.xticks([1, 2], ['Genuine', 'Collusive'])
plt.ylabel('Longevity (days)')
plt.title('Longevity: Distribution Summary Plot')
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Longevity_clipped'], bins=40, alpha=0.6, density=True, label='Genuine')
plt.hist(viz[viz['label']==1]['Longevity_clipped'], bins=40, alpha=0.6, density=True, label='Collusive')
plt.xlabel('Longevity (days)')
plt.ylabel('Count')
plt.title('Longevity: Distribution')
plt.legend()
plt.show()

def ecdf(a):
    x = np.sort(a)
    y = np.arange(1, len(x)+1) / len(x)
    return x, y

xg, yg = ecdf(df[df['label']==0]['Longevity'])
xc, yc = ecdf(df[df['label']==1]['Longevity'])

plt.figure(figsize=(6,4))
plt.plot(xg, yg, label='Genuine')
plt.plot(xc, yc, label='Collusive')
plt.xlabel('Longevity (days)')
plt.ylabel('Cumulative proportion')
plt.title('Longevity: ECDF')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

u, p = stats.mannwhitneyu(
    df[df['label']==1]['Longevity'],
    df[df['label']==0]['Longevity'],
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
    df[df['label']==1]['Longevity'],
    df[df['label']==0]['Longevity']
)

mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")
print(f"Cliff's delta = {delta:.3f} ({mag} effect)")
# %%

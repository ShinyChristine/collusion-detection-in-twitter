# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df['Annotation'].isin([1, 2, 3])].copy()
df['label'] = df['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)

df = df.dropna(subset=['Tweets_per_day'])

viz = df.copy()
low, high = viz['Tweets_per_day'].quantile([0.01, 0.99])
viz['Tweets_per_day_clipped'] = viz['Tweets_per_day'].clip(lower=low, upper=high)

print("\nSummary Statistics (Tweets_per_day):")
print(
    df.groupby('label')['Tweets_per_day']
    .describe()
    .rename(index={0: "Genuine", 1: "Collusive"})
)

plt.figure(figsize=(6,4))
plt.boxplot(
    [df[df['label']==0]['Tweets_per_day'],
     df[df['label']==1]['Tweets_per_day']],
    showfliers=False
)
plt.xticks([1, 2], ['Genuine', 'Collusive'])
plt.ylabel('Tweets_per_day')
plt.title('Tweets per Day: Distribution Summary Plot')
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['Tweets_per_day_clipped'], bins=40, alpha=0.6, label='Genuine')
plt.hist(viz[viz['label']==1]['Tweets_per_day_clipped'], bins=40, alpha=0.6, label='Collusive')
plt.xlabel('Tweets_per_day')
plt.ylabel('Count')
plt.title('Tweets per Day: Distribution')
plt.legend()
plt.show()

def ecdf(values):
    vals = np.sort(values)
    return vals, np.arange(1, len(vals)+1) / len(vals)

v_g, y_g = ecdf(df[df['label']==0]['Tweets_per_day'])
v_c, y_c = ecdf(df[df['label']==1]['Tweets_per_day'])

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
    df[df['label']==1]['Tweets_per_day'],
    df[df['label']==0]['Tweets_per_day'],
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
    df[df['label']==1]['Tweets_per_day'],
    df[df['label']==0]['Tweets_per_day']
)

mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")
print(f"Cliff's delta = {delta:.3f} ({mag} effect)")
# %%

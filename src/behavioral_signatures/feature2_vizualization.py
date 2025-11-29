# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

df = df[df['Annotation'].isin([1, 2, 3])].copy()
df['label'] = df['Annotation'].apply(lambda x: 1 if x in [1, 2] else 0)

df = df.dropna(subset=['Direct_mentions_per_tweet'])

viz = df.copy()
low, high = viz['Direct_mentions_per_tweet'].quantile([0.01, 0.99])
viz['DMT_clipped'] = viz['Direct_mentions_per_tweet'].clip(lower=low, upper=high)

print("\nSummary Statistics (Direct_mentions_per_tweet):")
print(df.groupby('label')['Direct_mentions_per_tweet']
        .describe()
        .rename(index={0: "Genuine", 1: "Collusive"}))

plt.figure(figsize=(6,4))
plt.boxplot(
    [df[df['label']==0]['Direct_mentions_per_tweet'],
     df[df['label']==1]['Direct_mentions_per_tweet']],
    showfliers=False
)
plt.xticks([1, 2], ['Genuine', 'Collusive'])
plt.title("Direct Mentions per Tweet: Distribution Summary Plot")
plt.ylabel("Direct_mentions_per_tweet")
plt.show()

plt.figure(figsize=(7,4))
plt.hist(viz[viz['label']==0]['DMT_clipped'], bins=35, alpha=0.6, label='Genuine')
plt.hist(viz[viz['label']==1]['DMT_clipped'], bins=35, alpha=0.6, label='Collusive')
plt.title("Direct Mentions per Tweet: Distribution")
plt.xlabel("Direct_mentions_per_tweet")
plt.ylabel("Count")
plt.legend()
plt.show()

def ecdf(values):
    vals = np.sort(values)
    return vals, np.arange(1, len(vals)+1) / len(vals)

v_g, y_g = ecdf(df[df['label']==0]['Direct_mentions_per_tweet'])
v_c, y_c = ecdf(df[df['label']==1]['Direct_mentions_per_tweet'])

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
    df[df['label']==1]['Direct_mentions_per_tweet'],
    df[df['label']==0]['Direct_mentions_per_tweet'],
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
    df[df['label']==1]['Direct_mentions_per_tweet'],
    df[df['label']==0]['Direct_mentions_per_tweet']
)

mag = ("negligible" if abs(delta)<0.147 else
       "small" if abs(delta)<0.33 else
       "medium" if abs(delta)<0.474 else "large")

print(f"\nMann–Whitney U = {u:.2f}, p = {p:.3e}")
print(f"Cliff's delta = {delta:.3f} ({mag} effect)")

# %%

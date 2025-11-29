# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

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
plt.show()
# %%

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'C:\Users\Danny\Downloads\Collusion_Detection\data\Twitter Collusion Dataset 1.csv')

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
# %%
Behavioral Analysis of Collusive and Genuine Users on Twitter - 
A Data-Driven Study with Semi-Supervised Pseudo-Labeling

Overview
This project analyzes behavioral differences between four categories of Twitter users — Bots, Freemium Collusive, Premium Collusive, and Genuine users.
The goal is to identify behavioral signatures that distinguish collusive accounts from genuine users and use these insights to develop a semi-supervised pseudo-labeling algorithm that reduces dependency on manual annotation.
The analysis is based on the ABOME dataset, which contains artificially boosted online activity across multiple platforms.

Dataset Description
The dataset consists of real Twitter users labeled into four groups:
Bot (0)
Freemium Collusive (1)
Premium Collusive (2)
Genuine User (3)
Each user is described through behavioral metrics such as activity rates, longevity, interaction patterns, and automated behavior indicators.
These labels enable comparative behavioral analysis and support the design of the pseudo-labeling method.

Repository Structure
Collusion_Detection/
│
├── data/
│   └── Twitter Collusion Dataset 1.csv
│
├── src/
│   ├── behavioral_analysis/
│   ├── behavioral_signatures/
│   └── pseudo_labelling/
│
└── notebooks/
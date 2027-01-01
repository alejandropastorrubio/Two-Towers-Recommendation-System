# Two towers: what do you recommend to someone you have never met?

**A recommender system for anime, built on 6.3 million ratings, and three ways to welcome a new user.** Built in JAX and Flax, with a [four-page paper](TwoTowerRecommendationSystem.pdf). Radboud University, December 2024.

A recommender is at its best with people it knows. The interesting problem is everyone else: the person who arrives with three ratings, and the person who arrives with none. This project trains one model and then compares what to do in each case.

```mermaid
flowchart LR
    U["Who is asking?"] --> A["Someone from training"]
    U --> B["New, with some ratings"]
    U --> C["New, with none"]
    A --> A1["Use the position the model learned for them"]
    B --> B1["Average what they liked,<br/>then look around that point"]
    B --> B2["Find the nearest of 150 groups,<br/>then take its best titles"]
    C --> C1["Recommend what is popular<br/>and well rated"]
```

## The idea of two towers

The model has two halves, or towers. One places each user at a point in a 32-dimensional space, and the other does the same for each anime. To predict a rating, it multiplies the two points and adds up the result.

That split has a useful consequence: **the anime have a position even when the user does not.** A newcomer who loved three titles can be placed near those three, with no retraining.

## Two ways to place a newcomer

We kept 500 users out of the training. For each one tested, half of their ratings place them in the space, and the other half checks the recommendations.

| Ten recommendations per user | Hits among the ten (Precision@10) | Hits near the top (MAP) | Order (NDCG) | Distances to compute |
|---|---:|---:|---:|---:|
| Weighted average: compare with every anime | 0.0148 | **0.0803** | 0.0920 | 9,926 |
| Clusters (k-means): compare with 150 groups | **0.0254** | 0.0560 | 0.0911 | **150** |

**Neither one wins.** Clusters find more hits with 66 times fewer comparisons. The weighted average puts its hits closer to the top, and it needs no groups prepared in advance, which helps when the catalogue changes often. The 66 times is a count of comparisons, not a measured speed. Timed once each on three users, clusters were faster for two and took the same for the third.

The scores look low because they are strict: a recommendation counts only if that person had already rated that exact title, out of almost 10,000. A good suggestion they had never seen counts as a miss.

## Read it

- [The paper](TwoTowerRecommendationSystem.pdf): four pages, from the model to the trade-offs
- [`Training.ipynb`](Training.ipynb): cleans the data and trains the two towers, with the error after each of the 35 epochs
- [`Testing.ipynb`](Testing.ipynb): the three kinds of user, the choice of 150 groups, every number above, and a test that asks GPT-3.5 to judge the recommendations

Both notebooks keep their outputs, so you can follow them on GitHub without running anything.

## Run it

The notebooks were written for Google Colab and a shared Drive folder, so they need two changes:

1. Download `anime.csv` and `rating.csv` from the [anime ratings dataset on Kaggle](https://www.kaggle.com/code/hasibalmuzdadid/anime-ratings-analysis-recommender-system/notebook) into `data/`. They are not in this repository.
2. Remove the cells that mount Google Drive. Run `Training.ipynb` first, because it writes the files that `Testing.ipynb` reads.

The trained model (`model_outputs.pkl`) and the 500 users kept apart are already in [`data/`](data).

## Authors

Marcel Fernández ([u198734](https://github.com/u198734)), Alejandro Pastor Rubio ([alejandropastorrubio](https://github.com/alejandropastorrubio)) and [Xuezheng Zhang](https://github.com/Xuezheng-Zhang).

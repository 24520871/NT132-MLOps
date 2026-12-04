Datasets used by the four use cases (details: docs/USECASES.md).

Committed to git (licences allow redistribution), so a fresh clone / pull can train right away:
- WA_Fn-UseC_-Telco-Customer-Churn.csv   churn: Kaggle blastchar/telco-customer-churn (~1 MB)
- creditcard.csv.gz                       fraud: OpenML 1597 = Kaggle mlg-ulb/creditcardfraud
                                          (284,807 rows; gzip because the raw CSV is 150 MB, over
                                          GitHub's 100 MB limit; pandas reads .csv.gz directly)
- movielens/ratings.csv, movies.csv       recsys: GroupLens ml-latest-small; its README.txt (usage
                                          licence) must stay next to the data when redistributed

NOT committed (Kaggle competition data, the repo is public) - download it yourself:
- store_item_demand_train.csv             forecast: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data
                                          (log in, accept the rules, download train.csv, rename it)

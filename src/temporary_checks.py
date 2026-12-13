import pandas as pd

m = pd.read_csv("results/forecast_metrics.csv", index_col=0)
print(m.filter(like="hit").round(3).T)
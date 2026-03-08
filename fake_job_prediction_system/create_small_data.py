import pandas as pd
df = pd.read_csv('dataset/DataSet.csv')
df.head(200).to_csv('dataset/small_dataset.csv', index=False)

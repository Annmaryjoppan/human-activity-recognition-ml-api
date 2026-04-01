import pandas as pd

def save_csv(data, path):
    pd.DataFrame(data).to_csv(path, index=False)
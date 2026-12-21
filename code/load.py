import pandas as pd, numpy as np
D="/mnt/user-data/uploads/Noise audit ISM"
def load():
    df=pd.read_csv(f"{D}/Attention study/data/scores_long.csv")
    fam=pd.read_csv(f"{D}/Experiments and results/results/exploratory/crossed_scores_20261019/agreement_with_qualified.csv")[['model','family','qualified']]
    rel=pd.read_csv(f"{D}/Experiments and results/results/exploratory/relief_criterion_20261024/relief.csv")
    return df,fam,rel

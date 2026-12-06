"""Regenerate the synthetic PR4/PR5 data using requirements-local.txt."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import make_classification
X,y=make_classification(n_samples=10000,n_features=24,n_informative=8,n_redundant=4,weights=[.75,.25],flip_y=.035,class_sep=.85,random_state=42)
df=pd.DataFrame(X,columns=[f'f{i:02}' for i in range(24)])
df['label']=y
p=Path(__file__).resolve().parents[1]/'data/dataset.csv'
df.to_csv(p,index=False,float_format='%.17g',lineterminator='\n')

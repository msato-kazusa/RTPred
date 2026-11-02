import pandas as pd
import os
import pickle
import sys

# Load Data
MlInputFile = sys.argv[1]
modelFile = sys.argv[2]

dataset = pd.read_csv(MlInputFile)

X = dataset.iloc[:, 1:]
cids = dataset['CID']

# Load Model
with open(modelFile, 'rb') as f:
    model = pickle.load(f)

# Inference 
y_preds = model.predict(X)

# Output
output = []
output.append('\t'.join(['Compound ID', 'Predicted RT (s)']))
for cid, predRt in zip(cids, y_preds):
    print(f'{cid:<8} {predRt:.1f} sec')
    output.append(f'{cid}\t{predRt:.4f}')

with open('PredictedRT.txt', 'w') as f:
    f.write('\n'.join(output))

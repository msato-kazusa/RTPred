# Data
import pandas as pd
import numpy as np

# Machine learning
import optuna
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, mean_absolute_percentage_error
from scipy import stats

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Standard library
import os
import pickle
import plotly.graph_objects as go
import sys

import warnings
warnings.simplefilter(action='ignore')


random_state = 42

#
# Data
#
MlInputFile = sys.argv[1]
RTFile = sys.argv[2]

targets = pd.read_csv(RTFile, delimiter='\t', header=None, names=['CID', 'RT'])
features = pd.read_csv(MlInputFile)

while True:
    unit = input('Define Unit of Retention Times:\n1: Minute\n2: Second\n> ')

    if unit == '1':
        targets['RT'] = targets['RT'] * 60.0
        break
    elif unit == '2':
        break

dataset = pd.merge(targets, features)

X = dataset.iloc[:, 2:]
y = dataset['RT']
cids = dataset['CID']


#
# GPR with Optuna
#
def objective(trial):
    
    length_scale_bounds = (1e-4, 1e4)
    length_scale_init = trial.suggest_float(
        'length_scale_init', 1e-1, 1e2, log=True
    )
    length_scale = np.array([length_scale_init] * len(X.columns))

    kernel =  ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=length_scale, length_scale_bounds=length_scale_bounds)
    alpha = trial.suggest_float('alpha', 1e-5, 1e0, log=True)
    n_restarts_optimizer = trial.suggest_int('n_restarts_optimizer', 0, 5)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            n_restarts_optimizer=n_restarts_optimizer,
            normalize_y=True,
            random_state=random_state,))
    ])

    scores = cross_val_score(pipeline, X, y, cv=10, n_jobs=-1, scoring='neg_root_mean_squared_error')

    return scores.mean() * -1.0

study = optuna.create_study(direction='minimize', sampler=optuna.samplers.CmaEsSampler(seed=random_state))
study.optimize(objective, n_trials=1000)

print(f'Best trial score: {study.best_value}')
print('Best parameters:')
for key, value in study.best_params.items():
    print(f'    {key}: {value}')

#
# Reconstruct model using best hyperparemeters
#
length_scale = np.array([study.best_params['length_scale_init']] * len(X.columns))
length_scale_bounds = (1e-4, 1e4)

kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=length_scale, length_scale_bounds=length_scale_bounds)

best_model = Pipeline([
    ('scaler', StandardScaler()),
    ('gpr', GaussianProcessRegressor(
        kernel=kernel,
        alpha=study.best_params['alpha'],
        n_restarts_optimizer=study.best_params['n_restarts_optimizer'],
        normalize_y=True,
        random_state=random_state,
        ),
    ),
])


#
# Validation 
#
loo = LeaveOneOut()
y_pred = cross_val_predict(best_model, X, y, cv=loo, n_jobs=-1)

# calculate metrics
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mape = mean_absolute_percentage_error(y, y_pred)
r2 = r2_score(y, y_pred)
spearman = stats.spearmanr(y, y_pred).correlation

rtRange = np.max(y) - np.min(y)

nmae = mae / rtRange
nrmse = rmse / rtRange

print(f'MAE: {mae:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'MAPE: {mape:.4f}')
print(f'R2: {r2:.4f}')
print(f'nMAE: {nmae:.4f}')
print(f'nRMSE: {nrmse:.4f}')
print(f'Spearman: {spearman:.4f}')

# Plot
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=y,
    y=y_pred,
    mode='markers',
    text=cids,
    showlegend=False,
    hovertemplate='Obs. : %{x:.0f}<br>Pred.: %{y:.0f}<br>ID: %{text}<extra></extra>'
))

max_val = max(max(y), max(y_pred)) * 1.1
fig.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=max_val,
    y1=max_val,
    line=dict(color="Red", width=2, dash="dash"),
    layer="below",
)

fig.add_annotation(
        x=0.05, 
        y=0.95,
        xref='paper',
        yref='paper',

        text='MAE:<br>RMSE:<br>MAPE:<br>R<sup>2</sup>:',
        align='left',
        font=dict(
            size=20,
        ),
        showarrow=False,
        )
fig.add_annotation(
        x=0.05, 
        y=0.95,
        xref='paper',
        yref='paper',
                    
        text='            {:.3f} sec ({:.3f})<br>            {:.3f} sec ({:.3f})<br>            {:.1%}<br>            {:.3f}'.format(mae, nmae, rmse, nrmse, mape, r2),
        align='left',
        font=dict(
            size=20,
        ),
        showarrow=False,
        )

fig.update_layout(
    xaxis=dict(
        title=dict(
            text='R.T. Measured (sec)',
            font=dict(
                size=18,
            ),
        ),
        range=[0, max_val],
    ),
    yaxis=dict(
        title=dict(
            text='R.T. Predicted (sec)',
            font=dict(
                size=18,
            ),
        ),
        range=[0, max_val],
    ),
)

fig.write_html(f'GPR_ValidationPlot_{'.'.join(os.path.basename(RTFile).split('.')[:-1])}.html')

#
# Final model training
#
best_model.fit(X, y)

with open(f'GPR_Model_{'.'.join(os.path.basename(RTFile).split('.')[:-1])}.pkl', 'wb') as f:
    pickle.dump(best_model, f)
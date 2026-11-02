# Data
import pandas as pd
import numpy as np

# Machine learning
import optuna
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, mean_absolute_percentage_error
from scipy import stats

from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

# Standard library
import os
import pickle
import plotly.graph_objects as go
import sys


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
# SVR with Optuna
#
def objective(trial):

    c_weight = trial.suggest_float('C', 1e-2, 1e2, log=True)
    c_gamma = trial.suggest_float('gamma', 1e-4, 1e0, log=True)
    epsilon = trial.suggest_float('epsilon', 1e-4, 5e-1, log=True)

    feature_pipeline = Pipeline(
        [('scaler', StandardScaler())]
    )

    reg = SVR(C=c_weight, gamma=c_gamma, epsilon=epsilon, kernel='rbf')

    model_with_target_scaler = TransformedTargetRegressor(
        regressor = reg,
        transformer = StandardScaler()
    )

    pipeline = Pipeline([
        ('features', feature_pipeline),
        ('model', model_with_target_scaler),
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
feature_pipeline = Pipeline(
    [('scaler', StandardScaler())]
)

reg = SVR(kernel='rbf', **study.best_params)

model_with_target_scaler = TransformedTargetRegressor(
    regressor = reg,
    transformer = StandardScaler()
)

best_model = Pipeline([
    ('features', feature_pipeline),
    ('model', model_with_target_scaler),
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

fig.write_html(f'SVR_ValidationPlot_{'.'.join(os.path.basename(RTFile).split('.')[:-1])}.html')

#
# Final model training
#
best_model.fit(X, y)

with open(f'SVR_Model_{'.'.join(os.path.basename(RTFile).split('.')[:-1])}.pkl', 'wb') as f:
    pickle.dump(best_model, f)
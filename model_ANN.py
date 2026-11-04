# -*- coding: utf-8 -*-
"""WaterSeek ANN regression with Mini-batch training and Optuna tuning."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = r'E:\dm\R1_data\data_featured_去冗余_knn插补.xlsx'
RESULT_PATH = r'E:\dm\result\ann.xlsx'
MODEL_PATH = r'E:\dm\result\ann_model.pth'
TARGET = 'rate_constant(/min)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Regressor(nn.Module):
    def __init__(self, inputs, width, depth, dropout):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(dropout)])
            inputs = width
        layers.append(nn.Linear(inputs, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)


def fit(x, y, p, epochs, seed, batch_size=64, validation=None):
    """Mini-batch training; validation loss selects best epoch."""
    seed_all(seed)
    model = Regressor(x.shape[1], p['width'], p['depth'], p['dropout']).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=p['lr'], weight_decay=p['weight_decay']
    )
    # Retain the original learning-rate schedule in units of epochs.
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=200, gamma=0.65
    )
    xt, yt = tensor(x), tensor(np.asarray(y).reshape(-1, 1))
    if validation is not None:
        xv = tensor(validation[0])
        yv = tensor(np.asarray(validation[1]).reshape(-1, 1))

    best_loss, best_epoch, state = float('inf'), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(xt), device=DEVICE)
        for start in range(0, len(xt), batch_size):
            ids = indices[start:start + batch_size]
            xb, yb = xt[ids], yt[ids]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            train_loss = nn.functional.mse_loss(model(xt), yt).item()
            val_loss = (
                nn.functional.mse_loss(model(xv), yv).item()
                if validation is not None else None
            )
        history.append({
            'epoch': epoch,
            'train_mse_scaled': train_loss,
            'val_mse_scaled': val_loss
        })
        if validation is not None:
            if not np.isfinite(val_loss):
                raise FloatingPointError('Non-finite validation loss encountered')
            if val_loss < best_loss - 1e-7:
                best_loss, best_epoch = val_loss, epoch
                state = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= 100:
                break
    if validation is not None:
        model.load_state_dict(state)
    else:
        best_epoch = epochs
    return model, best_epoch, history


def predict(model, x, ys):
    model.eval()
    with torch.no_grad():
        pred = model(tensor(x)).cpu().numpy()
    return ys.inverse_transform(pred).ravel()


def metrics(y, pred):
    return {
        'r2': float(r2_score(y, pred)),
        'rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'mae': float(mean_absolute_error(y, pred))
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(DATA_PATH))
    parser.add_argument('--result', type=Path, default=Path(RESULT_PATH))
    parser.add_argument('--model', type=Path, default=Path(MODEL_PATH))
    parser.add_argument('--output', type=Path, default=Path(RESULT_PATH).parent / 'ann_details')
    parser.add_argument('--trials', type=int, default=60)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=137)
    scaling = parser.add_mutually_exclusive_group()
    scaling.add_argument('--no-target-scaling', dest='no_target_scaling', action='store_true')
    scaling.add_argument('--target-scaling', dest='no_target_scaling', action='store_false')
    parser.set_defaults(no_target_scaling=True)
    args = parser.parse_args()
    if min(args.trials, args.epochs, args.batch_size) < 1:
        parser.error('trials, epochs and batch-size must be positive')

    torch.set_num_threads(4)
    seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'Device: {DEVICE}; batch size: {args.batch_size}', flush=True)
    df = pd.read_excel(args.data)
    if TARGET not in df.columns:
        raise KeyError(f'Missing target: {TARGET}')
    df = df.loc[df[TARGET].notna()].copy()
    x = df.drop(
        columns=[TARGET, 'source', 'group', 'processing time (s)', 'cathode_area(cm2)'],
        errors='ignore'
    ).apply(pd.to_numeric, errors='raise')
    x = x.replace([np.inf, -np.inf], np.nan)
    if not x.columns.is_unique:
        raise ValueError('Duplicate feature names')

    no_scale_prefixes = ('maccs_', 'anode_', 'cathode_', 'electrolyte_')
    continuous_exceptions = {
        'anode_area(cm2)', 'cathode_area(cm2)',
        'electrolyte_concentration(mM)'
    }
    scale_indices = [
        i for i, col in enumerate(x.columns)
        if not col.startswith(no_scale_prefixes) or col in continuous_exceptions
    ]
    no_scale_columns = [
        col for col in x.columns
        if col.startswith(no_scale_prefixes) and col not in continuous_exceptions
    ]
    # Binary columns should contain only 0/1 values after imputation.
    for col in no_scale_columns:
        values = x[col].dropna().unique()
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f'Unscaled column is not binary: {col}')

    print(f'Standardized continuous features: {len(scale_indices)}; '
          f'unscaled binary features: {len(no_scale_columns)}', flush=True)
    y = pd.to_numeric(df[TARGET], errors='raise').to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError('Target contains non-finite values')
    print(f'Data shape: X{x.shape}, y{y.shape}', flush=True)

    train_ids, test_ids = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=args.seed
    )
    fit_ids, val_ids = train_test_split(
        train_ids, test_size=0.2, random_state=args.seed
    )

    def prepare(rows):
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        scaler = ColumnTransformer(
            [('continuous', StandardScaler(), scale_indices)],
            remainder='passthrough'
        )
        ys = StandardScaler(
            with_mean=not args.no_target_scaling,
            with_std=not args.no_target_scaling
        ).fit(y[rows, None])
        transformed = scaler.fit_transform(imputer.fit_transform(x.iloc[rows]))
        return imputer, scaler, ys, transformed.astype(np.float32)

    imputer, scaler, ys, xf = prepare(fit_ids)
    xv = scaler.transform(imputer.transform(x.iloc[val_ids])).astype(np.float32)
    yf = ys.transform(y[fit_ids, None]).ravel()
    yv = ys.transform(y[val_ids, None]).ravel()

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=args.seed)
    )

    def objective(trial):
        p = {
            'width': trial.suggest_categorical('width', [64, 128, 256, 512]),
            'depth': trial.suggest_int('depth', 1, 4),
            'dropout': trial.suggest_categorical('dropout', [0.0, 0.01, 0.02, 0.05, 0.1]),
            'lr': trial.suggest_float('lr', 5e-4, 3e-3, log=True),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        }
        fitted, epoch, _ = fit(
            xf, yf, p, args.epochs, args.seed,
            batch_size=args.batch_size, validation=(xv, yv)
        )
        trial.set_user_attr('best_epoch', epoch)
        score = r2_score(y[val_ids], predict(fitted, xv, ys))
        print(f'Trial {trial.number}: validation R2={score:.5f}, epoch={epoch}', flush=True)
        return score

    study.enqueue_trial({
        'width': 256, 'depth': 3, 'dropout': 0.0,
        'lr': 0.001, 'weight_decay': 1e-5
    })
    study.optimize(objective, n_trials=args.trials)
    p = study.best_params
    epochs = study.best_trial.user_attrs['best_epoch']
    print(f'Best validation R2: {study.best_value:.5f}; best epoch: {epochs}', flush=True)

    imputer, scaler, ys, xtrain = prepare(train_ids)
    model, _, history = fit(
        xtrain, ys.transform(y[train_ids, None]).ravel(),
        p, epochs, args.seed, batch_size=args.batch_size
    )
    xtest = scaler.transform(imputer.transform(x.iloc[test_ids])).astype(np.float32)
    train_pred = predict(model, xtrain, ys)
    test_pred = predict(model, xtest, ys)
    report = {
        'train': metrics(y[train_ids], train_pred),
        'test': metrics(y[test_ids], test_pred),
        'validation_r2': float(study.best_value),
        'params': p,
        'refit_epochs': int(epochs),
        'batch_size': args.batch_size,
        'seed': args.seed,
        'rows': len(y),
        'features': x.shape[1],
        'unscaled_columns': no_scale_columns,
        'preprocessing': 'continuous standardized; binary prefixes unchanged',
        'target_standardized': not args.no_target_scaling
    }
    (args.output / 'metrics.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8'
    )
    predictions = {}
    for name, rows, pred in [
        ('train', train_ids, train_pred), ('test', test_ids, test_pred)
    ]:
        predictions[name] = pd.DataFrame({
            'excel_row': df.index.to_numpy()[rows] + 2,
            'actual': y[rows],
            'prediction': pred,
            'residual': y[rows] - pred
        })
        predictions[name].to_csv(
            args.output / f'{name}_predictions.csv', index=False
        )
    pd.DataFrame(history).to_csv(args.output / 'refit_history.csv', index=False)
    study.trials_dataframe().to_csv(args.output / 'trials.csv', index=False)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.result, engine='openpyxl') as writer:
        predictions['train'].to_excel(writer, sheet_name='Train_Predictions', index=False)
        predictions['test'].to_excel(writer, sheet_name='Test_Predictions', index=False)
        pd.DataFrame([
            {'split': name, **report[name]} for name in ('train', 'test')
        ]).to_excel(writer, sheet_name='Metrics', index=False)
        pd.DataFrame([
            {'parameter': key, 'value': value}
            for key, value in {
                **p, 'refit_epochs': epochs,
                'batch_size': args.batch_size,
                'seed': args.seed,
                'target_standardized': not args.no_target_scaling,
                'validation_r2': study.best_value
            }.items()
        ]).to_excel(writer, sheet_name='Model_Info', index=False)
        pd.DataFrame(history).to_excel(writer, sheet_name='Loss_History', index=False)
        study.trials_dataframe().to_excel(
            writer, sheet_name='Optimization_Results', index=False
        )
    torch.save({
        'model_state_dict': model.cpu().state_dict(),
        'params': p,
        'feature_columns': list(x.columns),
        'imputer': imputer,
        'scaler': scaler,
        'target_scaler': ys,
        'report': report
    }, args.model)
    print(json.dumps(report, indent=2), flush=True)
    print(f'Results saved to: {args.result}\nModel saved to: {args.model}', flush=True)


if __name__ == '__main__':
    main()

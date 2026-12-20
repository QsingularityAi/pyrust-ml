"""Train a numeric booster locally and export a browser ensemble from an X/y NPZ."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


def xgb_node(tree):
    if 'leaf' in tree:
        return tree['leaf']
    children = {node['nodeid']: node for node in tree['children']}
    return [int(tree['split'][1:]), float(np.float32(tree['split_condition'])),
            xgb_node(children[tree['yes']]), xgb_node(children[tree['no']]), True]


def lgb_node(tree):
    if 'leaf_value' in tree:
        return tree['leaf_value']
    if tree['decision_type'] != '<=':
        raise ValueError('Expected a numeric split')
    return [tree['split_feature'], tree['threshold'],
            lgb_node(tree['left_child']), lgb_node(tree['right_child'])]


def cat_node(tree, scale, depth=0, index=0):
    splits = tree['splits'] or []
    if depth == len(splits):
        return scale * tree['leaf_values'][index]
    split = splits[depth]
    return [split['float_feature_index'], float(np.float32(split['border'])),
            cat_node(tree, scale, depth+1, index),
            cat_node(tree, scale, depth+1, index+(1 << depth))]


def train(engine, X, y, task='binary', rounds=30, depth=4):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Expected a finite feature matrix and target vector')
    binary = task == 'binary'
    if binary and set(y) != {0, 1}:
        raise ValueError('Encode binary targets as 0 and 1')
    if task not in ('binary', 'regression') or not 1 <= depth <= 12 or rounds < 1:
        raise ValueError('Invalid task, depth or rounds')
    base = 0
    if engine == 'xgboost':
        import xgboost as xgb
        model = (xgb.XGBClassifier if binary else xgb.XGBRegressor)(
            n_estimators=rounds, max_depth=depth, base_score=0.5 if binary else 0,
            learning_rate=0.15, random_state=17).fit(X,y)
        trees = [xgb_node(json.loads(t)) for t in model.get_booster().get_dump(dump_format='json')]
    elif engine == 'lightgbm':
        import lightgbm as lgb
        model = (lgb.LGBMClassifier if binary else lgb.LGBMRegressor)(
            n_estimators=rounds, max_depth=depth, learning_rate=0.15, random_state=17,
            verbosity=-1).fit(X,y)
        trees = [lgb_node(t['tree_structure']) for t in model.booster_.dump_model()['tree_info']]
    elif engine == 'catboost':
        import catboost as cat
        model = (cat.CatBoostClassifier if binary else cat.CatBoostRegressor)(
            iterations=rounds, depth=depth, learning_rate=0.15, random_seed=17,
            verbose=False, allow_writing_files=False).fit(X,y)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.json'
            model.save_model(str(path), format='json')
            raw = json.loads(path.read_text())
        scale, bias = raw['scale_and_bias']
        base = bias[0]
        trees = [cat_node(t, scale) for t in raw['oblivious_trees']]
    else:
        raise ValueError('Unknown engine')
    return model, dict(nFeatures=X.shape[1], engine=engine, task=task, base=base, trees=trees)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('engine', choices=['xgboost','lightgbm','catboost'])
    cli.add_argument('data', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--task', choices=['binary','regression'], default='binary')
    args = cli.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        _, spec = train(args.engine, data['X'], data['y'], args.task)
    args.output.write_text(json.dumps(spec, allow_nan=False))

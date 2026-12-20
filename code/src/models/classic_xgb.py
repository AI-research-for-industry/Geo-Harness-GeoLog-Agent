def build_xgb_regressor(n_estimators: int = 500, max_depth: int = 6, lr: float = 0.05):
    try:
        from xgboost import XGBRegressor
    except ImportError as e:
        raise SystemExit("缺少依赖 xgboost，请先安装：pip install xgboost") from e
    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
    )


def build_xgb_classifier(n_estimators: int = 500, max_depth: int = 6, lr: float = 0.05):
    try:
        from xgboost import XGBClassifier
    except ImportError as e:
        raise SystemExit("缺少依赖 xgboost，请先安装：pip install xgboost") from e
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        eval_metric="mlogloss",
    )


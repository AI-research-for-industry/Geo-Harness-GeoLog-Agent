from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


def build_rf_regressor(n_estimators: int = 300, max_depth=None):
    return RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1, random_state=42)


def build_rf_classifier(n_estimators: int = 300, max_depth=None):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1, random_state=42)


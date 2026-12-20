from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR, SVC


def build_svr_multioutput(C: float = 10.0, gamma: str = "scale"):
    return MultiOutputRegressor(SVR(C=C, gamma=gamma))


def build_svm_classifier(C: float = 10.0, gamma: str = "scale"):
    return SVC(C=C, gamma=gamma)


"""평가 하네스. 선별 지표(민감도 · 특이도)를 먼저 정의하고 같은 정의로 모든 조건을 잰다.

- 양성(1) = PD, 음성(0) = HC
- 민감도 = PD를 PD로 맞힌 비율, 특이도 = HC를 HC로 맞힌 비율
- 균형 정확도 = (민감도 + 특이도) / 2. 다수 클래스만 찍으면 0.5
- AUC는 임계값과 무관한 순위 지표
- 녹음 단위 평가는 한 사람당 녹음 1개라 화자 단위 분할과 같다
- 창 단위 평가는 같은 사람이 여러 창을 가져 화자 단위 분할(GroupKFold)을 따로 강제한다
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model(seed=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced",
                                            random_state=seed))


def scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    return {"sens": sens, "spec": spec, "bal_acc": (sens + spec) / 2, "auc": auc,
            "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp)}


def _usable(X):
    X = X.loc[:, X.notna().mean() >= 0.5]          # 절반 이상 NaN인 열은 버린다
    return X.loc[:, X.std(numeric_only=True) > 0]


def oof_proba(X, y, groups=None, n_splits=5, seed=0, grouped=True):
    """교차검증 바깥 예측 확률. grouped=False면 화자를 무시하고 섞는다(누수 재현용)."""
    X = _usable(X)
    p = np.full(len(y), np.nan)
    if grouped and groups is not None:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split = cv.split(X, y, groups)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split = cv.split(X, y)
    for tr, te in split:
        m = model(seed).fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def repeated(X, y, groups=None, repeats=20, grouped=True, agg_by=None):
    """반복 교차검증. agg_by가 있으면 창 확률을 화자별 평균해 화자 단위로 채점한다."""
    rows = []
    for r in range(repeats):
        p = oof_proba(X, y, groups, seed=r, grouped=grouped)
        if agg_by is not None:
            d = pd.DataFrame({"g": agg_by, "y": y, "p": p}).groupby("g").mean()
            rows.append(scores(d["y"].values.astype(int), d["p"].values))
        else:
            rows.append(scores(y, p))
    return pd.DataFrame(rows)


def summarize(df, name):
    out = {"condition": name}
    for k in ["sens", "spec", "bal_acc", "auc"]:
        out[f"{k}_mean"] = float(df[k].mean())
        out[f"{k}_std"] = float(df[k].std())
    return out


def permutation_auc(X, y, groups=None, n_perm=200, seed=0):
    """라벨을 섞었을 때의 AUC 분포와 실제 AUC를 비교한 p값(우연 수준 점검)."""
    rng = np.random.default_rng(seed)
    real = roc_auc_score(y, oof_proba(X, y, groups, seed=seed))
    null = []
    for i in range(n_perm):
        yp = rng.permutation(y)
        null.append(roc_auc_score(yp, oof_proba(X, yp, groups, seed=seed)))
    null = np.array(null)
    return {"auc_real": float(real), "auc_null_mean": float(null.mean()),
            "auc_null_p95": float(np.percentile(null, 95)),
            "p_value": float((1 + (null >= real).sum()) / (1 + n_perm))}


def majority_baseline(y):
    """다수 클래스(HC)만 찍는 기준선. 정확도는 높아 보여도 민감도는 0이다."""
    maj = int(np.bincount(y).argmax())
    p = np.full(len(y), float(maj))
    s = scores(y, p)
    s["accuracy"] = float((p == y).mean())
    return s


def coef_stability(X, y, repeats=20, n_splits=5):
    """반복 교차검증의 모든 학습 폴드에서 로지스틱 회귀 계수를 모은다.
    특징은 표준화돼 있어 계수 크기를 서로 비교할 수 있다. 양수 = 값이 클수록 PD 쪽.
    sign_agree = 전체 학습 중 평균과 같은 부호가 나온 비율(1에 가까울수록 안정)."""
    X = _usable(X)
    coefs = []
    for r in range(repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for tr, _ in cv.split(X, y):
            m = model(r).fit(X.iloc[tr], y[tr])
            coefs.append(m[-1].coef_[0])
    C = np.array(coefs)
    mean = C.mean(0)
    return pd.DataFrame({"feature": X.columns, "coef_mean": mean, "coef_std": C.std(0),
                         "sign_agree": (np.sign(C) == np.sign(mean)).mean(0),
                         "n_fits": len(C)}).sort_values("coef_mean", key=np.abs, ascending=False)


def group_stats(X, y):
    """특징별 HC · PD 원래 단위 평균과 Mann-Whitney U 검정 p값(특징마다 따로, 다중비교 보정 없음)."""
    from scipy.stats import mannwhitneyu
    rows = []
    for c in X.columns:
        a, b = X.loc[y == 0, c].dropna(), X.loc[y == 1, c].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
        rows.append({"feature": c, "hc_mean": a.mean(), "pd_mean": b.mean(),
                     "hc_median": a.median(), "pd_median": b.median(),
                     "n_hc": len(a), "n_pd": len(b), "mw_p": p})
    return pd.DataFrame(rows)

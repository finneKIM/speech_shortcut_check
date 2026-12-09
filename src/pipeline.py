"""MDVR-KCL 전체 흐름: 파일 목록 → 특징(조건 4개 + 창) → 평가 → 결과 파일.
노트북은 이 함수들을 순서대로 부르기만 한다. 결과는 전부 csv/json으로 남긴다."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from . import evaluate as E

PAT = re.compile(r"ID(\d+)_(hc|pd)_(\d+)_(\d+)_(\d+)\.wav$", re.I)
GROUPS = {"mel": F.MEL_NAMES, "f0": F.F0_NAMES, "pause": F.PAUSE_NAMES,
          "mel+f0": F.MEL_NAMES + F.F0_NAMES,
          "all": F.MEL_NAMES + F.F0_NAMES + F.PAUSE_NAMES}


def task_of(path: Path) -> str:
    s = str(path).lower()
    if "read" in s:
        return "read"
    if "spont" in s or "dialog" in s:
        return "dialogue"
    return "unknown"


def index_files(root: str) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(root).rglob("*.wav")):
        m = PAT.search(p.name)
        if not m:
            continue
        rows.append({"path": str(p), "task": task_of(p), "speaker": f"ID{m.group(1)}",
                     "label": int(m.group(2).lower() == "pd"), "hy": int(m.group(3)),
                     "updrs_ii5": int(m.group(4)), "updrs_iii18": int(m.group(5))})
    return pd.DataFrame(rows)


def extract_all(index: pd.DataFrame, out_dir: str, backend="silero", win_s=4.0):
    """조건별 특징표(cond_features.csv)와 창 특징표(window_features.csv)를 쓴다."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cond_rows, win_rows, vad_rows = [], [], []
    for i, r in index.iterrows():
        y = F.load(r.path)
        iv, used = F.speech_intervals(y, backend=backend)
        total = len(y) / F.SR
        conds = F.make_conditions(y, iv)
        meta = {k: r[k] for k in ["task", "speaker", "label", "hy"]}
        vad_rows.append({**meta, "vad": used, "dur_s": total,
                         "speech_s": len(conds["speech"]) / F.SR,
                         "nonspeech_s": len(conds["nonspeech"]) / F.SR,
                         "first1s_speech_frac": sum(max(0, min(e, 1) - s) for s, e in iv if s < 1)})
        for c, sig in conds.items():
            pf = (iv, total) if c == "full" else None
            cond_rows.append({**meta, "condition": c, "sig_s": len(sig) / F.SR,
                              **F.extract(sig, with_pause_from=pf)})
        for w, sig in enumerate(F.windows(y, iv, win_s=win_s)):
            win_rows.append({**meta, "win": w, **F.extract(sig)})
        print(f"[{i + 1}/{len(index)}] {r.task} {r.speaker} vad={used} {total:.0f}s")
    pd.DataFrame(cond_rows).to_csv(out / "cond_features.csv", index=False)
    pd.DataFrame(win_rows).to_csv(out / "window_features.csv", index=False)
    pd.DataFrame(vad_rows).to_csv(out / "vad_summary.csv", index=False)
    return out


def evaluate_all(feat_dir: str, repeats=20, n_perm=200, perm_groups=("mel+f0", "f0"),
                 coef_targets=(("speech", "f0"), ("full", "pause"))):
    """조건 × 특징 묶음 × 과제 평가, 누수 비교, 순열 검정, 기준선. 결과를 파일로 쓴다."""
    d = Path(feat_dir)
    cond = pd.read_csv(d / "cond_features.csv")
    win = pd.read_csv(d / "window_features.csv")
    results, perms, base, coefs = [], [], [], []

    for task in sorted(cond.task.unique()):
        sub = cond[cond.task == task]
        y_any = sub[sub.condition == "full"].sort_values("speaker")["label"].values
        base.append({"task": task, **E.majority_baseline(y_any)})
        for c in ["full", "speech", "nonspeech", "first1s"]:
            s = sub[sub.condition == c].sort_values("speaker")
            y = s["label"].values
            for g, cols in GROUPS.items():
                if c != "full" and "pause" in g:
                    continue                      # 쉼 특징은 전체 녹음에서만 정의된다
                X = s[[k for k in cols if k in s]].reset_index(drop=True)
                df = E.repeated(X, y, repeats=repeats)
                results.append({"task": task, "input": c, "features": g, "n": len(y),
                                **E.summarize(df, f"{task}|{c}|{g}")})
            if n_perm:
                for g in perm_groups:              # 순열 검정할 묶음(기본: mel+f0, f0)
                    X = s[GROUPS[g]].reset_index(drop=True)
                    perms.append({"task": task, "input": c, "features": g,
                                  **E.permutation_auc(X, y, n_perm=n_perm)})
            for ci, gi in coef_targets:            # 계수 안정성과 그룹별 원래 값
                if ci != c:
                    continue
                X = s[[k for k in GROUPS[gi] if k in s]].reset_index(drop=True)
                ct = E.coef_stability(X, y, repeats=repeats)
                gs = E.group_stats(X, y)
                coefs.append(ct.merge(gs, on="feature", how="left")
                               .assign(task=task, input=c, features=gi))

    # 누수 비교: 같은 창 특징을 화자 무시 분할 vs 화자 단위 분할로
    leak = []
    for task in sorted(win.task.unique()):
        s = win[win.task == task].reset_index(drop=True)
        X = s[F.MEL_NAMES + F.F0_NAMES]
        y, g = s["label"].values, s["speaker"].values
        for grouped in [False, True]:
            df_w = E.repeated(X, y, g, repeats=repeats, grouped=grouped)
            df_s = E.repeated(X, y, g, repeats=repeats, grouped=grouped, agg_by=g)
            leak.append({"task": task, "split": "speaker" if grouped else "random",
                         "n_windows": len(y), "n_speakers": len(set(g)),
                         **{f"win_{k}": v for k, v in E.summarize(df_w, "").items() if k != "condition"},
                         **{f"spk_{k}": v for k, v in E.summarize(df_s, "").items() if k != "condition"}})

    pd.DataFrame(results).to_csv(d / "results_conditions.csv", index=False)
    pd.DataFrame(perms).to_csv(d / "results_permutation.csv", index=False)
    pd.DataFrame(leak).to_csv(d / "results_leakage.csv", index=False)
    pd.DataFrame(base).to_csv(d / "results_baseline.csv", index=False)
    if coefs:
        pd.concat(coefs).to_csv(d / "results_coef.csv", index=False)
    json.dump({"repeats": repeats, "n_perm": n_perm, "perm_groups": list(perm_groups),
               "coef_targets": [list(t) for t in coef_targets], "classifier": "LogReg(C=0.5,balanced)",
               "cv": "5-fold stratified (recording = speaker)", "positive": "PD"},
              open(d / "run_config.json", "w"), ensure_ascii=False, indent=2)
    return d

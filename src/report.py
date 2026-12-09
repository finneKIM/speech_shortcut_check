"""결과 표 요약과 그림. 그림은 png로 저장한다(화면 출력은 휘발성으로 취급)."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt   # 백엔드는 실행 환경에 맡긴다(Colab 인라인 표시 유지)


def figures(res_dir: str):
    d = Path(res_dir)
    r = pd.read_csv(d / "results_conditions.csv")
    order = ["full", "speech", "nonspeech", "first1s"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, task in zip(axes, sorted(r.task.unique())):
        s = r[(r.task == task) & (r.features == "mel+f0")].set_index("input").reindex(order)
        ax.bar(order, s["auc_mean"], yerr=s["auc_std"], color="#5b7c99", capsize=4)
        ax.axhline(0.5, ls="--", c="gray", lw=1)
        ax.set_title(f"{task} · mel+f0 · AUC (mean ± sd)")
        ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(d / "fig_conditions_auc.png", dpi=150); plt.close(fig)

    lk = pd.read_csv(d / "results_leakage.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, task in enumerate(sorted(lk.task.unique())):
        s = lk[lk.task == task].set_index("split")
        ax.bar([i - 0.18, i + 0.18], [s.loc["random", "win_bal_acc_mean"], s.loc["speaker", "win_bal_acc_mean"]],
               width=0.35, color=["#c96f53", "#5b7c99"])
    ax.set_xticks(range(lk.task.nunique())); ax.set_xticklabels(sorted(lk.task.unique()))
    ax.axhline(0.5, ls="--", c="gray", lw=1); ax.set_ylim(0, 1)
    ax.set_title("window-level balanced acc · random split (orange) vs speaker split (blue)")
    fig.tight_layout(); fig.savefig(d / "fig_leakage.png", dpi=150); plt.close(fig)


def table(res_dir: str) -> pd.DataFrame:
    r = pd.read_csv(Path(res_dir) / "results_conditions.csv")
    cols = ["task", "input", "features", "sens_mean", "spec_mean", "bal_acc_mean", "auc_mean", "auc_std"]
    return r[cols].round(3)

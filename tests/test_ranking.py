import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from ko_judge.metrics import wilson_interval
from ko_judge.ranking import bootstrap_ranking, min_n_for, model_means, tau


def test_tau_extremes():
    a = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    assert tau(a, a) == pytest.approx(1.0)
    assert tau(a, -a) == pytest.approx(-1.0)
    # 공통 모델 3개. 순서가 달라도 이름으로 맞춘다
    assert tau(a[:3], a[::-1]) == tau(a[::-1], a[:3]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="3개 미만"):
        tau(a[:2], a)


@pytest.mark.parametrize("same_sample", [False, True])
def test_bootstrap_matches_direct_computation(pw, same_sample):
    """질문 × 모델 표에서 같은 표본을 직접 평균 내어 비교한다. 빈칸은 평균에서 뺀다."""
    r = bootstrap_ranking(
        pw, "score2", "score1", ns=(3, 9), n_boot=60, seed=3, same_sample_ref=same_sample
    )
    judge, human = (
        pw.pivot(index="instruction", columns="model", values=c) for c in ("score2", "score1")
    )
    full = human.mean()
    rng = np.random.default_rng(3)
    for row, n in zip(r["results"], (3, 9), strict=True):
        taus, top1, covered = [], [], []
        for _ in range(60):
            picks = rng.choice(sorted(judge.index), size=n, replace=True)
            m = judge.loc[picks].mean().dropna()
            ref = (human.loc[picks].mean() if same_sample else full)[m.index]
            best = ref.idxmax() if same_sample else full.idxmax()
            taus.append(kendalltau(m, ref).statistic)
            top1.append(m.idxmax() == best)
            covered.append(len(m) / 12)
        assert row["n"] == n
        got = [row[k] for k in ("tau_mean", "tau_p2_5", "tau_p97_5", "top1", "models_covered_mean")]
        want = [np.mean(taus), *np.quantile(taus, [0.025, 0.975]), np.mean(top1), np.mean(covered)]
        assert got == pytest.approx(want)
        assert row["top1_ci"] == pytest.approx(wilson_interval(sum(top1), 60))


def test_bootstrap_identical_scores_give_tau_one(pw):
    r = bootstrap_ranking(
        pw, "final_score", ref_col="final_score", ns=(5, 20), n_boot=50, same_sample_ref=True
    )
    assert all(x["tau_mean"] == pytest.approx(1.0) for x in r["results"])
    assert all(x["top1"] == 1.0 for x in r["results"])


def test_bootstrap_vs_full_improves_with_n(pw):
    r = bootstrap_ranking(pw, "final_score", ns=(2, 20), n_boot=200, seed=1)
    small, large = r["results"]
    assert large["tau_mean"] > small["tau_mean"]
    assert small["tau_p2_5"] <= small["tau_mean"] <= small["tau_p97_5"]
    assert r == bootstrap_ranking(pw, "final_score", ns=(2, 20), n_boot=200, seed=1)


def test_min_n_for():
    r = {"results": [{"n": n, "tau_p2_5": t} for n, t in ((30, 0.93), (10, 0.7), (20, 0.91))]}
    assert min_n_for(r, 0.9) == 20
    assert min_n_for(r, 0.91) == 20  # 같으면 도달한 것으로 본다
    assert min_n_for(r, 0.95) is None
    assert min_n_for({"results": [{"n": 10, "tau_p2_5": 0.9}]}) == 10


def test_model_means(pw):
    m = model_means(pw, "final_score")
    assert list(m.index) == sorted(m.index)
    assert m["m11"] > m["m05"] > m["m00"]

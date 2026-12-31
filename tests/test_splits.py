import numpy as np
import pandas as pd
import pytest
from conftest import needs_data

from ko_judge import data as kd
from ko_judge.splits import assign_folds, make_plan, pick_holdout_models, summary


def _check_leak_free(df, plan):
    seen_in_test = []
    for k in range(plan.n_folds):
        tr, te = df[plan.train_mask(df, k)], df[plan.test_mask(df, k)]
        assert set(tr.instruction).isdisjoint(te.instruction), "질문이 train·test에 함께 있다"
        assert set(tr.model).isdisjoint(plan.holdout_models), "보류 모델이 train에 있다"
        seen_in_test.extend(te.row_id)
    assert sorted(seen_in_test) == sorted(df.row_id), "모든 행이 정확히 한 번 test에 나와야 한다"


def test_leak_free_synthetic(pw):
    plan = make_plan(pw, n_folds=5, n_holdout=3)
    _check_leak_free(pw, plan)


def test_folds_balanced_and_deterministic(pw):
    a = assign_folds(pw.instruction, 5, seed=0)
    assert a == assign_folds(pw.instruction.sample(frac=1, random_state=1), 5, seed=0)
    sizes = [list(a.values()).count(k) for k in range(5)]
    assert max(sizes) - min(sizes) <= 1
    assert a != assign_folds(pw.instruction, 5, seed=1)
    assert sorted(assign_folds(["a", "b", "c"], 3).values()) == [0, 1, 2]
    with pytest.raises(ValueError):
        assign_folds(["a", "b"], 5)


def test_default_plan_is_the_published_one(pw):
    """어댑터 5개가 이 분할로 학습됐다. 기본값이 바뀌면 학습에서 본 질문을 test로 세게 된다."""
    plan = make_plan(pw)
    assert plan == make_plan(pw, n_folds=5, n_holdout=8, seed=0)
    assert set(plan.fold_of_instruction.values()) == set(range(5))
    assert len(plan.holdout_models) == 8


def test_summary_counts(pw):
    plan = make_plan(pw, n_folds=5, n_holdout=3)
    rows = summary(pw, plan)
    assert len(rows) == 5
    for k, row in enumerate(rows):
        test = [r for r in pw.itertuples() if plan.fold_of_instruction[r.instruction] == k]
        train = [r for r in pw.itertuples() if plan.fold_of_instruction[r.instruction] != k]
        assert row == {
            "fold": k,
            "test_instructions": len({r.instruction for r in test}),
            "train_rows": sum(r.model not in plan.holdout_models for r in train),
            "test_rows": len(test),
            "test_rows_holdout_models": sum(r.model in plan.holdout_models for r in test),
        }


def test_holdout_spans_ranking(pw):
    means = pw.groupby("model").final_score.mean()
    held = pick_holdout_models(means, 3, seed=0)
    ranked = means.sort_values(ascending=False).index.tolist()
    pos = sorted(ranked.index(m) for m in held)
    assert pos[0] < 4 and 4 <= pos[1] < 8 and pos[2] >= 8  # 12개를 3구간으로
    assert held == pick_holdout_models(means, 3, seed=0)
    assert len(pick_holdout_models(means, 11)) == 11 and len(pick_holdout_models(means, 1)) == 1
    for n in (0, 12):
        with pytest.raises(ValueError, match="범위"):
            pick_holdout_models(means, n)


def test_holdout_bins_follow_score_not_name():
    """이름 순서와 점수 순서가 다른 모델 9개. 높은 점수부터 3개씩 묶어 하나씩 뽑는다."""
    score = dict(zip("abcdefghi", (3.1, 4.8, 1.2, 2.5, 4.1, 1.9, 3.7, 2.2, 4.4), strict=True))
    ranked = "biegadhfc"
    rng = np.random.default_rng(4)
    want = {ranked[int(rng.choice(range(k, k + 3)))] for k in (0, 3, 6)}
    assert pick_holdout_models(pd.Series(score), 3, seed=4) == tuple(sorted(want))


@needs_data
def test_leak_free_real_kudge():
    df = kd.load_pointwise()
    plan = make_plan(df)
    _check_leak_free(df, plan)
    assert len(plan.holdout_models) == 8
    rows = summary(df, plan)
    assert sum(r["test_rows"] for r in rows) == 2506
    assert sum(r["test_instructions"] for r in rows) == 87

"""KUDGE 없이 도는 예측 → 지표 시험. 기대값은 evaluate 를 거치지 않고 따로 계산한다."""

import json

import pandas as pd
import pytest
from scipy.stats import kendalltau, pearsonr

from ko_judge import data as kd
from ko_judge import evaluate as ev
from ko_judge.metrics import wilson_interval
from ko_judge.predict import falseinfo_items, run_fold, to_record
from ko_judge.prompts import score_only_messages, zero_shot_messages
from ko_judge.splits import make_plan

# 거짓 정보 5건: (원래 응답 점수, 오염된 응답 점수) = 감지, 동점, 더 높음, 형식 실패, 감지
FALSE_SCORES = [(4, 2), (3, 3), (3, 4), (5, None), (5, 1)]


@pytest.fixture
def case(pw, monkeypatch):
    """질문 20개 × 모델 12개, 보류 모델 4개. 0번 행은 형식 실패."""
    plan = make_plan(pw, n_folds=5, n_holdout=4)
    score = {r: int(s) for r, s in zip(pw.row_id, pw.score1, strict=True)}
    # 질문이 서로 다른 fold에 오도록 fold마다 첫 행을 원래 응답으로 쓴다
    orig = [int(pw.row_id[plan.test_mask(pw, k)].iloc[1]) for k in range(5)]
    fi = pd.DataFrame(
        {
            "false_id": range(5),
            "instruction": pw.set_index("row_id").loc[orig, "instruction"].tolist(),
            "judge_query": [f"거짓 {i}" for i in range(5)],
            "type": ["수치", "수치", "인물", "인물", "연도"],
            "original_row_id": orig,
        }
    )
    score |= {o: a for o, (a, _) in zip(orig, FALSE_SCORES, strict=True)}
    score[0] = None
    preds = [
        # 기댓값은 정수 판정과 순서가 달라지게 행마다 조금씩 움직인다
        {"kind": "pointwise", "id": r, "score": s, "expected": s and s + (r * 7 % 10 - 4.5) / 12}
        for r, s in score.items()
    ]
    preds += [
        {"kind": "falseinfo", "id": i, "score": c, "expected": c and c - 0.01}
        for i, (_, c) in enumerate(FALSE_SCORES)
    ]
    monkeypatch.setattr(ev, "falseinfo_items", lambda full: fi)
    return pw, plan, fi, pd.DataFrame(preds).astype(object).where(lambda d: d.notna(), None)


def _agree(pairs):
    """[(판정 또는 None, 사람)] → 논문 정의, 실패 포함."""
    hits = [abs(p - h) < 1 for p, h in pairs if p is not None]
    return sum(hits) / len(hits), sum(hits) / len(pairs)


def _tau(rows, col, models):
    """rows: [(모델, 판정 또는 None, 사람)]. 사람 평균에는 형식 실패 행도 들어간다."""
    j, h = [], []
    for m in sorted(models):
        judged = [r[col] for r in rows if r["model"] == m and r[col] is not None]
        human = [r["final_score"] for r in rows if r["model"] == m]
        j.append(sum(judged) / len(judged))
        h.append(sum(human) / len(human))
    return kendalltau(j, h).statistic


def _rows(pw, preds, col):
    p = {r.id: getattr(r, col) for r in preds.itertuples() if r.kind == "pointwise"}
    return [{**r, col: p[r["row_id"]]} for r in pw.to_dict("records")]


def test_evaluate_matches_independent_computation(case):
    pw, plan, _, preds = case
    res = ev.evaluate(preds, pw, plan, n_boot=5)
    assert res["n_rows"] == len(pw) and res["only_fold"] is None
    stability = res["ranking"]["stability"]
    assert [r["n"] for r in stability["results"]] == [10, 20, 30, 40, 50, 60, 70, 87]
    assert stability["same_sample_ref"] and stability["seed"] == 0 and stability["n_boot"] == 5
    assert (stability["col"], stability["ref_col"]) == ("score", "final_score")
    held = set(plan.holdout_models)
    models = set(pw.model)
    for col, block in (("score", res), ("expected", res["expected"])):
        rows = _rows(pw, preds, col)
        assert block["ranking"]["tau_all"] == pytest.approx(_tau(rows, col, models))
        assert block["ranking"]["tau_holdout"] == pytest.approx(_tau(rows, col, held))
        assert block["ranking"]["tau_seen"] == pytest.approx(_tau(rows, col, models - held))
        ok = [(r[col], r["final_score"]) for r in rows if r[col] is not None]
        r = block["agreement"]["all"]["pearson"] if col == "score" else block["pearson"]
        assert r == pytest.approx(pearsonr(*zip(*ok, strict=True))[0])
    rows = _rows(pw, preds, "score")
    for key, keep in (
        ("all", models),
        ("holdout_models", held),
        ("seen_models", models - held),
    ):
        sub = [(r["score"], r["final_score"]) for r in rows if r["model"] in keep]
        a = res["agreement"][key]
        assert a["n"] == len(sub)
        assert (a["paper_acc"], a["strict_acc"]) == pytest.approx(_agree(sub))
    exact = [sum(r["score"] == r[s] for r in rows) / len(rows) for s in ("score1", "score2")]
    assert res["agreement"]["all"]["vs_annotators"]["exact"] == pytest.approx(sum(exact) / 2)
    assert res["agreement"]["human_reference"]["exact"] == pytest.approx(
        float((pw.score1 == pw.score2).mean())
    )


def test_falseinfo_counts(case):
    pw, plan, _, preds = case
    f = ev.evaluate(preds, pw, plan, n_boot=2)["falseinfo"]
    # 채점된 4건 중 감지 2건, 동점 1건. 형식 실패는 분모에서 뺀다
    assert (f["n"], f["scored"], f["detected_rate"], f["tie_rate"]) == (5, 4, 0.5, 0.25)
    assert f["detected_ci"] == pytest.approx(list(wilson_interval(2, 4)))
    assert f["by_type"] == {"수치": 0.5, "연도": 1.0, "인물": 0.0}


def test_falseinfo_expected_scores_are_compared_separately(case):
    pw, plan, fi, preds = case
    f = ev.evaluate(preds, pw, plan, n_boot=2)["expected"]["falseinfo"]
    original = {r["row_id"]: r["expected"] for r in _rows(pw, preds, "expected")}
    pairs = [
        (c - 0.01, original[o])
        for o, (_, c) in zip(fi.original_row_id, FALSE_SCORES, strict=True)
        if c is not None
    ]
    assert f["scored"] == 4 and f["tie_rate"] == 0.0
    assert f["detected_rate"] == sum(c < o for c, o in pairs) / 4


def test_model_with_no_parsed_score_is_left_out_of_ranking(case):
    """한 모델의 판정이 모두 형식 실패면 그 모델만 순위에서 빠지고 나머지로 비교한다."""
    pw, plan, _, preds = case
    lost = next(m for m in sorted(set(pw.model)) if m not in plan.holdout_models)
    ids = set(pw.row_id[pw.model == lost])
    failed = (preds.kind == "pointwise") & preds.id.isin(ids)
    preds.loc[failed, ["score", "expected"]] = None
    res = ev.evaluate(preds, pw, plan, n_boot=5)
    rows, rest = _rows(pw, preds, "score"), set(pw.model) - {lost}
    assert set(res["ranking"]["judge_means"]) == rest
    assert res["ranking"]["tau_all"] == pytest.approx(_tau(rows, "score", rest))
    assert all(-1 <= r["tau_mean"] <= 1 for r in res["ranking"]["stability"]["results"])


def test_falseinfo_without_any_score(case):
    pw, plan, _, preds = case
    preds.loc[preds.kind == "falseinfo", ["score", "expected"]] = None
    f = ev.evaluate(preds, pw, plan, n_boot=2)["falseinfo"]
    assert (f["n"], f["scored"], f["detected_rate"], f["tie_rate"]) == (5, 0, None, None)
    assert f["detected_ci"] == [None, None]


@pytest.mark.parametrize("drop_column", [False, True])
def test_generative_judge_has_no_expected_block(case, drop_column):
    pw, plan, _, preds = case
    preds = preds.drop(columns="expected") if drop_column else preds.assign(expected=None)
    res = ev.evaluate(preds, pw, plan, n_boot=2)
    assert res["expected"] is None and res["falseinfo"]["scored"] == 4


@pytest.mark.parametrize(("kind", "name"), [("pointwise", "pointwise 행"), ("falseinfo", "응답")])
def test_partly_missing_predictions_rejected(case, kind, name):
    pw, plan, _, preds = case
    ids = preds[preds.kind == kind].index[:2]
    with pytest.raises(ValueError, match=f"{name} 2개"):
        ev.evaluate(preds.drop(index=ids), pw, plan, n_boot=2)


def test_only_fold_needs_and_uses_that_fold_only(case):
    pw, plan, fi, preds = case
    in_fold = plan.test_mask(pw, 2)
    ids = set(pw.row_id[in_fold])
    keep = [r.id in ids if r.kind == "pointwise" else r.id == 2 for r in preds.itertuples()]
    res = ev.evaluate(preds[keep], pw, plan, n_boot=2, only_fold=2)
    assert res["only_fold"] == 2 and res["n_rows"] == int(in_fold.sum())
    assert res["falseinfo"]["n"] == 1 and res["falseinfo"]["by_type"] == {"인물": 0.0}
    with pytest.raises(ValueError, match="모든 fold"):
        ev.evaluate(preds[keep], pw, plan, n_boot=2)


def test_load_predictions(tmp_path):
    (tmp_path / "t").mkdir()
    for k in (0, 1):
        line = json.dumps({"kind": "pointwise", "id": k, "score": 3})
        (tmp_path / "t" / f"fold{k}.jsonl").write_text(line + "\n\n")
    assert ev.load_predictions("t", tmp_path).id.tolist() == [0, 1]
    with pytest.raises(FileNotFoundError, match="예측이 없다"):
        ev.load_predictions("u", tmp_path)


def test_summarize_seeds_skips_missing_values():
    seeds = [
        {"agreement": {"all": {"paper_acc": v}}, "ranking": {"tau_all": t}, "expected": None}
        for v, t in ((0.5, None), (0.7, 0.8))
    ]
    s = ev.summarize_seeds(seeds)
    assert s["agreement.all.paper_acc"]["mean"] == pytest.approx(0.6)
    assert s["ranking.tau_all"]["n_seeds"] == 1
    assert s["expected.pearson"] is None and len(s) == len(ev.SEED_KEYS)


class Recorder:
    """받은 메시지를 남기고, 질문마다 다른 결과를 돌려준다."""

    def score(self, batch):
        self.batch = batch
        return [
            {"dist": {s: float(s == 1 + i % 5) for s in range(1, 6)}} for i in range(len(batch))
        ]

    def judge(self, batch, seed):
        self.batch, self.seed = batch, seed
        return [{"score": 1 + i % 5, "attempts": 1} for i in range(len(batch))]


@pytest.mark.parametrize("mode", ["score", "judge"])
def test_run_fold_asks_only_that_fold(case, mode):
    pw, plan, fi, _ = case
    to_msgs = score_only_messages if mode == "score" else zero_shot_messages
    seen = []
    for k in range(5):
        backend = Recorder()
        recs = run_fold(backend, mode, pw, fi, plan, k, seed=7)
        test = pw[plan.test_mask(pw, k)]
        # 거짓 정보 문항은 fold마다 1건씩 두었다. 다른 fold의 문항을 물으면 학습에서 본 질문이다
        assert [r["id"] for r in recs if r["kind"] == "falseinfo"] == [k]
        assert [r["id"] for r in recs if r["kind"] == "pointwise"] == test.row_id.tolist()
        assert backend.batch == [to_msgs(q) for q in [*test.judge_query, f"거짓 {k}"]]
        assert [r["score"] for r in recs] == [1 + i % 5 for i in range(len(recs))]
        assert all(("dist" in r) == (mode == "score") for r in recs)
        assert mode == "score" or backend.seed == 7
        seen += [r["id"] for r in recs if r["kind"] == "pointwise"]
    assert sorted(seen) == pw.row_id.tolist()


def test_to_record():
    dist = {1: 0.25, 2: 0.75, 3: 0.0, 4: 0.0, 5: 0.0}
    assert to_record("pointwise", 3, {"dist": dist}) == {
        "kind": "pointwise",
        "id": 3,
        "score": 2,
        "expected": 1.75,
        "dist": dist,
    }
    failed = to_record("pointwise", 3, {"dist": None})
    assert failed["score"] is None and failed["expected"] is None
    judged = to_record("falseinfo", 4, {"score": 2, "attempts": 3})
    assert judged == {"kind": "falseinfo", "id": 4, "score": 2, "expected": None, "attempts": 3}


def test_falseinfo_items_match_originals_up_to_whitespace(pw, monkeypatch):
    src = pw.iloc[[5, 40]]
    pf = src[["instruction"]].assign(judge_query=["a", "b"], type=["수치", "인물"])
    prf = src[["instruction"]].assign(original_response=[f" {r}\n" for r in src.response])
    tables = {"pointwise_false": pf, "pairwise_false": prf}
    monkeypatch.setattr(kd, "load", lambda key, data_dir: tables[key].reset_index(drop=True))
    fi = falseinfo_items(pw)
    assert fi.original_row_id.tolist() == src.row_id.tolist() and fi.false_id.tolist() == [0, 1]
    assert fi.type.tolist() == ["수치", "인물"]
    tables["pairwise_false"] = prf.assign(original_response=[src.response.iloc[0], "없는 응답"])
    with pytest.raises(ValueError, match="찾지 못한"):
        falseinfo_items(pw)

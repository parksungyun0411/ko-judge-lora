"""저장소에 넣은 예측·실행 기록에서 reports/의 수치가 그대로 다시 나오는지 확인한다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import needs_data

from ko_judge import data as kd
from ko_judge import run_checks
from ko_judge.evaluate import evaluate, load_predictions
from ko_judge.ranking import model_means, tau
from ko_judge.splits import make_plan

TAGS = sorted(p.name for p in Path("outputs/predictions").iterdir())


def _flat(d, prefix: str = "") -> dict:
    """중첩 dict·list를 '경로: 값'으로 편다(pytest.approx가 중첩을 받지 않는다)."""
    items = d.items() if isinstance(d, dict) else enumerate(d)
    out = {}
    for k, v in items:
        if isinstance(v, dict | list):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_vllm_log_parsing(tmp_path):
    log = tmp_path / "v.log"
    log.write_text(
        "INFO [cuda.py:538] Using TRITON_ATTN attention backend\n"
        "INFO [model_runner.py:428] Model loading took 1.34 GiB memory and 10.5 seconds\n"
        "INFO [kv_cache_utils.py:2395] GPU KV cache size: 87,296 tokens, Maximum concurrency\n"
        "Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, "
        "Running: 0 reqs, Waiting: 0 reqs\n"
        "Avg prompt throughput: 1000.0 tokens/s, Avg generation throughput: 0.7 tokens/s, "
        "Running: 2 reqs, Waiting: 28 reqs\n"
        "Avg prompt throughput: 1400.0 tokens/s, Avg generation throughput: 0.9 tokens/s, "
        "Running: 3 reqs, Waiting: 27 reqs\n"
    )
    r = run_checks.vllm_log(log)
    assert r["weights_gib"] == 1.34 and r["kv_cache_tokens"] == 87296
    assert r["attention_backend"] == "TRITON_ATTN" and not r["marlin_kernel"]
    assert r["prompt_tps_intervals"] == 2 and r["prompt_tps_median"] == 1200.0
    assert r["running_reqs_counts"] == {2: 1, 3: 1}


def test_same_rate_by_fold(tmp_path):
    for tag, scores in (("a", [1, 2, 3, 4]), ("b", [1, 2, 3, 5])):
        (tmp_path / tag).mkdir()
        for k in range(5):
            rows = [{"kind": "pointwise", "id": i, "score": s} for i, s in enumerate(scores)]
            text = "\n".join(json.dumps(r) for r in rows)
            (tmp_path / tag / f"fold{k}.jsonl").write_text(text + "\n")
    out = run_checks.same_rate_by_fold("a", "b", tmp_path)
    assert out[0] == {"n": 4, "same": 0.75}


def test_question_draws_keep_original_sample_first():
    d = run_checks.question_draws(20, 5, seed=0)
    assert d.shape == (6, 20) and (d[0] == 1).all()
    assert (d.sum(axis=1) == 20).all() and (d[1:] != 1).any()
    assert (d == run_checks.question_draws(20, 5, seed=0)).all()


def test_bootstrap_stats_match_repeated_questions(pw):
    """가중 합으로 낸 값이 뽑힌 질문의 행을 실제로 되풀이해 이어 붙인 표본의 값과 같다."""
    score = pd.Series(pw.score1.astype(float).values, index=pw.row_id)
    score.iloc[::17] = np.nan  # 형식 실패
    holdout = tuple(sorted(pw.model.unique())[::2])
    draws = run_checks.question_draws(pw.instruction.nunique(), 5, seed=1)
    got = run_checks.bootstrap_stats(pw, score, holdout, draws)
    df = pw.assign(score=score.values)
    groups = [g for _, g in df.groupby("instruction")]
    for i, d in enumerate(draws):
        sample = pd.concat([g for g, n in zip(groups, d, strict=True) for _ in range(n)])
        ok = sample[sample.score.notna()]
        judge, human = model_means(ok, "score"), model_means(sample, "final_score")
        held = list(holdout)
        assert got["accuracy"][i] == pytest.approx(((ok.score - ok.final_score).abs() < 1).mean())
        assert got["mean_score"][i] == pytest.approx(ok.score.mean())
        assert got["tau_all"][i] == pytest.approx(tau(judge, human))
        assert got["tau_holdout"][i] == pytest.approx(tau(judge[held], human[held]))


def test_shift_stats_hand_computed():
    # 질문 0에 두 건, 질문 1에 두 건. draws는 원래 표본, 질문 0만 두 번, 질문 1만 두 번
    diff = np.array([-0.3, -0.05, 0.0, 0.2])
    draws = np.array([[1, 1], [2, 0], [0, 2]])
    r = run_checks.shift_stats(diff, np.array([0, 0, 1, 1]), draws)
    assert (r["lower"], r["same"], r["higher"], r["lower_by_tenth"]) == (2, 1, 1, 1)
    assert r["questions_mean_lower"] == 1
    # 표본별 감지율 1, 0과 중앙값 -0.175, 0.1의 2.5·97.5 백분위
    assert r["detected_rate"]["value"] == 0.5
    assert r["detected_rate"]["ci95"] == pytest.approx([0.025, 0.975])
    assert r["median_diff"]["value"] == pytest.approx(-0.025)
    assert r["median_diff"]["ci95"] == pytest.approx([-0.175 + 0.025 * 0.275, 0.1 - 0.025 * 0.275])


def test_interval_uses_first_value_as_estimate():
    out = run_checks.interval(np.array([9.0, *range(101)]))
    assert out == {"value": 9.0, "ci95": [2.5, 97.5]}


def test_predictions_have_no_text():
    """예측 파일에는 점수만 있다. 응답·피드백 본문은 저장소에 넣지 않는다."""
    allowed = {"kind", "id", "score", "expected", "dist", "attempts"}
    for f in Path("outputs/predictions").glob("*/fold*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            assert set(json.loads(line)) <= allowed, f


@needs_data
@pytest.mark.parametrize("tag", TAGS)
def test_metrics_reproduce_from_committed_predictions(tag):
    pw = kd.load_pointwise()
    got = evaluate(load_predictions(tag), pw, make_plan(pw), n_boot=10)
    want = json.loads((Path("reports/metrics") / f"{tag}.json").read_text())
    assert _flat(got["agreement"]) == pytest.approx(_flat(want["agreement"]))
    for key in ("tau_all", "tau_holdout", "tau_seen"):
        assert got["ranking"][key] == pytest.approx(want["ranking"][key])
    assert got["falseinfo"]["detected_rate"] == pytest.approx(want["falseinfo"]["detected_rate"])


@needs_data
def test_run_checks_matches_committed_report():
    got = json.loads(json.dumps(run_checks.collect()))
    want = json.loads(run_checks.OUT.read_text())
    assert _flat(got) == pytest.approx(_flat(want))


@needs_data
def test_bootstrap_estimates_match_metrics():
    """구간 옆의 추정값이 reports/metrics의 정확도·순위 τ와 같다."""
    boot = json.loads(run_checks.OUT.read_text())["question_bootstrap"]
    for tag, got in boot["judges"].items():
        want = json.loads((Path("reports/metrics") / f"{tag}.json").read_text())
        assert got["accuracy"]["value"] == pytest.approx(want["agreement"]["all"]["paper_acc"])
        for key in ("tau_all", "tau_holdout"):
            assert got[key]["value"] == pytest.approx(want["ranking"][key])
            lo, hi = got[key]["ci95"]
            assert lo <= hi


@needs_data
def test_falseinfo_shift_matches_metrics():
    """정수 점수와 기댓값 감지율이 reports/metrics와 같다."""
    shift = json.loads(run_checks.OUT.read_text())["falseinfo_shift"]
    for tag, got in shift["judges"].items():
        want = json.loads((Path("reports/metrics") / f"{tag}.json").read_text())
        for col, part in (("score", want), ("expected", want["expected"])):
            g, w = got[col], part["falseinfo"]
            assert g["lower"] + g["same"] + g["higher"] == shift["n"] == w["scored"]
            assert g["detected_rate"]["value"] == pytest.approx(w["detected_rate"])
            assert g["same"] / shift["n"] == pytest.approx(w["tie_rate"])

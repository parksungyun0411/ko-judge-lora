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


def test_vllm_log_without_triton(tmp_path):
    log = tmp_path / "v.log"
    # 0만 빼고 1보다 작은 값도 센다. 동시 요청 수는 작은 순서로 적는다
    speeds = [(0.0, 0), (0.5, 9), (10.0, 2), (20.0, 9), (30.0, 1), (40.0, 2)]
    log.write_text(
        "MarlinLinearKernel\nModel loading took 2.00 GiB\nGPU KV cache size: 1,000 tokens\n"
        + "".join(f"Avg prompt throughput: {t} tokens/s, Running: {n} reqs\n" for t, n in speeds)
    )
    r = run_checks.vllm_log(log)
    assert r["attention_backend"] is None and r["marlin_kernel"]
    assert r["prompt_tps_intervals"] == 5 and r["prompt_tps_median"] == 20.0
    assert r["prompt_tps_p10_p90"] == pytest.approx([0.5 + 0.4 * 9.5, 36.0])
    assert list(r["running_reqs_counts"].items()) == [(1, 1), (2, 2), (9, 2)]


def test_same_rate_by_fold(tmp_path):
    for tag, scores in (("a", [1, 2, 3, 4]), ("b", [1, 2, 3, 5])):
        (tmp_path / tag).mkdir()
        for k in range(5):
            rows = [{"kind": "pointwise", "id": i, "score": s} for i, s in enumerate(scores)]
            text = "\n".join(json.dumps(r) for r in rows)
            (tmp_path / tag / f"fold{k}.jsonl").write_text(text + "\n")
    out = run_checks.same_rate_by_fold("a", "b", tmp_path)
    assert out == {k: {"n": 4, "same": 0.75} for k in range(5)}
    (tmp_path / "b" / "fold3.jsonl").write_text(
        "".join(json.dumps({"kind": "pointwise", "id": i, "score": 1}) + "\n" for i in range(1, 5))
    )
    with pytest.raises(ValueError, match="fold3.*행이 다르다"):
        run_checks.same_rate_by_fold("a", "b", tmp_path)


def test_question_draws_keep_original_sample_first():
    d = run_checks.question_draws(20, 5, seed=0)
    many = run_checks.question_draws(3, 200, seed=0)[1:]
    assert (many.sum(axis=0) > 100).all()  # 모든 질문이 뽑힌다(기대값 200)
    assert d.shape == (6, 20) and (d[0] == 1).all()
    assert (d.sum(axis=1) == 20).all() and (d[1:] != 1).any()
    assert (d == run_checks.question_draws(20, 5, seed=0)).all()


def test_bootstrap_stats_match_repeated_questions(pw):
    """가중 합으로 낸 값이 뽑힌 질문의 행을 실제로 되풀이해 이어 붙인 표본의 값과 같다."""
    # 사람 평균과의 차이가 1을 넘는 행, 정확히 1인 행, 1보다 작은 행이 위아래로 다 나온다
    shift = np.tile([-2, -1, 0, 1, 2], len(pw))[: len(pw)]
    score = pd.Series((pw.score1 + shift).astype(float).values, index=pw.row_id)
    gap = score.values - pw.final_score
    assert {-1.0, 1.0} <= set(gap) and (gap < -1).any() and (gap > 1).any()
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


def test_shift_stats_boundaries():
    """정확히 0.1 낮아진 건은 센다. 평균 차이가 0인 질문은 낮아진 질문이 아니다."""
    diff = np.array([-0.1, 0.1, -0.09, 0.0])
    r = run_checks.shift_stats(diff, np.array([0, 0, 1, 1]), np.ones((3, 2), dtype=int))
    assert r["lower_by_tenth"] == 1 and r["questions_mean_lower"] == 1


@pytest.fixture
def runs(tmp_path, pw, monkeypatch):
    """가짜 예측 6벌과 거짓 정보 6건(질문 4개). 반환: 판정별 {(kind, id): (정수, 기댓값)}."""
    plan = make_plan(pw)
    by_q = pw.groupby("instruction").row_id.first()
    qs = ["q07", "q02", "q07", "q11", "q02", "q05"]
    items = pd.DataFrame(
        {"false_id": range(6), "instruction": qs, "original_row_id": [int(by_q[q]) for q in qs]}
    )
    monkeypatch.setattr(run_checks, "falseinfo_items", lambda _: items)
    tags = [run_checks.ZEROSHOT, *run_checks.ADAPTER.values(), run_checks.MERGED, run_checks.AWQ]
    keys = [("pointwise", r, q) for r, q in zip(pw.row_id, pw.instruction, strict=True)]
    keys += [("falseinfo", i, q) for i, q in enumerate(qs)]
    preds = {}
    for n, tag in enumerate(tags):
        rng = np.random.default_rng(n)
        preds[tag] = p = {}
        for kind, i, _ in keys:
            base = pw.score1[i] if kind == "pointwise" else 3
            s = int(np.clip(base + rng.integers(-1, 2), 1, 5))
            p[kind, i] = (s, s + float(rng.uniform(-0.4, 0.4)))
    for r, m in zip(pw.row_id, pw.model, strict=True):  # 두 판정의 평균이 같은 모델 하나
        if m == "m03":
            preds[run_checks.AWQ]["pointwise", r] = preds[run_checks.MERGED]["pointwise", r]
    for tag, p in preds.items():
        (tmp_path / tag).mkdir()
        for k in range(5):
            rows = [
                {"kind": kind, "id": i, "score": p[kind, i][0], "expected": p[kind, i][1]}
                for kind, i, q in keys
                if plan.fold_of_instruction[q] == k
            ]
            text = "\n".join(json.dumps(r) for r in rows)
            (tmp_path / tag / f"fold{k}.jsonl").write_text(text + "\n \n")
    return tmp_path, preds, items


def test_awq_vs_merged_direct(pw, runs):
    pred_dir, preds, _ = runs
    m, a = (
        [preds[t]["pointwise", r][0] for r in pw.row_id]
        for t in (run_checks.MERGED, run_checks.AWQ)
    )
    drops = {}
    for model in sorted(set(pw.model)):
        idx = [i for i, x in enumerate(pw.model) if x == model]
        drops[model] = sum(m[i] for i in idx) / len(idx) - sum(a[i] for i in idx) / len(idx)
    r = run_checks.awq_vs_merged(pw, pred_dir)
    pairs = list(zip(m, a, strict=True))
    assert (r["n"], r["differ"]) == (len(pw), sum(x != y for x, y in pairs))
    assert r["awq_lower"] == sum(y < x for x, y in pairs)
    means = [sum(v) / len(pw) for v in (m, a, pw.final_score)]
    assert [r["mean_merged"], r["mean_awq"], r["mean_human"]] == pytest.approx(means)
    lower, higher = (sum(s * d > 0 for d in drops.values()) for s in (1, -1))
    assert drops["m03"] == 0 and min(lower, higher) > 0
    assert (r["models_lower"], r["models_higher"]) == (lower, higher)
    assert r["models_same"] == len(drops) - lower - higher
    assert r["model_drop_range"] == pytest.approx([min(drops.values()), max(drops.values())])


def test_question_bootstrap_combines_judges(pw, runs):
    pred_dir, preds, _ = runs
    got = run_checks.question_bootstrap(pw, pred_dir, n_boot=20, seed=2)
    assert (got["n_questions"], got["n_boot"], got["seed"]) == (20, 20, 2)
    draws = run_checks.question_draws(20, 20, seed=2)
    held = make_plan(pw).holdout_models
    stats = {}
    for tag, p in preds.items():
        score = pd.Series({r: float(p["pointwise", r][0]) for r in pw.row_id})
        stats[tag] = run_checks.bootstrap_stats(pw, score, held, draws)
    seeds = [stats[t] for t in run_checks.ADAPTER.values()]
    assert list(got["judges"]) == list(preds)
    for k in ("accuracy", "mean_score", "tau_all", "tau_holdout"):
        for tag in preds:
            assert got["judges"][tag][k] == run_checks.interval(stats[tag][k])
        mean = run_checks.interval(sum(s[k] for s in seeds) / 3)
        diff = run_checks.interval(stats[run_checks.AWQ][k] - stats[run_checks.MERGED][k])
        assert _flat(got["adapter_seed_mean"][k]) == pytest.approx(_flat(mean))
        assert _flat(got["awq_minus_merged"][k]) == pytest.approx(_flat(diff))


def test_falseinfo_shift_direct(pw, runs):
    pred_dir, preds, items = runs
    got = run_checks.falseinfo_shift(pw, pred_dir, n_boot=20, seed=2)
    assert (got["n"], got["n_questions"], got["n_boot"], got["seed"]) == (6, 4, 20, 2)
    assert list(got["judges"]) == [t for t in preds if t != run_checks.ZEROSHOT]
    question = np.array([0, 1, 0, 2, 1, 3])  # 처음 나온 순서대로 번호를 붙인다
    draws = run_checks.question_draws(4, 20, seed=2)
    for tag, judge in got["judges"].items():
        for j, col in enumerate(("score", "expected")):
            p = preds[tag]
            diff = [
                p["falseinfo", i][j] - p["pointwise", o][j]
                for i, o in enumerate(items.original_row_id)
            ]
            assert judge[col] == run_checks.shift_stats(np.array(diff), question, draws)


def test_holdout_discordant_pairs_direct(pw, tmp_path, monkeypatch):
    plan = make_plan(pw)
    monkeypatch.setattr(run_checks, "make_plan", lambda _: plan)
    ranked = list(plan.holdout_models)
    # 사람 평균은 낮은 쪽부터. 가운데 둘은 사람 평균이 같아 순서가 반대일 수 없다
    human = dict(zip(ranked, (1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.5, 4.0), strict=True))
    pw = pw.assign(final_score=pw.model.map(human).fillna(pw.final_score))
    # 판정 평균: 낮은 쪽 둘의 순서를 뒤집고, 높은 쪽 둘은 동점으로 둔다
    judge = {m: 1.0 + i / 10 for i, m in enumerate(ranked)}
    judge[ranked[0]], judge[ranked[1]] = judge[ranked[1]], judge[ranked[0]]
    judge[ranked[-1]] = judge[ranked[-2]]
    (tmp_path / "t.json").write_text(json.dumps({"ranking": {"judge_means": judge}}))
    out = run_checks.holdout_discordant_pairs(pw, "t", tmp_path)
    assert out == {"pairs": 28, "discordant": 1}


def test_train_summaries(tmp_path):
    for k, (loss, runtime) in enumerate([(0.9, 7200), (0.7, 10800), (0.8, 3600)]):
        d = tmp_path / f"fold{k}_seed0"
        d.mkdir()
        metrics = {"train_loss": loss, "train_runtime": runtime}
        (d / "train_summary.json").write_text(json.dumps({"metrics": metrics}))
    assert run_checks.train_summaries(tmp_path) == {
        "runs": 3,
        "train_loss_range": [0.7, 0.9],
        "train_hours_range": [1.0, 3.0],
    }


def test_committed_report_parts_without_kudge(monkeypatch):
    """KUDGE 없이 저장소 안의 예측·기록만으로 계산되는 부분은 CI에서도 대조한다."""
    want = json.loads(run_checks.OUT.read_text())
    monkeypatch.setattr(run_checks.kd, "load_pointwise", lambda: "pw")
    needs_kudge = ("awq_vs_merged", "question_bootstrap", "falseinfo_shift")
    for part in needs_kudge:
        monkeypatch.setattr(run_checks, part, lambda pw, part=part: [part, pw])
    monkeypatch.setattr(run_checks, "holdout_discordant_pairs", lambda pw, tag: [tag, pw])
    got = run_checks.collect()
    assert {part: got.pop(part) for part in needs_kudge} == {p: [p, "pw"] for p in needs_kudge}
    tags = got.pop("holdout_discordant_pairs")
    assert tags == {t: [t, "pw"] for t in want["holdout_discordant_pairs"]}
    assert set(want) - set(got) == {*needs_kudge, "holdout_discordant_pairs"}
    got = json.loads(json.dumps(got))
    assert _flat(got) == pytest.approx(_flat({k: want[k] for k in got}))
    for part in ("question_bootstrap", "falseinfo_shift"):
        assert want[part]["n_boot"] == run_checks.N_BOOT == 1000
        assert want[part]["seed"] == run_checks.BOOT_SEED == 0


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

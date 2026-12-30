"""저장소에 넣은 예측·실행 기록에서 결과 표 밖의 비교 수치를 다시 낸다.

  python -m ko_judge.run_checks   # → reports/run_checks.json

입력은 모두 저장소에 있다(KUDGE만 `make data`로 받는다).
- outputs/predictions/{tag}/fold*.jsonl: 판정 점수·점수 분포뿐이고 응답 본문은 없다
- outputs/lora/kanana-1.5-2.1b/fold*_seed*/train_summary.json: 학습 손실·시간
- docs/kaggle_t4/vllm_*_f0.log: 부하 측정한 fold 0 서버의 vLLM 로그 발췌
- reports/metrics/*.json: 모델별 판정 평균(보류 모델 쌍 비교)

question_bootstrap은 순위 τ와 AWQ·병합 차이의 질문 표본 구간이다. 시드 3개의 최소~최대는 학습
시드에 따른 변동이고, 질문 87개를 다른 87개로 뽑았을 때의 변동은 이 구간으로 본다.
falseinfo_shift는 거짓 정보를 넣었을 때 점수가 내려간 건수와 폭을 정수 점수와 기댓값으로 잰다.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ko_judge import data as kd
from ko_judge.predict import PRED_DIR, falseinfo_items
from ko_judge.ranking import model_means
from ko_judge.splits import make_plan

MODEL = "kanana-1.5-2.1b"
ADAPTER = {s: f"lora_{MODEL}_fp16_s{s}" for s in (0, 1, 2)}
MERGED = f"lora_{MODEL}_merged_s0"
AWQ = f"lora_{MODEL}_awq_s0"
ZEROSHOT = f"zeroshot_{MODEL}"
LORA_DIR = Path("outputs/lora") / MODEL
VLLM_LOGS = {
    "merged": Path("docs/kaggle_t4/vllm_merged_f0.log"),
    "awq": Path("docs/kaggle_t4/vllm_awq_f0.log"),
}
METRICS_DIR = Path("reports/metrics")
OUT = Path("reports/run_checks.json")
N_BOOT = 1000
BOOT_SEED = 0


def load_fold(tag: str, fold: int, pred_dir: Path = PRED_DIR, col: str = "score") -> pd.Series:
    """(kind, id) → 정수 점수(col="expected"면 기댓값). 거짓 정보 응답 행도 들어 있다."""
    with (pred_dir / tag / f"fold{fold}.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows).set_index(["kind", "id"])[col]


def same_rate_by_fold(tag_a: str, tag_b: str, pred_dir: Path = PRED_DIR) -> dict[int, dict]:
    """fold마다 두 예측의 정수 점수가 같은 비율(거짓 정보 응답 포함)."""
    out = {}
    for k in range(5):
        a, b = load_fold(tag_a, k, pred_dir), load_fold(tag_b, k, pred_dir)
        if not a.index.equals(b.index):
            raise ValueError(f"fold{k}: {tag_a}와 {tag_b}의 행이 다르다")
        out[k] = {"n": len(a), "same": float((a == b).mean())}
    return out


def load_pointwise_scores(tag: str, pred_dir: Path = PRED_DIR) -> pd.Series:
    """row_id → 정수 점수 (pointwise 2,506행, 형식 실패는 NaN)."""
    s = pd.concat([load_fold(tag, k, pred_dir) for k in range(5)])
    return s.loc["pointwise"].sort_index()


def awq_vs_merged(pw: pd.DataFrame, pred_dir: Path = PRED_DIR) -> dict:
    """pointwise 2,506행에서 AWQ와 병합 모델의 정수 점수 차이."""
    m, a = load_pointwise_scores(MERGED, pred_dir), load_pointwise_scores(AWQ, pred_dir)
    df = pw.set_index("row_id").loc[m.index, ["model", "final_score"]].assign(merged=m, awq=a)
    drop = df.groupby("model")[["merged", "awq"]].mean().pipe(lambda g: g.merged - g.awq)
    return {
        "n": len(df),
        "differ": int((m != a).sum()),
        "awq_lower": int((a < m).sum()),
        "mean_merged": float(m.mean()),
        "mean_awq": float(a.mean()),
        "mean_human": float(df.final_score.mean()),
        "models_lower": int((drop > 0).sum()),
        "models_same": int((drop == 0).sum()),
        "models_higher": int((drop < 0).sum()),
        "model_drop_range": [float(drop.min()), float(drop.max())],
    }


def question_draws(n_questions: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot + 1) × 질문 수: 질문마다 뽑힌 횟수. 0행은 원래 표본(모두 1번)이다."""
    picks = np.random.default_rng(seed).integers(0, n_questions, size=(n_boot, n_questions))
    counts = [np.bincount(p, minlength=n_questions) for p in picks]
    return np.vstack([np.ones(n_questions, dtype=int), *counts])


def bootstrap_stats(
    pw: pd.DataFrame, score: pd.Series, holdout: tuple[str, ...], draws: np.ndarray
) -> dict[str, np.ndarray]:
    """표본(draws의 행)마다 정확도·평균 점수·순위 τ. 뽑힌 질문의 모든 응답을 쓴다.

    사람 순위도 같은 표본에서 다시 매긴다. 형식 실패 행은 evaluate와 같이 판정 쪽에서만 뺀다.
    """
    df = pw[["instruction", "model", "final_score"]].assign(
        score=pw.row_id.map(score).astype(float)
    )
    df["hit"] = ((df.score - df.final_score).abs() < 1).where(df.score.notna())

    def table(col: str, how: str) -> pd.DataFrame:  # 질문 × 모델
        t = df.pivot_table(index="instruction", columns="model", values=col, aggfunc=how)
        return t.reindex(columns=sorted(df.model.unique())).fillna(0)

    human = (draws @ table("final_score", "sum")) / (draws @ table("final_score", "count"))
    total, count = draws @ table("score", "sum"), draws @ table("score", "count")
    judge = total / count
    held = judge.columns.isin(holdout)

    def taus(cols) -> np.ndarray:
        pairs = zip(judge.values[:, cols], human.values[:, cols], strict=True)
        return np.array([kendalltau(j, h).statistic for j, h in pairs])

    return {
        "accuracy": ((draws @ table("hit", "sum")).sum(axis=1) / count.sum(axis=1)).values,
        "mean_score": (total.sum(axis=1) / count.sum(axis=1)).values,
        "tau_all": taus(np.ones_like(held)),
        "tau_holdout": taus(held),
    }


def interval(values: np.ndarray) -> dict:
    """0번째는 원래 표본의 값, 나머지는 부트스트랩 값 → 추정값과 95% 백분위 구간."""
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return {"value": float(values[0]), "ci95": [float(lo), float(hi)]}


def question_bootstrap(
    pw: pd.DataFrame, pred_dir: Path = PRED_DIR, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> dict:
    """질문 단위 부트스트랩 구간. 모든 판정이 같은 표본을 쓰므로 AWQ - 병합은 짝지은 차이다.

    학습 시드, 보류 모델 8개, fold 분할은 고정하므로 그 변동은 구간에 들어가지 않는다.
    """
    holdout = make_plan(pw).holdout_models
    draws = question_draws(pw.instruction.nunique(), n_boot, seed)
    stats = {
        tag: bootstrap_stats(pw, load_pointwise_scores(tag, pred_dir), holdout, draws)
        for tag in (ZEROSHOT, *ADAPTER.values(), MERGED, AWQ)
    }
    keys = list(stats[AWQ])
    seeds = [stats[t] for t in ADAPTER.values()]
    return {
        "n_questions": draws.shape[1],
        "n_boot": n_boot,
        "seed": seed,
        "judges": {t: {k: interval(v) for k, v in s.items()} for t, s in stats.items()},
        "adapter_seed_mean": {k: interval(np.mean([s[k] for s in seeds], axis=0)) for k in keys},
        "awq_minus_merged": {k: interval(stats[AWQ][k] - stats[MERGED][k]) for k in keys},
    }


def shift_stats(diff: np.ndarray, question: np.ndarray, draws: np.ndarray) -> dict:
    """점수 차이(거짓 정보를 넣은 응답 - 원래 응답)의 방향과 크기.

    한 질문에서 여러 건이 나와 서로 독립이 아니므로 구간은 질문을 복원추출해 낸다. question은 행마다
    질문 번호(draws의 열)다. 감지는 evaluate와 같이 점수가 낮아진 것이고, 동점은 감지가 아니다.
    """
    samples = [np.repeat(diff, d[question]) for d in draws]
    return {
        "lower": int((diff < 0).sum()),
        "same": int((diff == 0).sum()),
        "higher": int((diff > 0).sum()),
        "lower_by_tenth": int((diff <= -0.1).sum()),
        "questions_mean_lower": int((pd.Series(diff).groupby(question).mean() < 0).sum()),
        "detected_rate": interval(np.array([(s < 0).mean() for s in samples])),
        "median_diff": interval(np.array([np.median(s) for s in samples])),
    }


def falseinfo_shift(
    pw: pd.DataFrame, pred_dir: Path = PRED_DIR, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> dict:
    """같은 판정을 정수 점수(score)와 점수 분포의 기댓값(expected)으로 비교한다.

    기댓값은 동점이 거의 없어 차이를 구분하지 못하는 판정도 감지율이 0.5 근처다.
    제로샷은 기댓값이 없어 뺀다.
    """
    items = falseinfo_items(pw)
    question = pd.factorize(items.instruction)[0]
    draws = question_draws(question.max() + 1, n_boot, seed)
    judges = {}
    for tag in (*ADAPTER.values(), MERGED, AWQ):
        judges[tag] = {}
        for col in ("score", "expected"):
            s = pd.concat([load_fold(tag, k, pred_dir, col) for k in range(5)]).astype(float)
            corrupted = s.loc["falseinfo"].loc[items.false_id].to_numpy()
            original = s.loc["pointwise"].loc[items.original_row_id].to_numpy()
            judges[tag][col] = shift_stats(corrupted - original, question, draws)
    return {
        "n": len(items),
        "n_questions": draws.shape[1],
        "n_boot": n_boot,
        "seed": seed,
        "judges": judges,
    }


def holdout_discordant_pairs(pw: pd.DataFrame, tag: str, metrics_dir: Path = METRICS_DIR) -> dict:
    """보류 모델 쌍 중 판정 평균의 순서가 사람 평균과 반대인 쌍."""
    judge = json.loads((metrics_dir / f"{tag}.json").read_text())["ranking"]["judge_means"]
    human = model_means(pw, "final_score")
    pairs = list(itertools.combinations(make_plan(pw).holdout_models, 2))
    flipped = [(x, y) for x, y in pairs if (judge[x] - judge[y]) * (human[x] - human[y]) < 0]
    return {"pairs": len(pairs), "discordant": len(flipped)}


def train_summaries(lora_dir: Path = LORA_DIR) -> dict:
    files = sorted(lora_dir.glob("fold*_seed*/train_summary.json"))
    m = [json.loads(f.read_text())["metrics"] for f in files]
    loss = [x["train_loss"] for x in m]
    hours = [x["train_runtime"] / 3600 for x in m]
    return {
        "runs": len(m),
        "train_loss_range": [min(loss), max(loss)],
        "train_hours_range": [min(hours), max(hours)],
    }


PROMPT_TPS = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s.*Running: (\d+) reqs")
KV_TOKENS = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
WEIGHTS_GIB = re.compile(r"Model loading took ([\d.]+) GiB")


def vllm_log(path: Path) -> dict:
    """프롬프트 처리량은 0이 아닌 10초 간격 기록 전부(점수 판정 + 부하 측정 구간)."""
    text = path.read_text(encoding="utf-8")
    hits = [(float(t), int(r)) for t, r in PROMPT_TPS.findall(text) if float(t) > 0]
    tps = np.array([t for t, _ in hits])
    running = pd.Series([r for _, r in hits]).value_counts().sort_index()
    return {
        "weights_gib": float(WEIGHTS_GIB.search(text).group(1)),
        "kv_cache_tokens": int(KV_TOKENS.search(text).group(1).replace(",", "")),
        "attention_backend": "TRITON_ATTN" if "Using TRITON_ATTN" in text else None,
        "marlin_kernel": "MarlinLinearKernel" in text,
        "prompt_tps_intervals": len(tps),
        "prompt_tps_median": float(np.median(tps)),
        "prompt_tps_p10_p90": [float(x) for x in np.percentile(tps, [10, 90])],
        "running_reqs_counts": {int(k): int(v) for k, v in running.items()},
    }


def collect() -> dict:
    pw = kd.load_pointwise()
    seed_pairs = {
        f"s{a}_vs_s{b}": same_rate_by_fold(ADAPTER[a], ADAPTER[b])
        for a, b in itertools.combinations(ADAPTER, 2)
    }
    return {
        "adapter_s0_vs_merged": same_rate_by_fold(ADAPTER[0], MERGED),
        "adapter_seed_pairs": seed_pairs,
        "awq_vs_merged_by_fold": same_rate_by_fold(AWQ, MERGED),
        "awq_vs_merged": awq_vs_merged(pw),
        "question_bootstrap": question_bootstrap(pw),
        "falseinfo_shift": falseinfo_shift(pw),
        "holdout_discordant_pairs": {t: holdout_discordant_pairs(pw, t) for t in (MERGED, AWQ)},
        "train": train_summaries(),
        "vllm_f0": {k: vllm_log(p) for k, p in VLLM_LOGS.items()},
    }


def main() -> None:
    out = collect()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

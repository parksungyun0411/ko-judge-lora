"""결과·건당 비용 표 생성. GPU 시간당 요금($/h)은 입력으로 받는다.

  $/100만 건 = GPU $/h ÷ (건/s × 3600) × 1,000,000

측정 파일이 없는 칸은 '측정 전'으로 둔다. 숫자를 지어내지 않는다.
요청이 하나라도 실패한 부하 시험은 처리량·지연·비용 대신 실패 수를 적는다.
report.yaml의 행에 `not_run: 사유`가 있으면 그 행은 '측정 안 함'으로 두고 사유를 표 아래에 적는다.

  python -m ko_judge.cost --gpu-usd-per-hour 0.69 --gpu-name "RTX 4090"
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

PENDING = "측정 전"
NOT_RUN = "측정 안 함"
SECONDS_PER_HOUR = 3600


def usd_per_million(gpu_usd_per_hour: float, items_per_s: float) -> float:
    if gpu_usd_per_hour < 0:
        raise ValueError("요금은 0 이상")
    if items_per_s <= 0:
        raise ValueError("처리량은 양수")
    return gpu_usd_per_hour / (items_per_s * SECONDS_PER_HOUR) * 1_000_000


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt(value, spec: str) -> str:
    return PENDING if value is None else format(value, spec)


COLUMNS = (
    # (헤더, 지표 경로, 서식)
    ("off-by-0.5 정확도", ("agreement", "all", "paper_acc"), ".4f"),
    ("피어슨 r", ("agreement", "all", "pearson"), ".3f"),
    ("τ (31개 모델)", ("ranking", "tau_all"), ".3f"),
    ("τ (보류 8개)", ("ranking", "tau_holdout"), ".3f"),
    ("거짓 정보 감지율", ("falseinfo", "detected_rate"), ".3f"),
)


def metric_value(m: dict | None, path: tuple[str, ...], spec: str) -> str:
    """단일 실행 파일이면 값, 시드 묶음 파일이면 '평균 (최소~최대, n)'."""
    if m is None:
        return PENDING
    if "seeds" in m:
        s = m["seeds"].get(".".join(path))
        if not s:
            return PENDING
        return (
            f"{format(s['mean'], spec)} ({format(s['min'], spec)}~{format(s['max'], spec)}, "
            f"n={s['n_seeds']})"
        )
    v = m
    for k in path:
        v = v.get(k) if isinstance(v, dict) else None
    return _fmt(v, spec)


def build_rows(report_cfg: dict, reports_dir: Path, gpu_usd_per_hour: float | None) -> list[dict]:
    rows = []
    for r in report_cfg["rows"]:
        if r.get("not_run"):
            rows.append({"name": r["name"], "not_run": r["not_run"]})
            continue
        m = _load(reports_dir / "metrics" / f"{r['metrics']}.json") if r.get("metrics") else None
        t = (
            _load(reports_dir / "throughput" / f"{r['throughput']}.json")
            if r.get("throughput")
            else None
        )
        failed = None
        if t and t.get("errors"):
            failed = f"실패 {t['errors']}/{t['errors'] + t['completed']}건"
            t = None
        ips = t.get("items_per_s") if t else None
        rows.append(
            {
                "name": r["name"],
                "cells": [metric_value(m, path, spec) for _, path, spec in COLUMNS],
                "items_per_s": ips,
                "p95_ms": t["latency_p95_s"] * 1000 if t and t.get("latency_p95_s") else None,
                "usd_per_million": (
                    usd_per_million(gpu_usd_per_hour, ips)
                    if ips and gpu_usd_per_hour is not None
                    else None
                ),
                "has_throughput_row": bool(r.get("throughput")),
                "load_test_failed": failed,
            }
        )
    return rows


def render_markdown(
    rows: list[dict], gpu_usd_per_hour: float | None, gpu_name: str, price_note: str = ""
) -> str:
    rate = f"${gpu_usd_per_hour}/h" if gpu_usd_per_hour is not None else PENDING
    head = ["구성", *(c[0] for c in COLUMNS), "건/s", "p95 (ms)", "$/100만 건"]
    lines = [f"GPU: {gpu_name or PENDING} · 요금 {rate}", ""]
    if price_note:
        lines += [f"요금 근거: {price_note}", ""]
    lines += ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    reasons: dict[str, list[str]] = {}  # 사유 → 행 이름. 같은 사유는 한 줄로 묶는다
    for r in rows:
        if "not_run" in r:
            reasons.setdefault(r["not_run"], []).append(r["name"])
            lines.append("| " + " | ".join([r["name"]] + [NOT_RUN] * (len(head) - 1)) + " |")
            continue
        if r["load_test_failed"]:
            speed = [r["load_test_failed"]] * 3
        elif r["has_throughput_row"]:
            speed = [
                _fmt(r["items_per_s"], ".2f"),
                _fmt(r["p95_ms"], ".0f"),
                _fmt(r["usd_per_million"], ".2f"),
            ]
        else:
            speed = ["-"] * 3
        lines.append("| " + " | ".join([r["name"], *r["cells"], *speed]) + " |")
    if reasons:
        lines += ["", f"{NOT_RUN} 사유:", ""]
        lines += [f"- {', '.join(names)}: {reason}" for reason, names in reasons.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-usd-per-hour", type=float, default=None)
    p.add_argument("--gpu-name", default="")
    p.add_argument("--price-note", default="", help="요금 출처 (예: Colab 종량제 단가 × T4 소비율)")
    p.add_argument("--config", default="configs/report.yaml")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--out", default="reports/RESULTS.md")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rows = build_rows(cfg, Path(args.reports_dir), args.gpu_usd_per_hour)
    table = render_markdown(rows, args.gpu_usd_per_hour, args.gpu_name, args.price_note)
    header = (
        "# 결과\n\n`make report`가 reports/metrics·reports/throughput에서 생성한다. "
        "손으로 고치지 않는다.\n\n"
        "판정 지표는 모두 정수 판정 기준이다(제로샷은 `[RESULT]` 정수, LoRA는 점수 분포의 argmax). "
        "LoRA의 기댓값(연속 점수) 지표는 reports/metrics/*.json의 `expected`에 따로 있다. "
        "거짓 정보 감지율은 정수와 기댓값의 결과가 크게 달라 reports/run_checks.json의 "
        "`falseinfo_shift`에 나란히 두었다.\n\n"
        "괄호는 시드 범위(최소~최대, 시드 수)이며 질문 표본 구간은 아니다. "
        "질문 표본 구간은 reports/run_checks.json의 `question_bootstrap`에 있다.\n\n"
    )
    Path(args.out).write_text(header + table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()

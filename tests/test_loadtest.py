import asyncio
import functools
import json

import httpx
import pytest

from ko_judge import loadtest
from ko_judge.generation import OpenAIBackend, default_base_url


def test_percentile_nearest_rank():
    v = [float(i) for i in range(1, 101)]
    assert loadtest.percentile(v, 95) == 95.0
    assert loadtest.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert loadtest.percentile(v, 100) == 100.0 and loadtest.percentile(v, 0.1) == 1.0
    with pytest.raises(ValueError, match="빈 목록"):
        loadtest.percentile([], 95)
    for q in (0, 101):
        with pytest.raises(ValueError, match="q는"):
            loadtest.percentile(v, q)


def test_summarize_hand_computed():
    r = loadtest.summarize([float(i) for i in range(1, 201)], wall_s=4.0, errors=3)
    assert (r["completed"], r["errors"], r["wall_s"], r["items_per_s"]) == (200, 3, 4.0, 50.0)
    assert [r[f"latency_p{q}_s"] for q in (50, 95, 99)] == [100.0, 190.0, 198.0]
    assert loadtest.summarize([1.0], wall_s=0.0, errors=0)["items_per_s"] == 0.0
    assert loadtest.summarize([0.5], wall_s=0.5, errors=0)["items_per_s"] == 2.0


def test_payloads():
    b = OpenAIBackend("http://x/v1/", "m")
    s = b.score_payload([{"role": "user", "content": "q"}])
    assert b.url == "http://x/v1/chat/completions"
    assert s["max_tokens"] == 1 and s["logprobs"] and s["top_logprobs"] == 20
    assert s["temperature"] == 0.0
    j = b.judge_payload([], seed=7)
    assert j["temperature"] == 0.3 and j["max_tokens"] == 512 and j["seed"] == 7


def test_default_base_url_follows_port(monkeypatch):
    """scripts/with_vllm.sh가 PORT로 띄운 서버를 predict·loadtest 기본값이 따라간다."""
    monkeypatch.delenv("PORT", raising=False)
    assert default_base_url() == "http://localhost:8000/v1"
    monkeypatch.setenv("PORT", "8001")
    assert default_base_url() == "http://localhost:8001/v1"


def _mock(monkeypatch, module, handler):
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)),
    )


def test_run_against_mock_server(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(500) if len(seen) == 7 else httpx.Response(200, json={})

    _mock(monkeypatch, loadtest, handler)
    msgs = [[{"role": "user", "content": str(i)}] for i in range(25)]
    res = asyncio.run(loadtest.run(OpenAIBackend("http://mock/v1", "m"), msgs, 4, 5))
    assert len(seen) == 25 and res["completed"] == 19 and res["errors"] == 1
    assert 0 < res["latency_p50_s"] <= res["latency_p99_s"] <= res["wall_s"] < 60


def test_run_leaves_warmup_out(monkeypatch):
    """예열 요청은 성공도 실패도 세지 않고, 동시 요청 수는 정한 값을 넘지 않는다."""
    order, active, peak = [], 0, 0

    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1
        order.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(500 if len(order) <= 5 else 200, json={})

    _mock(monkeypatch, loadtest, handler)
    msgs = [[{"role": "user", "content": str(i)}] for i in range(25)]
    res = asyncio.run(loadtest.run(OpenAIBackend("http://mock/v1", "m"), msgs, 4, 5))
    assert res["completed"] == 20 and res["errors"] == 0 and peak == 4
    assert set(order[:5]) == {"0", "1", "2", "3", "4"}


def test_score_and_judge_against_mock(monkeypatch):
    from ko_judge import generation

    calls = {"n": 0}
    seeds = []

    def handler(request):
        body = json.loads(request.content)
        if body["max_tokens"] == 1:
            top = [{"token": "4", "logprob": -0.1}, {"token": "5", "logprob": -2.4}]
            return httpx.Response(
                200, json={"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}
            )
        calls["n"] += 1
        seeds.append(body["seed"])
        text = "형식 없음" if calls["n"] == 1 else "Feedback: 무난 [RESULT] 3"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    _mock(monkeypatch, generation, handler)
    b = OpenAIBackend("http://mock/v1", "m", concurrency=1)
    s = b.score([[{"role": "user", "content": "q"}]])[0]
    assert max(s["dist"], key=s["dist"].get) == 4
    j = b.judge([[{"role": "user", "content": "q"}]], seed=0)[0]
    assert j["score"] == 3 and j["attempts"] == 2  # 첫 응답은 형식 실패 → 재시도
    assert seeds == [0, 1]  # 같은 시드로 다시 물으면 같은 출력이 나온다


@pytest.mark.parametrize(("kwargs", "attempts"), [({}, 4), ({"retries": 1}, 2)])
def test_judge_gives_up_after_retries(monkeypatch, kwargs, attempts):
    from ko_judge import generation

    seeds = []

    def handler(request):
        seeds.append(json.loads(request.content)["seed"])
        text = None if len(seeds) == attempts else f"형식 없음 {len(seeds)}"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    _mock(monkeypatch, generation, handler)
    j = OpenAIBackend("http://mock/v1", "m").judge([[]], seed=5, **kwargs)[0]
    assert j == {"score": None, "attempts": attempts, "output": ""}
    assert seeds == [5 + i for i in range(attempts)]


def test_server_error_is_not_a_judgment(monkeypatch):
    from ko_judge import generation

    _mock(monkeypatch, generation, lambda request: httpx.Response(500, json={"choices": []}))
    with pytest.raises(httpx.HTTPStatusError):
        OpenAIBackend("http://mock/v1", "m").judge([[]])


def test_score_without_tokens_is_a_failure(monkeypatch):
    from ko_judge import generation

    body = {"choices": [{"logprobs": {"content": []}}]}
    _mock(monkeypatch, generation, lambda request: httpx.Response(200, json=body))
    s = OpenAIBackend("http://mock/v1", "m").score([[]])[0]
    assert s["dist"] is None and 0 < s["latency_s"] < 60

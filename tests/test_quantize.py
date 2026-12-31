"""AWQ 보정 행. GPU 라이브러리 자리에 가짜 모듈을 넣어 main을 끝까지 돌린다."""

import sys
from types import SimpleNamespace

import pytest

from ko_judge import quantize
from ko_judge.splits import make_plan


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize):
        return [m["content"] for m in messages]

    def save_pretrained(self, out):
        pass


@pytest.mark.parametrize("fold", [0, 3])
def test_calibration_uses_only_train_rows_of_the_fold(pw, monkeypatch, fold):
    """보정에 test 질문이나 보류 모델이 섞이면 AWQ 지표가 본 적 있는 행으로 재는 값이 된다."""
    calls = {}
    model = SimpleNamespace(save_pretrained=lambda out, save_compressed: calls.update(out=out))
    dataset = SimpleNamespace(
        from_dict=lambda d: SimpleNamespace(map=lambda fn, remove_columns: d["text"])
    )
    pretrained = {
        "AutoModelForCausalLM": SimpleNamespace(from_pretrained=lambda path, dtype: model),
        "AutoTokenizer": SimpleNamespace(from_pretrained=lambda path: FakeTokenizer()),
    }
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(**pretrained))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=dataset))
    monkeypatch.setitem(sys.modules, "llmcompressor", SimpleNamespace(oneshot=calls.update))
    monkeypatch.setattr(quantize.compat, "apply", lambda: True)
    monkeypatch.setattr(quantize, "build_recipe", lambda: None)
    monkeypatch.setattr(quantize, "load_pointwise", lambda: pw)
    argv = ["quantize", "--model-dir", "m", "--out", "o", "--fold", str(fold)]
    monkeypatch.setattr(sys, "argv", [*argv, "--num-samples", str(len(pw))])
    quantize.main()

    train = pw[make_plan(pw).train_mask(pw, fold)]
    assert 0 < len(train) < len(pw)
    assert calls["num_calibration_samples"] == len(train) and calls["out"] == "o"
    used = [(prompt, answer) for prompt, answer in calls["dataset"]]
    want = [
        (quantize.score_only_messages(r.judge_query)[0]["content"], str(r.score1))
        for r in train.itertuples()
    ]
    assert sorted(used) == sorted(want)

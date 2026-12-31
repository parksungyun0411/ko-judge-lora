import http.server
import threading

import pytest
from conftest import needs_data

from ko_judge import data as kd


def test_hash_check_rejects_mismatch(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a\n1\n")
    with pytest.raises(ValueError, match="sha256"):
        kd.check_hash(p, "0" * 64)
    kd.check_hash(p, kd.sha256_file(p))


@pytest.fixture
def flaky_source(tmp_path, monkeypatch):
    """첫 응답은 1,000바이트라고 하고 100바이트만 보내고, 그다음부터는 모두 보내는 서버."""
    body = b"a,b\n" + b"1,2\n" * 249
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:100] if len(hits) == 1 else body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    full = tmp_path / "full"
    full.write_bytes(body)
    url = f"http://127.0.0.1:{server.server_port}/x.csv"
    monkeypatch.setattr(kd, "SOURCES", {"x": kd.Source("x.csv", url, kd.sha256_file(full))})
    yield tmp_path / "data", hits
    server.shutdown()
    server.server_close()


def test_interrupted_download_recovers(flaky_source):
    data_dir, hits = flaky_source
    with pytest.raises((OSError, ValueError)):
        kd.download(data_dir)
    assert list(data_dir.iterdir()) == []  # 끊긴 파일을 남기지 않는다
    kd.download(data_dir)
    assert len(kd.load("x", data_dir)) == 249
    kd.download(data_dir)
    assert len(hits) == 2  # 해시가 맞으면 다시 받지 않는다


def test_truncated_file_is_not_loaded_and_is_replaced(flaky_source):
    """예전 방식으로 받다 끊긴 파일이 최종 이름으로 남아 있는 경우."""
    data_dir, hits = flaky_source
    hits.append("first")
    data_dir.mkdir()
    (data_dir / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="sha256"):
        kd.load("x", data_dir)
    kd.download(data_dir)
    assert len(kd.load("x", data_dir)) == 249


def test_load_cleans_labels_and_numbers_rows(tmp_path, monkeypatch):
    tables = {
        "pointwise": "type,v\nx\x08,7\ny,8\n",
        "pointwise_false": "type,v\nwo\x08rd,1\n",
        "pairwise_false": "position,v\nA\x08,1\n",
    }
    sources = {}
    for key, text in tables.items():
        path = tmp_path / f"{key}.csv"
        path.write_text(text)
        sources[key] = kd.Source(path.name, "", kd.sha256_file(path))
    monkeypatch.setattr(kd, "SOURCES", sources)
    # 백스페이스 문자는 거짓 정보 두 파일의 라벨에서만 지운다
    assert kd.load("pointwise_false", tmp_path)["type"].tolist() == ["word"]
    assert kd.load("pairwise_false", tmp_path)["position"].tolist() == ["A"]
    pw = kd.load_pointwise(tmp_path)
    assert pw.columns[0] == "row_id" and pw.row_id.tolist() == [0, 1]
    assert pw["type"].tolist() == ["x\x08", "y"]
    with pytest.raises(FileNotFoundError, match="make data"):
        kd.load("pointwise", tmp_path / "none")


def test_sources_are_pinned():
    for s in kd.SOURCES.values():
        assert len(s.sha256) == 64
        assert kd.GITHUB_COMMIT in s.url or kd.HF_REVISION in s.url


@needs_data
def test_reported_contents_hold():
    pw = kd.load_pointwise()
    assert len(pw) == 2506 and pw.instruction.nunique() == 87 and pw.model.nunique() == 31
    assert {"score1", "score2", "final_score"} <= set(pw.columns)
    assert ((pw.score1 + pw.score2) / 2 == pw.final_score).all()
    assert len(kd.load("pairwise")) == 818
    pf = kd.load("pointwise_false")
    assert len(pf) == 54 and len(kd.load("pairwise_false")) == 54
    assert set(pf["type"]) == {"word", "sentence", "general"}  # \x08 제거 확인


@needs_data
def test_two_point_disagreements_are_in_the_release():
    """논문 3.2절은 1점 넘게 갈린 사례를 뺐다고 적었지만 배포본에는 2점 차이 405행이 있다."""
    pw = kd.load_pointwise()
    assert int(((pw.score1 - pw.score2).abs() == 2).sum()) == 405

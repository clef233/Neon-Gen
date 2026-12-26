import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier, Event
from zipfile import ZipFile

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

import app
from neongen.__main__ import main
from neongen.tables import MAX_FILE, export_table, read_table

SAMPLE = "标识,类型,题一,题二\n001,None,1,5\n002,NA,2,4\n003,,3,3\n004,甲,4,\n"


def workbook_bytes(*rows):
    book = Workbook()
    for row in rows:
        book.active.append(row)
    book.create_sheet("ignored").append(["=1+2"])
    output = BytesIO()
    book.save(output)
    return output.getvalue()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030"])
def test_import_labels_and_missing(encoding):
    frame = read_table("调查.CSV", SAMPLE.encode(encoding))
    assert frame["标识"].tolist() == ["001", "002", "003", "004"]
    assert frame["类型"].dropna().tolist() == ["None", "NA", "甲"]
    assert pd.isna(frame["类型"][2])
    assert str(frame["题二"].dtype) == "Int64"
    assert frame["题二"].isna().sum() == 1
    for suffix in [".csv", ".xlsx"]:
        saved = export_table(frame, suffix)
        pd.testing.assert_frame_equal(frame, read_table("x" + suffix, saved))


def test_xlsx_specific_types_and_formulas():
    import datetime

    xlsx = workbook_bytes(
        ["day", "flag", "answer"], [datetime.date(2022, 1, 2), True, "0100"], [None, False, "0200"]
    )
    data = read_table("book.xlsx", xlsx)
    assert data.day.str.startswith("2022-01-02")[0]
    assert data.flag.dtype.name == "boolean"
    assert data.answer.tolist() == ["0100", "0200"]
    with pytest.raises(ValueError, match="公式"):
        read_table("formula.xlsx", workbook_bytes(["formula"], ["=1+2"], [3]))


def test_broken_zip_and_xml():
    with pytest.raises(ValueError):
        read_table("example.xlsx", b"invalid")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as zipped:
        zipped.writestr("[Content_Types].xml", b"<Types><bad>")
    with pytest.raises(ValueError):
        read_table("x.xlsx", buffer.getvalue())


def test_spreadsheet_escapes_text_but_not_negative_numbers():
    data = pd.DataFrame(
        {
            "=header": ["=1+1", " +123", "\t@code", "-text", "#N/A"],
            "number": [-10, -20, -14, -23, -11],
        }
    )
    csv_data = export_table(data, ".csv").decode("utf-8-sig")
    assert csv_data.startswith("'=header,number")
    for fragment in ["'=1+1,-10", "' +123", "'\t@code", "'-text"]:
        assert fragment in csv_data
    book = load_workbook(BytesIO(export_table(data, ".xlsx")))
    assert all(c.data_type == "s" for c in book.active["A"])
    assert book.active["A2"].value == "=1+1"
    assert book.active["B2"].value == -10


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"a,\n1,2\n3,4",
        b"a,a \n1,2\n3,4",
        b"a,b\n1,2",
        b"x,y\n,\n,",
        b"a\n1\n2,3",
        b"bad\n1\n\x00",
        b'x\n"unclosed\nvalue',
        b"x\ninf\n2",
        b"x\n" + b"a" * 4097 + b"\nb",
        b"x\n1e101\n1",
        b"n" * 129 + b"\n1\n2",
        (",".join(str(i) for i in range(129)) + "\n").encode(),
    ],
)
def test_invalid_csv(payload):
    with pytest.raises(ValueError):
        read_table("demo.csv", payload)


def test_file_limits():
    with pytest.raises(ValueError, match="8 MiB"):
        read_table("demo.csv", b"a" * (MAX_FILE + 1))
    with pytest.raises(ValueError, match="xlsx"):
        read_table("bad.xls", SAMPLE.encode())
    with pytest.raises(ValueError, match="50,000"):
        read_table("many.csv", b"q\n" + b"1\n" * 50001)


def test_cli_creates_report_omits_excluded_column_and_refuses_overwrite(tmp_path, capsys):
    src = tmp_path / "input.csv"
    src.write_text(SAMPLE, encoding="utf-8")
    out = tmp_path / "out.xlsx"
    report = tmp_path / "report.json"
    args = [
        str(src),
        "-o",
        str(out),
        "--report",
        str(report),
        "--exclude",
        "标识",
        "--scale",
        "题一",
        "题二",
        "--reverse",
        "题二",
        "--rows",
        "81",
        "--seed",
        "0",
        "--joint",
        "题一",
        "题二",
        "--balanced",
    ]
    main(args)
    assert "81" in capsys.readouterr().out
    data = read_table(out.name, out.read_bytes())
    assert data.shape == (81, 3)
    assert list(data) == ["类型", "题一", "题二"]
    content = report.read_text(encoding="utf-8")
    assert "标识" not in content
    assert json.loads(content)["scale"]["real"] == {"alpha": 1, "rows": 3}
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert content == report.read_text(encoding="utf-8")


@pytest.fixture
def client():
    with TestClient(app.app) as c:
        yield c


def post(client, options=None, content=None, **kwargs):
    if content is None:
        content = SAMPLE.encode()
    return client.post(
        "/api/generate",
        files={"file": ("input.csv", content)},
        data={"options": json.dumps(options or {})},
        **kwargs,
    )


def test_static_assets_and_api(client):
    page = client.get("/")
    assert page.status_code == 200 and "问卷数据合成" in page.text
    assert "no-store" in page.headers["cache-control"]
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for asset in ["app.js", "report.js", "ui.js", "style.css", "models.svg", "mark.svg"]:
        assert client.get("/static/" + asset).status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/static/../generator.py").status_code == 404
    config = client.get("/api/config").json()
    assert "cart" in config["methods"]
    assert not any("tabpfn" in name for name in config["methods"])
    data = client.get("/api/example").content
    assert data == app.EXAMPLE.read_bytes()
    inspect = client.post("/api/inspect", files={"file": (config["example"], data)})
    assert inspect.status_code == 200
    assert inspect.json()["rows"] == 9 and len(inspect.json()["columns"]) == 7
    result = post(client, content=data).json()
    assert len(result["preview"]) == 50
    assert result["report"]["synthetic_rows"] == 100
    assert result["report"]["matched_rows"] <= 100
    for ext, file in result["files"].items():
        frame = read_table("generated." + ext, base64.b64decode(file))
        assert frame.shape == (100, 7)
        assert app.preview(frame) == result["preview"]


def test_grouped_web_and_cli_match_without_exporting_group_names(client, tmp_path):
    source = "private_cluster,a,b\n" + "\n".join(
        f"secret_house_{i // 3},{i % 4},{i % 3}" for i in range(60)
    )
    response = post(
        client, {"holdout": 20, "holdout_group": "private_cluster"}, content=source.encode()
    )
    assert response.status_code == 200
    data = response.json()
    assert data["summary"]["train_groups"] == 16
    assert data["report"]["holdout_groups"] == 4
    assert "private_cluster" not in response.text and "secret_house" not in response.text
    for suffix, payload in data["files"].items():
        assert list(read_table("out." + suffix, base64.b64decode(payload))) == ["a", "b"]
    src, path = tmp_path / "input.csv", tmp_path / "summary.json"
    src.write_text(source)
    main(
        [str(src), "--holdout", "20", "--holdout-group", "private_cluster", "--summary", str(path)]
    )
    assert json.loads(path.read_text()) == data["summary"]


def test_api_exclusion_correct_types_and_nulls(client):
    result = post(
        client,
        {
            "exclude": ["标识"],
            "categorical": ["类型"],
            "n_samples": 20,
            "joint": ["题一", "题二"],
            "balanced": True,
        },
    )
    assert result.status_code == 200
    data = result.json()
    assert "标识" not in result.text
    assert len(data["preview"][0]) == 3
    assert any(row[0] is None for row in data["preview"])
    assert all(row[0] in {"None", "NA", "甲", None} for row in data["preview"])
    assert len(data["report"]["pairs"]) == 3
    assert set(data["files"]) == {"csv", "xlsx"}
    brief = data["summary"]
    assert brief["joint_fields"] == 2 and brief["balanced"]
    assert brief["train_match"] == data["report"]["train_match"]
    assert not any(
        value in json.dumps(brief, ensure_ascii=False) for value in ("甲", "类型", "题一")
    )


@pytest.mark.parametrize(
    "options",
    [
        {"method": "tabpfn-v4"},
        {"allow_remote": True},
        {"method": "tabpfn-v3.5"},
        {"method": "copula"},
        {"n_samples": 10001},
        {"n_samples": "25"},
        {"reverse": ["标识"]},
        {"exclude": ["标识", "类型", "题一", "题二"]},
    ],
)
def test_invalid_web_options(client, options, monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "must-not-be-used")
    result = post(client, options)
    assert result.status_code == 422
    assert result.json()["detail"]
    assert "must-not-be-used" not in result.text


def test_saturation_and_invalid_requests(client):
    assert client.post("/api/inspect", data={"x": 5}).status_code == 422
    assert (
        client.post(
            "/api/generate", files={"file": ("x.csv", SAMPLE.encode())}, data={"options": "{oops"}
        ).status_code
        == 422
    )
    assert post(client, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert post(client, headers={"content-length": "9000000"}).status_code == 413
    with app.generation_slot:
        assert post(client).status_code == 429
        assert client.get("/healthz").status_code == 200
    assert post(client).status_code == 200


def test_processing_failure_does_not_expose_records_or_poison_next_job(client, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("mock-secret-cell")

    with monkeypatch.context() as scoped:
        scoped.setattr(app, "generate_report", fail)
        res = post(client)
        assert res.status_code == 422
        assert "mock-secret-cell" not in res.text + caplog.text
    assert post(client).status_code == 200


def test_default_sampler_requires_no_neural_imports(client, monkeypatch):
    for name in ("torch", "streamlit", "tabpfn", "tabpfn_client", "ctgan"):
        monkeypatch.setitem(sys.modules, name, None)
    assert post(client, {"method": "cart"}).status_code == 200


def test_review_numeric_ids_and_exclusion_before_sampling(client):
    content = "受访者编号,年龄\n1004,32\n1005,33\n1006,42\n".encode()
    res = client.post("/api/inspect", files={"file": ("example.csv", content)}).json()
    assert res["columns"][0]["review"] is True
    assert res["columns"][1]["review"] is False
    result = post(client, {"exclude": ["受访者编号"], "n_samples": 3}, content).json()
    assert "受访者编号" not in json.dumps(result, ensure_ascii=False)
    assert all(len(row) == 1 for row in result["preview"])


def test_scorecard_route_is_static_across_uploads(client):
    endpoint = "/benchmarks"
    response = client.get(endpoint, headers={"Accept-Encoding": "br, gzip"})
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["cache-control"] == "no-store"
    assert int(response.headers["content-length"]) < len(response.content)
    assert "scores-data" in response.text and '"kmarginal":' in response.text
    assert "唯一保密标记" not in response.text
    generated = post(client, content="字段\n唯一保密标记\n样本二".encode())
    assert generated.status_code == 200
    assert "content-encoding" not in generated.headers
    assert generated.headers["cache-control"] == "no-store"
    for enc in ("identity", "gzip;q=0, br", "gzip;q=0.000, *", "xgzip", ""):
        identity = client.get(endpoint, headers={"Accept-Encoding": enc})
        assert "content-encoding" not in identity.headers
        assert identity.headers["vary"] == "Accept-Encoding"
        assert identity.content == response.content


def test_concurrent_scorecard_requests_render_once_and_allow_health_checks(client, monkeypatch):
    ready, release = Event(), Event()
    barrier = Barrier(3, timeout=15)
    calls = []
    expected = "公开的汇总结果" * 512

    def render():
        calls.append(1)
        ready.set()
        assert release.wait(timeout=15)
        return expected

    def read(enc):
        barrier.wait()
        return client.get("/benchmarks", headers={"Accept-Encoding": enc})

    monkeypatch.setattr(app, "render_scorecard", render)
    app._scorecard_bytes.cache_clear()
    try:
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(read, enc) for enc in ("gzip", "identity", "br, GZip; q=0.5")]
            try:
                assert ready.wait(timeout=15)
                assert client.get("/healthz").json() == {"status": "ok"}
            finally:
                release.set()
            pages = [f.result() for f in futures]
        assert [p.headers.get("content-encoding") for p in pages] == ["gzip", None, "gzip"]
        assert all(p.text == expected for p in pages)
        assert len(calls) == 1
    finally:
        app._scorecard_bytes.cache_clear()


def test_failed_public_scorecard_can_be_retried(client, monkeypatch):
    calls = []

    def render():
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("archive not ready")
        return "restored"

    monkeypatch.setattr(app, "render_scorecard", render)
    app._scorecard_bytes.cache_clear()
    try:
        with pytest.raises(ValueError, match="archive not ready"):
            client.get("/benchmarks")
        assert client.get("/benchmarks").text == "restored"
        assert len(calls) == 2
    finally:
        app._scorecard_bytes.cache_clear()

"""Stateless local web workbench. Start with python app.py."""

import argparse
import gzip
import logging
import re
from base64 import b64encode
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import BoundedSemaphore, Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from benchmarks.scorecard import render as render_scorecard
from neongen.engine import Options, generate_report, read_input
from neongen.schema import categoricals, data_warnings, is_numeric, possible_identifier
from neongen.summary import aggregate_report
from neongen.tables import MAX_FILE, export_table, read_table

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
WEB = ROOT / "web"
EXAMPLE = ROOT / "问卷调查数据示例.csv"
MAX_OUTPUT_ROWS = 10_000
MAX_OUTPUT_CELLS = 250_000
METHODS = ["cart", "tree-adaptive", "chow-liu", "copula", "independent"]
if find_spec("ctgan"):
    METHODS.append("ctgan")

# CTGAN changes process-global RNG state during training. Bound concurrent work
# and keep health checks responsive while a generation is running.
generation_slot = BoundedSemaphore(1)
scorecard_lock = Lock()
app = FastAPI(title="Neon-Gen", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.middleware("http")
async def protect_uploads(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or len(length) > 10 or int(length) > MAX_FILE + 65536:
            return JSONResponse({"detail": "请提供文件大小，文件不能超过 8 MiB"}, status_code=413)
        if request.headers.get("sec-fetch-site") not in {None, "same-origin", "none"}:
            return JSONResponse({"detail": "仅接受同源请求"}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'"
    )
    return response


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@lru_cache(maxsize=1)
def _scorecard_bytes():
    """Cache only the public archive. Never retain a request or uploaded table."""
    page = render_scorecard().encode("utf-8")
    return page, gzip.compress(page, compresslevel=5, mtime=0)


def _accepts_gzip(header):
    for item in header.lower().split(","):
        name, sep, weight = item.strip().partition(";")
        if name.strip() != "gzip":
            continue
        if not sep:
            return True
        match = re.fullmatch(r"q\s*=\s*(0(?:\.\d{0,3})?|1(?:\.0{0,3})?)", weight.strip())
        if match and float(match[1]) > 0:
            return True
    return False


@app.get("/benchmarks", response_class=HTMLResponse)
def benchmarks(request: Request):
    # lru_cache alone can execute several cold renders concurrently.
    with scorecard_lock:
        plain, compressed = _scorecard_bytes()
    headers = {"Vary": "Accept-Encoding"}
    if _accepts_gzip(",".join(request.headers.getlist("accept-encoding"))):
        headers["Content-Encoding"] = "gzip"
        return HTMLResponse(compressed, headers=headers)
    return HTMLResponse(plain, headers=headers)


@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    return {
        "methods": METHODS,
        "max_rows": MAX_OUTPUT_ROWS,
        "max_cells": MAX_OUTPUT_CELLS,
        "max_bytes": MAX_FILE,
        "example": EXAMPLE.name,
    }


@app.get("/api/example")
def example():
    return FileResponse(EXAMPLE, media_type="text/csv", filename=EXAMPLE.name)


def preview(frame):
    values = frame.head(50).astype(object)
    return values.where(values.notna(), None).values.tolist()


def inspect_data(frame):
    cats = categoricals(frame)
    return {
        "rows": len(frame),
        "preview": preview(frame),
        "warnings": data_warnings(frame, cats),
        "columns": [
            {
                "name": name,
                "numeric": is_numeric(col),
                "review": possible_identifier(name, col, name in cats),
                "missing": int(col.isna().sum()),
                "unique": int(col.nunique()),
            }
            for name, col in frame.items()
        ],
    }


def validate_job(frame, options):
    if options.method not in METHODS:
        raise ValueError("此服务未启用该方法，请选择可用的本地方法")
    active = frame.columns.difference(options.omitted)
    if options.n_samples > MAX_OUTPUT_ROWS or len(active) * options.n_samples > MAX_OUTPUT_CELLS:
        raise ValueError("网页导出最多 10,000 行、250,000 个单元格，请减少行数或列数")
    max_chars = sum(
        frame[c].str.len().fillna(0).max() for c in active if frame[c].dtype == "string"
    )
    if max_chars * options.n_samples > 8_000_000:
        raise ValueError("预计导出文本过大，请减少行数或排除长文本列")
    if options.method in {"cart", "ctgan"}:
        cats = categoricals(frame[active], options.categorical)
        cats.extend(name for name in options.as_text if name not in cats)
        width = sum(frame[c].nunique(dropna=False) for c in cats) + 2 * len(active)
        if width * (len(frame) + options.n_samples) > 16_000_000:
            raise ValueError("分类展开后数据过大，请排除标识符或合并选项")
        if options.method == "ctgan" and (
            width * options.pac > 15_000
            or options.epochs * max(1, len(frame) // options.batch_size) > 50_000
        ):
            raise ValueError("CTGAN 训练规模过大，请调小轮数、PAC 或减少字段")


def process(filename, content, settings):
    try:
        if settings is None:
            return JSONResponse(inspect_data(read_table(filename, content)))
        options = Options.model_validate_json(settings)
        frame = read_input(filename, content, options)
        validate_job(frame, options)
        generated, report = generate_report(frame, options)
        # Return both files with the exact previewed run. No session or download storage.
        files = {
            ext: b64encode(export_table(generated, "." + ext)).decode("ascii")
            for ext in ("csv", "xlsx")
        }
        return JSONResponse(
            {
                "preview": preview(generated),
                "report": report,
                "summary": aggregate_report(report),
                "files": files,
            }
        )
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        message = first["msg"].removeprefix("Value error, ")
        if first["loc"]:
            message = f"参数格式或范围有误（{first['loc'][0]}）"
        raise HTTPException(422, message) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        # Never log submitted rows, filenames, or model exception text.
        logger.error("Table processing failed (%s)", type(exc).__name__)
        raise HTTPException(422, "处理失败，请检查文件格式、数据类型或更换合成方法") from exc


async def handle(request, generate):
    async with request.form(max_files=1, max_fields=1, max_part_size=65536) as form:
        upload = form.get("file")
        settings = form.get("options", "{}") if generate else None
        if not isinstance(upload, UploadFile) or not upload.filename:
            raise HTTPException(422, "请选择 CSV 或 XLSX 文件")
        if generate and not isinstance(settings, str):
            raise HTTPException(422, "合成参数必须为 JSON")
        content = await upload.read(MAX_FILE + 1)
        return await run_in_threadpool(process, upload.filename, content, settings)


@app.post("/api/inspect")
async def inspect_file(request: Request):
    return await handle(request, False)


@app.post("/api/generate")
async def generate_file(request: Request):
    if not generation_slot.acquire(blocking=False):
        raise HTTPException(429, "正在处理另一个合成任务，请稍后再试")
    try:
        return await handle(request, True)
    finally:
        generation_slot.release()


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="启动 Neon-Gen 问卷合成工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)

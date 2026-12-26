"""Bounded CSV/XLSX import, lossless survey labels, spreadsheet-safe exports."""

import csv
import re
from datetime import date, time
from io import BytesIO, StringIO
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from defusedxml.common import DefusedXmlException
from openpyxl import Workbook, load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .schema import is_numeric

MAX_FILE = 8 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 128
MAX_CELLS = 1_000_000
_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _csv_rows(content):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("请将 CSV 另存为 UTF-8 或 GB18030 编码") from exc
    try:
        yield from csv.reader(StringIO(text, newline=""), strict=True)
    except csv.Error as exc:
        raise ValueError("CSV 格式异常，请检查引号、逗号和字段长度") from exc


def _xlsx_rows(content):
    try:
        yield from _worksheet(content)
    except (
        BadZipFile,
        InvalidFileException,
        OSError,
        KeyError,
        ParseError,
        DefusedXmlException,
        SyntaxError,
        IndexError,
        RuntimeError,
    ) as exc:
        raise ValueError("无法读取 Excel，请使用未加密的 XLSX 工作簿") from exc


def _worksheet(content):
    with ZipFile(BytesIO(content)) as archive:
        if (
            len(archive.filelist) > 1000
            or sum(i.file_size for i in archive.filelist) > 48 * 1024**2
        ):
            raise ValueError("Excel 解压后过大，请只保留数据并另存为 CSV")
    workbook = load_workbook(BytesIO(content), read_only=True, keep_links=False)
    try:
        if not workbook.worksheets:
            raise ValueError("Excel 工作簿中没有工作表")
        sheet = workbook.worksheets[0]
        if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_ROWS + 1:
            raise ValueError(f"Excel 最多支持 {MAX_ROWS:,} 行、{MAX_COLUMNS} 列")
        for row in sheet.iter_rows():
            values = []
            for cell in row:
                if cell.data_type in {"f", "e"}:
                    raise ValueError("发现公式或错误单元格，请先将 Excel 公式粘贴为值并清理错误")
                value = cell.value
                values.append(value.isoformat() if isinstance(value, (date, time)) else value)
            yield values
    finally:
        workbook.close()


def _parse_column(col):
    observed = col.dropna()
    if observed.empty:
        return pd.Series(np.nan, index=col.index)
    labels = observed.astype(str)
    # Preserve identifiers such as 001 and long numbers that Excel/JS cannot round-trip.
    if labels.str.match(r"^\s*[+-]?(?:0\d|\d{16,}\s*$)").any():
        return col.astype("string")
    if pd.api.types.infer_dtype(observed) == "boolean":
        return col.astype("boolean")
    numbers = pd.to_numeric(col, errors="coerce")
    if numbers.notna().sum() != len(observed):
        return col.astype("string")
    if not np.isfinite(numbers.dropna()).all() or numbers.abs().max() > 1e100:
        raise ValueError(f"「{col.name}」含无穷值或超大数值，请先清理")
    if numbers.dropna().mod(1).eq(0).all() and numbers.abs().max() < 2**53:
        return numbers.astype("Int64" if numbers.isna().any() else "int64")
    return numbers


def read_cells(filename, content):
    """Validate shape, text and spreadsheet structure before inferring any type."""
    if not content:
        raise ValueError("文件为空")
    if len(content) > MAX_FILE:
        raise ValueError("文件不能超过 8 MiB")
    extension = Path(filename).suffix.lower()
    if extension not in {".csv", ".xlsx"}:
        raise ValueError("请使用 .csv 或 .xlsx 文件")
    rows = _csv_rows(content) if extension == ".csv" else _xlsx_rows(content)
    header, records = None, []
    for line, row in enumerate(rows, start=1):
        if not row:
            continue
        if len(row) > MAX_COLUMNS:
            raise ValueError(f"最多支持 {MAX_COLUMNS} 列")
        if any(isinstance(v, str) and (len(v) > 4096 or _INVALID_TEXT.search(v)) for v in row):
            raise ValueError(f"第 {line} 行含非法字符或单元格超过 4096 字符")
        if header is None:
            header = [str(v).strip() if v is not None else "" for v in row]
            if not all(header) or len(set(header)) != len(header):
                raise ValueError("首行需填写列名，列名不能为空或重复")
            if any(len(c) > 128 for c in header):
                raise ValueError("列名最多 128 个字符")
            continue
        if extension == ".xlsx" and len(row) < len(header):
            row += [None] * (len(header) - len(row))
        if len(row) != len(header):
            raise ValueError(f"第 {line} 行与表头列数不一致，请检查分隔符")
        records.append([None if v == "" else v for v in row])
        if len(records) > MAX_ROWS or len(records) * len(header) > MAX_CELLS:
            raise ValueError(f"最多支持 {MAX_ROWS:,} 行、{MAX_CELLS:,} 个数据单元格")
    if len(records) < 2:
        raise ValueError("首行应为列名，下方至少需要两行数据")
    frame = pd.DataFrame(records, columns=header, dtype=object)
    if frame.isna().all().all():
        raise ValueError("表格中没有有效回答")
    return frame


def parse_cells(cells, as_text=()):
    """Read explicitly declared text labels directly from the original cells."""
    if len(as_text) != len(set(as_text)) or not set(as_text).issubset(cells):
        raise ValueError("按原文分类的列重复或不存在")
    return pd.DataFrame(
        {
            name: col.astype("string") if name in as_text else _parse_column(col)
            for name, col in cells.items()
        }
    )


def check_training_import(cells, parsed, fitting, *, ignore=(), as_text=(), numbered=False):
    """Reject data-dependent type changes without coercing held-out answers to missing."""
    skip = set(ignore) | set(as_text)
    original = cells.iloc[fitting]
    full = parsed.iloc[fitting]
    for index, name in enumerate(cells, 1):
        if name in skip:
            continue
        alone = _parse_column(original[name])
        together = full[name]
        valid = alone.notna()
        if (
            is_numeric(alone) != is_numeric(together)
            or not valid.equals(together.notna())
            or not alone[valid].astype(object).equals(together[valid].astype(object))
        ):
            field = f"第 {index} 列" if numbered else f"「{name}」"
            raise ValueError(
                f"{field}单独读取训练行时的类型或取值与整表不同。请核对编码，"
                "若为分类标签，请在字段设置选择「按原文分类」或使用 --as-text。"
            )


def read_table(filename, content):
    return parse_cells(read_cells(filename, content))


def _escape_csv(value):
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def _rows(frame):
    yield list(frame.columns)
    for row in frame.itertuples(index=False, name=None):
        yield [None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v for v in row]


def export_table(frame, extension):
    if extension == ".csv":
        text = StringIO(newline="")
        writer = csv.writer(text)
        for row in _rows(frame):
            writer.writerow([_escape_csv(v) for v in row])
        return text.getvalue().encode("utf-8-sig")
    if extension != ".xlsx":
        raise ValueError("导出文件必须是 .csv 或 .xlsx")
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "合成数据"
    sheet.freeze_panes = "A2"
    for i, row in enumerate(_rows(frame), start=1):
        for j, value in enumerate(row, start=1):
            cell = sheet.cell(i, j, value)
            if isinstance(value, str):
                cell.data_type = "s"  # Excel must treat formula-like responses as literal text.
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()

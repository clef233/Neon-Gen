"""Optional Playwright end-to-end test. Run against a local python app.py process."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from playwright.sync_api import expect, sync_playwright


def paired_delta(metric):
    path = Path(__file__).resolve().parents[1] / "benchmarks/scores/sdnist.csv"
    with path.open(encoding="utf-8") as source:
        rows = {
            (r["seed"], r["method"]): float(r[metric])
            for r in csv.DictReader(source)
            if r["dataset"] == "national"
        }
    diffs = [rows[seed, "cart-balanced"] - rows[seed, "cart"] for seed in {s for s, _ in rows}]
    suffix = " 分" if metric == "kmarginal" else "条"
    return f"{mean(diffs):+.1f}{suffix} ± {stdev(diffs):.1f}"


def check_layout(page, name, folder):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), name
    if folder is not None:
        page.screenshot(path=folder / (name + ".png"), full_page=True)


def check_app(browser, url, width, folder):
    page = browser.new_page(viewport={"width": width, "height": 960}, locale="zh-CN")
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "request",
        lambda r: errors.append(r.url) if not r.url.startswith((url, "blob:", "data:")) else None,
    )
    page.on(
        "console", lambda m: errors.append(m.text) if "Content Security Policy" in m.text else None
    )
    page.set_default_timeout(30000)
    page.goto(url)
    expect(page.locator("#dimensions")).to_contain_text("9 行", timeout=30000)
    check_layout(page, f"workspace-{width}", folder)
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("100 行合成", timeout=30000)
    check_layout(page, f"report-{width}", folder)
    page.select_option("#column", "1")
    expect(page.locator("#bars")).to_contain_text("男")
    page.click('[data-tab="relations"]')
    expect(page.locator("#relations tbody tr")).to_have_count(10)
    expect(page.locator("#relations")).not_to_contain_text("同条抽取")
    page.click('[data-tab="results"]')
    page.click('#results [aria-label="下一页"]')
    expect(page.locator("#results .table-foot")).to_contain_text("11–20")
    with tempfile.TemporaryDirectory() as tmp:
        for ext in ["json", "csv", "xlsx"]:
            with page.expect_download() as event:
                page.click("#" + ext)
            assert event.value.suggested_filename.startswith("neongen-synthetic-")
            assert "-joint-" not in event.value.suggested_filename
            path = Path(tmp) / f"output.{ext}"
            event.value.save_as(path)
            if ext == "json":
                report = json.loads(path.read_text("utf-8"))
                assert report["synthetic_rows"] == 100 and len(report["pairs"]) == 21
            elif ext == "csv":
                with path.open(encoding="utf-8-sig", newline="") as f:
                    assert len(list(csv.reader(f))) == 101
            else:
                with ZipFile(path) as z:
                    assert "xl/worksheets/sheet1.xml" in z.namelist()
    page.click("#back")
    page.click("#help")
    page.keyboard.press("Escape")
    page.click("#upload")
    page.set_input_files(
        "#file", {"name": "invalid.csv", "mimeType": "text/csv", "buffer": b"a,a\n0,1\n2,3"}
    )
    expect(page.locator("#import-error")).to_contain_text("重复")
    data = "编号,分组,题1,题2\n" + "\n".join(
        f"{i // 4:03d},<b>甲</b>,{1 + i % 5},{5 - i % 5}" for i in range(40)
    )
    page.set_input_files(
        "#file", {"name": "test.csv", "mimeType": "text/csv", "buffer": data.encode()}
    )
    expect(page.locator("#dimensions")).to_contain_text("40 行")
    expect(page.locator("#report-tab")).to_be_disabled()
    expect(page.locator("#original-table b")).to_have_count(0)
    page.select_option("#method", "copula")
    expect(page.locator("#run")).to_be_disabled()
    page.click("#fields-tab")
    for name in ["编号", "分组"]:
        page.get_by_label(name + "处理方式").select_option("exclude")
    page.get_by_label("题1量表计分").select_option("+")
    expect(page.locator("#run")).to_be_disabled()
    page.get_by_label("题2量表计分").select_option("-")
    page.fill("#rows", "73")
    expect(page.locator("#split-seed")).to_be_disabled()
    page.check("#holdout")
    page.fill("#split-seed", "-1")
    expect(page.locator("#run")).to_be_disabled()
    page.uncheck("#holdout")
    expect(page.locator("#split-seed")).to_be_disabled()
    expect(page.locator("#run")).to_be_enabled()
    page.check("#holdout")
    page.fill("#split-seed", "0")
    page.click("#shuffle")
    expect(page.locator("#split-seed")).to_have_value("0")
    page.fill("#seed", "29")
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("73 行合成")
    expect(page.locator("#run-summary")).to_contain_text("划分种子 0")
    expect(page.locator("#run-summary")).to_contain_text("32 行训练 · 8 行留出")
    expect(page.locator("#reference-label")).to_have_text("留出数据")
    page.click('[data-tab="relations"]')
    expect(page.locator("#relations")).to_contain_text("Cronbach α")
    page.click('[data-tab="overlap"]')
    expect(page.locator("#overlap")).to_contain_text("自然重合")
    expect(page.locator("#overlap")).to_contain_text("距离 AUC")
    expect(page.locator("#overlap .control-comparison tbody tr")).to_have_count(3)
    check_layout(page, f"holdout-{width}", folder)
    with page.expect_download() as event:
        page.click("#summary-json")
    assert event.value.suggested_filename == "neongen-summary.json"
    payload = event.value.path().read_text("utf-8")
    brief = json.loads(payload)
    assert brief["reference_rows"] == 8 and brief["proximity"]["query_rows"] == 4
    assert brief["method"] == "copula" and brief["field_count"] == 2
    assert not {"seed", "split_seed"}.intersection(brief)
    assert not any(item in payload for item in ["编号", "题1", "分组", "题2", "甲", "test.csv"])
    page.click("#back")
    page.get_by_label("编号处理方式").select_option("categorical")
    page.select_option("#holdout-group", "分组")
    expect(page.locator("#run")).to_be_disabled()
    expect(page.locator("#validation")).to_contain_text("两个不同的组")
    page.select_option("#holdout-group", "编号")
    expect(page.locator("#split-explanation")).to_contain_text("「编号」同组")
    expect(page.get_by_label("编号处理方式")).to_be_disabled()
    expect(page.get_by_label("编号处理方式")).to_have_value("exclude")
    expect(page.locator("#run")).to_be_enabled()
    page.fill("#split-seed", "4294967295")
    check_layout(page, f"group-split-{width}", folder)
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("整组留出")
    expect(page.locator("#reference-note")).to_contain_text("训练 8 组，留出 2 组")
    with page.expect_download() as event:
        page.click("#json")
    contents = event.value.path().read_text("utf-8")
    assert json.loads(contents)["holdout_groups"] == 2 and "编号" not in contents
    assert json.loads(contents)["settings"]["split_seed"] == 4294967295
    page.click("#back")
    page.click("#reset-settings")
    expect(page.locator("#split-seed")).to_have_value("")
    expect(page.locator("#split-controls")).to_be_hidden()
    expect(page.get_by_label("编号处理方式")).to_be_enabled()
    expect(page.get_by_label("编号处理方式")).to_have_value("exclude")
    expect(page.locator("#method")).to_have_value("cart")
    expect(page.locator("#rows")).to_have_value("40")
    page.get_by_label("分组处理方式").select_option("categorical")
    page.click("#advanced summary")
    page.check("#balanced")
    expect(page.locator("#calibrate")).not_to_be_checked()
    expect(page.locator("#guard-pairs")).to_be_hidden()
    page.check("#calibrate")
    expect(page.locator("#guard-pairs")).not_to_be_checked()
    page.check("#guard-pairs")
    expect(page.locator("#joint input").first).to_be_disabled()
    page.fill("#rows", "1")
    expect(page.locator("#run")).to_be_disabled()
    page.fill("#rows", "40")
    page.check("#holdout")
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("题对校准")
    expect(page.locator("#run-summary")).to_contain_text("划分种子 42")
    expect(page.locator("#warnings")).to_contain_text("题对校准")
    expect(page.locator("#reference-label")).to_have_text("留出数据")
    page.click('[data-tab="relations"]')
    expect(page.locator("#relations")).to_contain_text("所有题对都参与了校准")
    with page.expect_download() as event:
        page.click("#json")
    assert "-balanced-calibrated-guarded-" in event.value.suggested_filename
    settings = json.loads(event.value.path().read_text("utf-8"))["settings"]
    assert settings["calibrate"] and settings["balanced"] and not settings["joint"]
    assert settings["guard_pairs"]
    page.click("#back")
    page.uncheck("#calibrate")
    expect(page.locator("#guard-pairs")).to_be_hidden()
    expect(page.locator("#guard-pairs")).not_to_be_checked()
    page.uncheck("#holdout")
    page.locator("#joint label", has_text="题1").click()
    expect(page.locator("#calibrate")).to_be_disabled()
    expect(page.locator("#screened")).to_be_disabled()
    expect(page.locator("#run")).to_be_disabled()
    page.locator("#joint label", has_text="题2").click()
    check_layout(page, f"settings-{width}", folder)
    page.click("#run")
    expect(page.locator("#warnings")).to_contain_text("联动")
    expect(page.locator("#run-summary")).to_contain_text("均衡")
    expect(page.locator("#run-summary")).to_contain_text("人工联动")
    page.click('[data-tab="relations"]')
    expect(page.locator("#relations")).to_contain_text("人工联动字段")
    expect(page.locator("#relations tbody td", has_text="同条抽取")).to_have_count(1)
    check_layout(page, f"joint-{width}", folder)
    with page.expect_download() as event:
        page.click("#json")
    assert "-balanced-joint-" in event.value.suggested_filename
    assert set(json.loads(event.value.path().read_text("utf-8"))["settings"]["joint"]) == {
        "题1",
        "题2",
    }
    page.click('[data-tab="results"]')
    expect(page.locator("#results")).to_contain_text("只出现一次")
    page.click("#back")
    page.click("#example")
    expect(page.locator("#demo-tag")).to_be_visible()
    expect(page.locator("#report-tab")).to_be_disabled()
    page.click("#reset-settings")
    page.click("#advanced summary")
    expect(page.locator("#screened")).not_to_be_checked()
    page.check("#screened")
    page.check("#balanced")
    expect(page.locator("#joint input").first).to_be_disabled()
    expect(page.locator("#notice")).to_contain_text("最多参考 3 个前序字段")
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("特征筛选")
    with page.expect_download() as event:
        page.click("#json")
    assert "-balanced-screened-" in event.value.suggested_filename
    brief = json.loads(event.value.path().read_text("utf-8"))
    assert brief["settings"]["screened"] and brief["predictor_limit"] == 3
    page.click("#back")
    page.click("#reset-settings")
    expect(page.locator("#screened")).not_to_be_checked()
    page.check("#avoid")
    page.click("#run")
    expect(page.locator("#warnings")).to_contain_text("过滤")
    expect(page.locator("#metrics strong").last).to_have_text("0.0%")
    page.click("#back")
    page.click("#reset-settings")
    page.select_option("#method", "tree-adaptive")
    page.fill("#rows", "1")
    expect(page.locator("#run")).to_be_disabled()
    page.fill("#rows", "9")
    page.click("#run")
    expect(page.locator("#warnings")).to_contain_text("保留训练中每列的所有原始取值")
    page.click('[data-tab="overlap"]')
    expect(page.locator("#overlap tbody tr")).to_have_count(7)
    expect(page.locator("#overlap .control-comparison")).to_have_count(0)
    expect(page.locator("#overlap")).to_contain_text("留出 20% 验证")
    expect(page.locator("#overlap")).to_contain_text("不列出原值")
    check_layout(page, f"overlap-{width}", folder)
    with page.expect_download() as event:
        page.click("#json")
    assert "-tree-adaptive-" in event.value.suggested_filename
    report = json.loads(event.value.path().read_text("utf-8"))
    assert all(c["singletons"] == c["reused"] for c in report["singleton_values"])
    page.click("#back")
    page.click("#reset-settings")
    page.fill("#seed", "41")
    held = set(np.random.default_rng([41, 1]).permutation(50)[:10])
    mixed = "标签,另一题\n" + "\n".join(
        f"{'未见回答' if i in held else ['1', '1.0', '2'][i % 3]},{i % 4}" for i in range(50)
    )
    page.click("#upload")
    page.set_input_files(
        "#file", {"name": "mixed.csv", "mimeType": "text/csv", "buffer": mixed.encode()}
    )
    expect(page.locator("#dimensions")).to_contain_text("50 行")
    page.check("#holdout")
    page.click("#run")
    expect(page.locator("#error")).to_contain_text("按原文分类")
    expect(page.locator("#error")).not_to_contain_text("未见回答")
    expect(page.locator("#report-tab")).to_be_disabled()
    page.click("#fields-tab")
    page.get_by_label("标签处理方式").select_option("text")
    check_layout(page, f"literal-text-{width}", folder)
    page.click("#run")
    expect(page.locator("#run-summary")).to_contain_text("40 行训练 · 10 行留出")
    with page.expect_download() as event:
        page.click("#json")
    saved = json.loads(event.value.path().read_text("utf-8"))
    assert saved["settings"]["as_text"] == ["标签"]
    assert saved["settings"]["categorical"] == ["标签"]
    page.click("#back")
    page.click("#upload")
    incomplete = "题甲,题乙,题丙,题丁\n" + "\n".join(
        f"{'' if i % 3 == 0 else i % 2},{'' if i % 4 == 0 else i % 5},{i % 3},{i % 7}"
        for i in range(300)
    )
    page.set_input_files(
        "#file", {"name": "test.csv", "mimeType": "text/csv", "buffer": incomplete.encode()}
    )
    expect(page.locator("#dimensions")).to_contain_text("300 行")
    page.check("#holdout")
    page.click("#run")
    expect(page.locator("#metrics")).to_contain_text("共同作答")
    page.click('[data-tab="relations"]')
    expect(page.locator(".response-breakdown strong")).to_have_count(3)
    expect(page.locator("#pair-order")).to_have_value("tv")
    page.select_option("#pair-order", "response_tv")
    expect(page.locator("#relations th").nth(3)).to_have_text("作答状态 TV")
    expect(page.locator("#relations tbody tr").first).to_contain_text("题甲")
    expect(page.locator("#relations tbody tr").first).to_contain_text("题乙")
    expect(page.locator("#relations tbody tr td:nth-child(4)", has_text="—")).to_have_count(5)
    check_layout(page, f"response-{width}", folder)
    for metric in ("answered_tv", "answer_rate_gap"):
        page.select_option("#pair-order", metric)
        scores = page.locator("#relations tbody tr td:nth-child(4)").all_text_contents()
        values = [float(s.split()[0]) for s in scores if s != "—"]
        assert values == sorted(values, reverse=True) and len(values) > 1
    page.click('[data-tab="overlap"]')
    expect(page.locator("#overlap")).to_contain_text("作答模式重合率")
    with page.expect_download() as event:
        page.click("#summary-json")
    payload = event.value.path().read_text("utf-8")
    assert json.loads(payload)["response"]["response_pairs"] == 1
    assert "题甲" not in payload and "题乙" not in payload and "by_pair" not in payload
    page.goto(url + "benchmarks")
    expect(page.locator("#metric-name")).to_contain_text("K-Marginal")
    expect(page.locator("#with-linked")).not_to_be_checked()
    expect(page.locator("#plot")).not_to_contain_text("联动")
    expect(page.locator("#candidate")).to_have_value("cart-balanced")
    expect(page.locator("#history-summary")).to_contain_text("921.50 分 · 3 / 19")
    page.locator("#history summary").click()
    expect(page.locator("#history-table tbody tr")).to_have_count(19)
    expect(page.locator("#history-table tbody tr.own")).to_contain_text("15.67")
    page.select_option("#history-cohort", "full")
    expect(page.locator("#history-table tbody tr")).to_have_count(37)
    expect(page.locator("#history-summary")).to_contain_text("4 / 37")
    page.select_option("#history-method", "tree-adaptive")
    expect(page.locator("#history-summary")).to_contain_text("861.73 分 · 6 / 37")
    page.click("#history-position")
    history = page.locator("#history .scroll")
    expect(history).to_be_focused()
    assert history.evaluate("""region => {
        const own = region.querySelector('tr.own').getBoundingClientRect();
        const viewport = region.getBoundingClientRect();
        return own.top >= viewport.top - 1 && own.bottom <= viewport.bottom + 1
            && region.scrollWidth <= region.clientWidth + 1
            && [...region.querySelectorAll('td')].every(c => c.scrollWidth <= c.clientWidth + 1);
    }""")
    check_layout(page, f"history-{width}", folder)
    page.locator("#history summary").click()
    expect(page.locator("#difference")).to_have_text(paired_delta("kmarginal"))
    expect(page.locator("#wins")).to_have_text("3 / 0 / 0")
    page.locator("#pair-card summary").click()
    expect(page.locator("#seed-scores tbody tr")).to_have_count(3)
    page.select_option("#metric", "unique_matches")
    expect(page.locator("#difference")).to_have_text(paired_delta("unique_matches"))
    expect(page.locator("#wins")).to_have_text("0 / 0 / 3")
    page.select_option("#metric", "kmarginal")
    page.select_option("#candidate", "tree-adaptive")
    page.select_option("#metric", "age_violations")
    expect(page.locator("#difference")).to_contain_text("+974.0")
    page.select_option("#metric", "kmarginal")
    page.select_option("#candidate", "cart-balanced")
    check_layout(page, f"benchmarks-{width}", folder)
    page.check("#with-linked")
    expect(page.locator("#plot")).to_contain_text("联动")
    expect(page.locator("#linked-note")).to_be_visible()
    page.click('#studies [value="calibration"]')
    expect(page.locator("#candidate")).to_have_value("cart-balanced-calibrated")
    expect(page.locator("#baseline")).to_have_value("cart-balanced")
    expect(page.locator("#linked-controls")).to_be_hidden()
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    expect(page.locator("#wins")).to_have_text("10 / 0 / 0")
    page.select_option("#scenario", "SmokeBan-permuted")
    expect(page.locator("#filter-note")).to_contain_text("共同成功 4 次")
    expect(page.locator("#filter-note")).to_contain_text("1010")
    page.check("#filtered-only")
    expect(page.locator("#candidate")).to_have_value("cart-balanced-calibrated-filtered")
    expect(page.locator("#seed-scores tbody tr")).to_have_count(4)
    expect(page.locator("#runs")).not_to_contain_text("1010")
    check_layout(page, f"filtered-{width}", folder)
    page.select_option("#scenario", "NMES1988-original")
    expect(page.locator("#filter-controls")).to_be_hidden()
    expect(page.locator("#candidate")).to_have_value("cart-balanced-calibrated-guarded")
    expect(page.locator("#baseline")).to_have_value("cart-balanced-calibrated")
    page.select_option("#metric", "unseen_common")
    expect(page.locator("#natural")).to_contain_text("含新组合的行")
    check_layout(page, f"calibration-{width}", folder)
    page.click('#studies [value="validation"]')
    expect(page.locator("#history")).to_be_hidden()
    expect(page.locator("#metric")).to_have_value("brier")
    expect(page.locator("#candidate")).to_have_value("tree-adaptive")
    expect(page.locator("#baseline")).to_have_value("balanced-guarded")
    expect(page.locator("#primary-counts")).to_have_text("8 / 0 / 4")
    expect(page.locator("#primary-gap")).to_have_text("-0.001218")
    expect(page.locator("#schema-note")).to_contain_text("训练行")
    page.check("#whole-file")
    expect(page.locator("#primary-gap")).to_have_text("-0.001244")
    expect(page.locator("#schema-note")).to_contain_text("更正前")
    page.uncheck("#whole-file")
    expect(page.locator("#primary-gap")).to_have_text("-0.001218")
    expect(page.locator("#missing-note")).to_contain_text("90/120")
    expect(page.locator("#seed-scores tbody tr")).to_have_count(12)
    expect(page.locator("#wins")).to_have_text("8 / 0 / 4")
    expect(page.locator("#seed-scores")).to_contain_text("yrbss")
    expect(page.locator("#plot .series")).to_have_count(18)
    check_layout(page, f"validation-{width}", folder)
    page.select_option("#scenario", "CES11-original")
    expect(page.locator("#study-summary")).to_be_hidden()
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    page.select_option("#metric", "distance_auc")
    expect(page.locator("#pair-metric")).to_contain_text("0.5")
    page.click('#studies [value="wide"]')
    expect(page.locator("#schema-controls")).to_be_hidden()
    source = Path(__file__).resolve().parents[1] / "benchmarks/research/records/wide.csv"
    with source.open(encoding="utf-8") as f:
        calibrated = [r for r in csv.DictReader(f) if r["method"] == "balanced-guarded"]
    expect(page.locator("#metric")).to_have_value("holdout_tv")
    expect(page.locator("#candidate")).to_have_value("balanced-guarded")
    expect(page.locator("#baseline")).to_have_value("balanced")
    expect(page.locator("#plot .series")).to_have_count(5)
    expect(page.locator("#seed-scores tbody tr")).to_have_count(3)
    truth = float(calibrated[0]["target_holdout_tv"])
    expect(page.locator("#natural")).to_contain_text(f"{truth:.5f}")
    expect(page.locator("#wins")).to_have_text("3 / 0 / 0")
    expect(page.locator("#history")).to_be_hidden()
    page.select_option("#metric", "kmarginal_sector")
    score = mean(float(r["kmarginal"]) for r in calibrated)
    expect(page.locator("#scores .active")).not_to_have_count(0)
    expect(page.locator("#plot")).to_contain_text(f"{score:.2f}")
    page.select_option("#metric", "kmarginal_state")
    expect(page.locator("#metric-name")).to_contain_text("州 K-Marginal")
    check_layout(page, f"wide-{width}", folder)
    page.click('#studies [value="transfer"]')
    expect(page.locator("#metric")).to_have_value("triple_tv")
    expect(page.locator("#candidate")).to_have_value("two-parent")
    expect(page.locator("#baseline")).to_have_value("tree-adaptive")
    expect(page.locator("#primary-counts")).to_have_text("0 / 7 / 1")
    expect(page.locator("#primary-metric")).to_contain_text("三列 TV")
    expect(page.locator("#missing-note")).to_be_hidden()
    expect(page.locator("#plot .series")).to_have_count(7)
    expect(page.locator("#seed-scores tbody tr")).to_have_count(8)
    expect(page.locator("#natural")).to_contain_text("真实留出")
    page.select_option("#scenario", "CPS1988-permuted")
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    page.select_option("#metric", "scaled_mae")
    check_layout(page, f"transfer-{width}", folder)
    page.click('#studies [value="response"]')
    expect(page.locator("#metric")).to_have_value("response_tv")
    expect(page.locator("#candidate")).to_have_value("response-cart")
    expect(page.locator("#baseline")).to_have_value("balanced")
    expect(page.locator("#natural")).to_contain_text("单例模式复现")
    expect(page.locator("#schema-controls")).to_be_hidden()
    expect(page.locator("#plot .series")).to_have_count(6)
    expect(page.locator("#seed-scores tbody tr")).to_have_count(4)
    expect(page.locator("#study-summary")).to_be_visible()
    expect(page.locator("#primary-methods")).to_contain_text("未通过预设标准")
    expect(page.locator("#primary-methods")).to_contain_text("单例模式复现率上升")
    page.select_option("#metric", "pattern_match")
    expect(page.locator("#pair-note")).to_contain_text("越接近 实测")
    page.select_option("#scenario", "reddit_finance-permuted")
    expect(page.locator("#metric option[value=brier]")).to_have_count(0)
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    page.select_option("#metric", "answer_rate_mae")
    expect(page.locator("#difference")).to_contain_text("pp")
    check_layout(page, f"patterns-{width}", folder)
    page.click('#studies [value="coefficients"]')
    expect(page.locator("#metric")).to_have_value("pooled_holdout")
    expect(page.locator("#candidate")).to_have_value("tree-adaptive")
    expect(page.locator("#baseline")).to_have_value("balanced-guarded")
    expect(page.locator("#plot .series")).to_have_count(9)
    expect(page.locator("#seed-scores tbody tr")).to_have_count(6)
    expect(page.locator("#metric-name")).to_contain_text("训练标准误")
    expect(page.locator("#missing-note")).to_contain_text("56/60")
    expect(page.locator("#primary-counts")).to_have_text("0 / 0 / 6")
    page.select_option("#metric", "train_match")
    page.select_option("#candidate", "balanced-guarded")
    page.click("#primary-link")
    expect(page.locator("#metric")).to_have_value("pooled_holdout")
    expect(page.locator("#candidate")).to_have_value("tree-adaptive")
    expect(page.locator("#baseline")).to_have_value("balanced-guarded")
    expect(page.locator("#wins")).to_have_text("0 / 0 / 6")
    page.select_option("#scenario", "Hsb82-original")
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    expect(page.locator("#study-summary")).to_be_hidden()
    expect(page.locator("#missing-note")).to_be_hidden()
    page.select_option("#metric", "slope_agreement")
    check_layout(page, f"coefficients-{width}", folder)
    page.click('#studies [value="privacy"]')
    expect(page.locator("#plot .series")).to_have_count(9)
    expect(page.locator("#baseline")).to_have_value("chain-e1")
    page.select_option("#size", "16384")
    expect(page.locator("#natural")).to_contain_text("98.85%")
    page.select_option("#scenario", "gss_spending")
    expect(page.locator("#size")).to_have_value("512")
    check_layout(page, f"privacy-{width}", folder)
    page.click('#studies [value="cgss"]')
    expect(page.locator("#size")).to_have_value("512")
    expect(page.locator("#metric")).to_have_value("pair_tv")
    expect(page.locator("#with-linked")).not_to_be_checked()
    expect(page.locator("#scores")).not_to_contain_text("联动")
    page.check("#with-linked")
    page.select_option("#candidate", "cart-balanced-joint-filtered")
    page.select_option("#metric", "direction_tv")
    expect(page.locator("#linked")).to_contain_text("A43a")
    expect(page.locator("#wins")).to_have_text("8 / 0 / 2")
    expect(page.locator("#seed-scores tbody tr")).to_have_count(10)
    page.select_option("#baseline", "ctgan")
    page.select_option("#metric", "pair_tv")
    expect(page.locator("#wins")).to_have_text("10 / 0 / 0")
    page.select_option("#scenario", "2018-2021")
    expect(page.locator('#metric option[value="nearest_train"]')).to_have_count(0)
    page.select_option("#size", "1024")
    expect(page.locator("#baseline")).to_have_value("cart")
    page.select_option("#metric", "upward_gap")
    expect(page.locator("#plot")).to_contain_text("-4.26pp")
    check_layout(page, f"cgss-{width}", folder)
    page.uncheck("#with-linked")
    expect(page.locator("#candidate")).to_have_value("cart-balanced")
    expect(page.locator("#plot")).not_to_contain_text("联动")
    for study in ["gss", "bfi", "adult", "associations"]:
        page.click(f'#studies [value="{study}"]')
        assert page.locator("#plot .range").count() > 3
        assert "NaN" not in page.locator("main").inner_text()
    assert not errors, errors
    page.close()
    print(f"Passed {width}px", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--chromium")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[1440, 390])
    args = parser.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(executable_path=args.chromium, headless=True)
        for width in args.widths:
            check_app(browser, f"http://127.0.0.1:{args.port}/", width, args.screenshots)
        browser.close()

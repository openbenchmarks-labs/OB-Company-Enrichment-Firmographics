#!/usr/bin/env python3
"""CLI runner for the Company Enrichment benchmark (selftest, run, grade, list-tools)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from judge.grader import CONFIG, grade_row, wilson95

from . import runner

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("hq", "industry", "employee_band", "founded_year", "linkedin_url")
# Field names in graded.json, as the board's packager reads them.
GRADED_NAMES = {"hq": "hq_location", "industry": "industry", "employee_band": "headcount_band",
                "founded_year": "founded_year", "linkedin_url": "linkedin_url"}


def load_tools() -> dict[str, dict[str, Any]]:
    tools = {}
    for p in sorted((ROOT / "tools").glob("*.yaml")):
        doc = yaml.safe_load(p.read_text()) or {}
        tools[doc.get("tool", p.stem)] = doc.get("setups") or {}
    return tools


def harness_version() -> dict[str, Any]:
    """The code an answer was produced with, saved on every answer so runs of different code are never compared as
    one."""
    def git(*args: str) -> str | None:
        done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def cmd_selftest(tasks_path: Path) -> int:
    rows = runner.load_rows(tasks_path)
    tools = load_tools()
    failed = 0
    for row in rows:
        truth, domain = runner.truth_of(row), runner.company_of(row).domain
        gold, empty = grade_row(truth, truth), grade_row(truth, {})
        # A field the key leaves empty is not scored; every other field is right for the key itself and wrong for no answer.
        if any(g != ("not_scoreable" if empty[f] == "not_scoreable" else "correct") for f, g in gold.items()):
            print(f"FAIL gold {domain}: {gold}")
            failed += 1
        if not all(v in ("wrong", "not_scoreable") for v in empty.values()):
            print(f"FAIL empty {domain}: {empty}")
            failed += 1
    print(f"judge gold/empty ok={len(rows) - failed} failed={failed}")
    print(f"tools={len(tools)} setups={sum(len(v) for v in tools.values())} tasks={len(rows)}")
    return 1 if failed else 0


def _present(value: Any) -> bool:
    return value not in (None, "", [])


def _pct(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def _graded_run(setup: str, spec: dict[str, Any], case_slug: str, answer: dict[str, Any], verdicts: dict[str, str],
                raw: Any) -> dict[str, Any]:
    """One setup's answer for one company, with each field's verdict and the company's counts."""
    ok = answer.get("status") == "ok"
    present = {f: ok and _present(answer.get(f)) for f in FIELDS}
    scored = [f for f in FIELDS if verdicts[f] in ("correct", "wrong")]
    correct = sum(verdicts[f] == "correct" for f in scored)
    returned = sum(present[f] for f in scored)
    counts = {"truth_fields_evaluable": len(scored), "truth_fields_returned": returned}
    metrics = [{"metric_name": "resolved", "metric_value": int(ok), "detail": {}}]
    metrics += [{"metric_name": f"coverage_{GRADED_NAMES[f]}", "metric_value": int(present[f]), "detail": {}} for f in FIELDS]
    metrics.append({"metric_name": "attribute_coverage_pct", "metric_value": _pct(sum(present.values()), len(FIELDS)),
                    "detail": {"attribute_count": len(FIELDS)}})
    for f in scored:
        rationale = getattr(verdicts[f], "rationale", None)
        model = CONFIG["judge"]["fields"].get(f, {}).get("model") or {}
        detail = ({"judge_method": "model", "judge_model": model.get("name"), "judge_reasoning_effort": model.get("effort"),
                   "rationale": rationale} if rationale is not None else {"judge_method": "code", "rationale": None})
        metrics.append({"metric_name": f"reference_correct_{GRADED_NAMES[f]}", "metric_value": int(verdicts[f] == "correct"),
                        "detail": detail})
    metrics.append({"metric_name": "reference_accuracy_when_present_pct", "metric_value": _pct(correct, returned), "detail": counts})
    metrics.append({"metric_name": "correct_field_yield_pct", "metric_value": _pct(correct, len(scored)), "detail": counts})
    normalized = ({"industry": answer.get("industry"), "founded_year": answer.get("founded_year"),
                   "linkedin_url": answer.get("linkedin_url"), **(answer.get("extra") or {})} if ok else None)
    return {
        "provider_slug": setup, "provider_name": setup, "case_slug": case_slug, "status": answer.get("status"),
        "latency_ms": answer.get("latency_ms"), "normalized": normalized, "cost_units": answer.get("cost_units"),
        "cost_unit": answer.get("cost_unit"), "error": answer.get("error"), "queried_at": answer.get("queried_at"),
        "harness": answer.get("harness"),
        "audit": {"request": {"endpoint": spec.get("endpoint"), "settings": spec.get("settings")}, "raw_response": raw},
        "metrics": metrics,
    }


def cmd_grade(tasks_path: Path, run_dir: Path, setup_names: list[str] | None, workers: int) -> int:
    from dotenv import load_dotenv

    from . import registry

    load_dotenv(ROOT / ".env")
    rows = runner.load_rows(tasks_path)
    tasks = [(row, runner.company_of(row), runner.truth_of(row)) for row in rows]
    setups = setup_names or sorted(p.stem for p in run_dir.glob("*.jsonl"))
    specs = registry.setups()
    jobs = []
    unasked = []
    for setup in setups:
        # A resumed run appends; the last answer for a company is the one that counts. A company with no answer or a
        # vendor error is graded wrong. Our own failure is not the vendor's answer, and grading the rest would rank this
        # setup on fewer companies than the others, so the setup is not graded until `run` asks those companies again.
        answers = {a["domain"]: a for a in runner.load_rows(runner.answers_path(run_dir, setup))}
        ours = [company.domain for _, company, _ in tasks if answers.get(company.domain, {}).get("error_class") == "ours"]
        if ours:
            unasked.append(f"{setup} ({len(ours)} of {len(tasks)})")
            continue
        missing = [company.domain for _, company, _ in tasks if answers.get(company.domain, {}).get("status") in (None, "error")]
        if missing:
            print(f"{setup}: no answer for {len(missing)} of {len(tasks)} companies (missing or error), graded wrong; run it again to fill them")
        jobs += [(setup, row, company, truth, answers.get(company.domain, {})) for row, company, truth in tasks]
    if unasked:
        print(f"not graded, our own failures left companies unasked: {', '.join(unasked)}; run that setup again first")
        return 1

    def grade(job: tuple) -> dict[str, Any]:
        setup, row, company, truth, answer = job
        raw_path = run_dir / "raw" / setup / f"{company.domain}.json"
        raw = json.loads(raw_path.read_text()) if raw_path.exists() else None
        spec = specs[setup].spec if setup in specs else {}
        return _graded_run(setup, spec, row.get("case_id") or company.domain, answer, grade_row(truth, answer), raw)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        graded = list(pool.map(grade, jobs))

    skip = {"case_id", "slice", "input_domain", "input_name", "domain", "company"}
    cases = [{"case_slug": row.get("case_id") or company.domain, "slice": row.get("slice"), "input_name": company.name,
              "input_domain": company.domain, "reference": {k: v for k, v in row.items() if k not in skip}}
             for row, company, _ in tasks]
    out = run_dir / "graded.json"
    out.write_text(json.dumps({
        "dataset": tasks_path.name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "providers": setups,
        "cases": cases,
        "runs": graded,
    }, indent=1, ensure_ascii=False, default=str) + "\n")

    for setup in setups:
        print(setup)
        for field in FIELDS:
            name = f"reference_correct_{GRADED_NAMES[field]}"
            values = [m["metric_value"] for run in graded if run["provider_slug"] == setup
                      for m in run["metrics"] if m["metric_name"] == name]
            p, lo, hi = wilson95(sum(values), len(values))
            print(f"  {field:14s} {sum(values)}/{len(values)} = {p*100:5.1f}%  (95% CI {lo*100:4.1f}%-{hi*100:4.1f}%)")
    print(f"\nVerdicts are in {out}")
    return 0


def cmd_run(tasks_path: Path, setup_names: list[str] | None, out: Path, execute: bool, workers: int) -> int:
    from dotenv import load_dotenv

    from . import registry

    load_dotenv(ROOT / ".env")
    companies = runner.load_companies(tasks_path)
    adapters = [registry.build(name) for name in (setup_names or registry.main_setups())]
    rows = runner.plan(adapters, companies, out)
    for row in rows:
        missing = f"  missing: {', '.join(row['missing_env'])}" if row["missing_env"] else ""
        print(f"{row['setup']:32s} {row['pending']:4d} of {len(companies)} companies to look up{missing}")
    blocked = [row["setup"] for row in rows if row["missing_env"] and row["pending"]]
    if not execute:
        print(f"\nPlan only. Add --execute to call the tools; this spends money. Answers go to {out}/")
        return 0
    if blocked:
        print(f"\nNot running: missing credentials for {', '.join(blocked)}")
        return 1
    version = harness_version()
    for adapter in adapters:
        counts = runner.run_setup(adapter, companies, out, workers, version)
        print(f"{adapter.setup}: {counts}", flush=True)
    print(f"\nAnswers are in {out}/<setup>.jsonl. Grade them with: python -m harness.run grade --tasks {tasks_path} --run {out}")
    return 0


def _reread(tool: str, raw: Any, domain: str) -> dict[str, Any] | None:
    """The fields an adapter reads from a saved reply, or None when the reply holds no answer."""
    from .adapters import company_enrich, people_data_labs, zoominfo
    from .web_research import company_record, has_scored_value, parse_exa_v2_response

    if tool == "exa":
        value = parse_exa_v2_response(raw["response"], input_domain=domain)
        return {**company_record(value).fields(), "sources": value["sources"]} if has_scored_value(value) else None
    if tool in ("people-data-labs", "company-enrich"):
        parse = people_data_labs.parse if tool == "people-data-labs" else company_enrich.parse
        return parse(raw).fields() if isinstance(raw, dict) and raw.get("id") else None
    if tool == "zoominfo":
        data = raw.get("data") if isinstance(raw, dict) else None
        return zoominfo.parse(data).fields() if isinstance(data, dict) and data and raw.get("success") else None
    raise ValueError(f"cannot re-read {tool} replies")


def cmd_reread(run_dir: Path, setup_names: list[str]) -> int:
    from . import registry
    from .models import FIELDS as ANSWER_FIELDS

    specs = registry.setups()
    for setup in setup_names:
        path = runner.answers_path(run_dir, setup)
        rows = runner.load_rows(path)
        # A resumed run appends and the raw folder keeps only the last reply, so only a company's last answer is re-read.
        last = {row["domain"]: i for i, row in enumerate(rows)}
        changed = 0
        for domain, i in last.items():
            raw_path = run_dir / "raw" / setup / f"{domain}.json"
            if rows[i].get("status") not in ("ok", "not_found") or not raw_path.exists():
                continue
            fields = _reread(specs[setup].tool, json.loads(raw_path.read_text()), domain)
            row = {k: v for k, v in rows[i].items() if k != "extra"}
            row.update({f: (fields or {}).get(f) for f in ANSWER_FIELDS}, status="ok" if fields else "not_found")
            extra = {k: v for k, v in (fields or {}).items() if k not in ANSWER_FIELDS}
            row.update({"extra": extra} if extra else {})
            changed += row != rows[i]
            rows[i] = row
        path.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows))
        print(f"{setup}: {changed} of {len(last)} answers changed")
    return 0


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def _p90(values: list[float]) -> float | None:
    """Nearest rank: the value 90% of the way up the sorted list."""
    return sorted(values)[math.ceil(0.9 * len(values)) - 1] if values else None


def latency_summary(run_dir: Path, setups: list[str]) -> dict[str, Any]:
    """Per setup, over each company's latest answer: how many finished, the vendor call's median and p90, and the item's
    median (our clock, for the whole item in the latency pass)."""
    report: dict[str, Any] = {}
    for setup in setups:
        path = runner.answers_path(run_dir / setup, setup)
        if not path.exists():
            continue
        latest = {row["domain"]: row for row in runner.load_rows(path)}
        rows = list(latest.values())
        finished = [r for r in rows if r["status"] in ("ok", "not_found")]
        calls = [r["latency_ms"] for r in finished if r.get("latency_ms") is not None]
        items = [r["item_ms"] for r in finished if r.get("item_ms") is not None]
        commits = sorted({(r.get("harness") or {}).get("commit") for r in rows} - {None})
        report[setup] = {
            "companies": len(rows), "finished": len(finished), "errors": len(rows) - len(finished),
            "calls": len(calls), "median_call_ms": _median(calls), "p90_call_ms": _p90(calls),
            "median_item_ms": _median(items), "commits": commits,
        }
    return report


def write_latency_report(run_dir: Path, report: dict[str, Any]) -> None:
    (run_dir / "latency.json").write_text(json.dumps(report, indent=1))
    cell = {None: "n/a"}
    rows = [
        f"| {setup} | {r['companies']} | {r['finished']} | {r['errors']} | {r['calls']} | "
        f"{cell.get(r['median_call_ms'], r['median_call_ms'])} | {cell.get(r['p90_call_ms'], r['p90_call_ms'])} | "
        f"{cell.get(r['median_item_ms'], r['median_item_ms'])} | {', '.join(r['commits']) or 'n/a'} |"
        for setup, r in report.items()
    ]
    text = "\n".join([
        "# Latency pass", "",
        "| setup | companies | finished | errors | calls | median call ms | p90 call ms | median item ms | commit |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows, "",
        "Medians and p90 are over each company's latest answer. A call is a finished answer (ok or not_found); its latency is "
        "the vendor's call without our connection setup. The item is our clock for the whole company or batch, after the "
        "warm-up and the pacer. Model turn time is not reported: none of these setups makes an agent turn. Nimble and Seltz "
        "extraction-model time is inside the item, not the call. Compare only rows with the same commit.", "",
    ])
    (run_dir / "latency.md").write_text(text)
    print(f"Wrote {run_dir}/latency.md and latency.json")


def cmd_latency(tasks_path: Path, setup_names: list[str] | None, ids: set[str] | None, limit: int, run_dir: Path,
                execute: bool, summary_only: bool) -> int:
    from dotenv import load_dotenv

    from . import registry

    load_dotenv(ROOT / ".env")
    if summary_only:
        names = setup_names or sorted(p.name for p in run_dir.iterdir() if (p / f"{p.name}.jsonl").exists())
        write_latency_report(run_dir, latency_summary(run_dir, names))
        return 0
    companies = runner.load_companies(tasks_path)
    if ids:
        companies = [c for c in companies if c.domain in ids]
    if limit:
        companies = companies[:limit]
    adapters = [registry.build(name) for name in (setup_names or registry.main_setups())]
    for adapter in adapters:
        pending = len([c for c in companies if c.domain not in runner.done_domains(run_dir / adapter.setup, adapter.setup)])
        missing = f"  missing: {', '.join(adapter.missing_env())}" if adapter.missing_env() else ""
        print(f"{adapter.setup:32s} {pending:4d} of {len(companies)} companies to look up{missing}")
    blocked = [a.setup for a in adapters if a.missing_env() and any(
        c.domain not in runner.done_domains(run_dir / a.setup, a.setup) for c in companies)]
    if not execute:
        print(f"\nPlan only. Add --execute to call the tools; this spends money. Answers go to {run_dir}/<setup>/")
        return 0
    if blocked:
        print(f"\nNot running: missing credentials for {', '.join(blocked)}")
        return 1
    version = harness_version()
    for adapter in adapters:
        counts = runner.run_latency(adapter, companies, run_dir / adapter.setup, version)
        print(f"{adapter.setup}: {counts}", flush=True)
    write_latency_report(run_dir, latency_summary(run_dir, [a.setup for a in adapters]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Company Enrichment benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_self = sub.add_parser("selftest", help="Offline check of grader, configs, and sample data")
    p_self.add_argument("--tasks", type=Path, default=ROOT / "data/sample.jsonl")
    p_run = sub.add_parser("run", help="Ask each setup about every company and save the answers")
    p_run.add_argument("--tasks", type=Path, required=True,
                       help="JSONL of companies: a Hugging Face dataset file, or rows with a `domain` and `company`")
    p_run.add_argument("--setups", help="Comma-separated setup names (default: every main setup)")
    p_run.add_argument("--out", type=Path, default=None, help="Run folder (default: runs/<UTC time>). Reuse it to resume.")
    p_run.add_argument("--execute", action="store_true", help="Call the tools. Without it, only print the plan.")
    p_run.add_argument("--workers", type=int, default=4, help="Parallel requests per setup")
    p_grade = sub.add_parser("grade", help="Grade a run's answers against ground truth and save the verdicts")
    p_grade.add_argument("--tasks", type=Path, required=True, help="The ground truth the run asked about")
    p_grade.add_argument("--run", type=Path, required=True, help="Run folder; graded.json is written into it")
    p_grade.add_argument("--setups", help="Comma-separated setup names (default: every setup in the run folder)")
    p_grade.add_argument("--workers", type=int, default=8, help="Companies graded at once (model judge calls)")
    sub.add_parser("list-tools", help="List configured tools and setups")
    p_reread = sub.add_parser("reread", help="Read a run's saved replies again with this checkout's parsers (no calls)")
    p_reread.add_argument("--run", type=Path, required=True, help="Run folder; its answers are rewritten in place")
    p_reread.add_argument("--setups", required=True,
                          help="Comma-separated setups: exa-research-v2, people-data-labs, company-enrich or zoominfo")
    p_lat = sub.add_parser("latency", help="Latency pass: one company at a time, setups one after another; no grading")
    p_lat.add_argument("--tasks", type=Path, required=True, help="JSONL of companies, as for run")
    p_lat.add_argument("--setups", help="Comma-separated setup names (default: every main setup)")
    p_lat.add_argument("--domains", help="Comma-separated company domains to use (default: all)")
    p_lat.add_argument("--limit", type=int, default=0, help="Use only the first N companies after --domains (default: all)")
    p_lat.add_argument("--out", type=Path, required=True,
                       help="Latency folder; reuse it to resume. latency.md and latency.json are written into it")
    p_lat.add_argument("--execute", action="store_true", help="Call the tools. Without it, only print the plan.")
    p_lat.add_argument("--summary-only", action="store_true", help="Rebuild latency.md and latency.json from --out, no calls")
    args = parser.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest(args.tasks)
    if args.cmd == "run":
        from datetime import datetime, timezone

        out = args.out or ROOT / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        names = [s.strip() for s in args.setups.split(",") if s.strip()] if args.setups else None
        return cmd_run(args.tasks, names, out, args.execute, args.workers)
    if args.cmd == "grade":
        names = [s.strip() for s in args.setups.split(",") if s.strip()] if args.setups else None
        return cmd_grade(args.tasks, args.run, names, args.workers)
    if args.cmd == "reread":
        return cmd_reread(args.run, [s.strip() for s in args.setups.split(",") if s.strip()])
    if args.cmd == "latency":
        names = [s.strip() for s in args.setups.split(",") if s.strip()] if args.setups else None
        ids = {s.strip() for s in args.domains.split(",") if s.strip()} if args.domains else None
        return cmd_latency(args.tasks, names, ids, args.limit, args.out, args.execute, args.summary_only)
    if args.cmd == "list-tools":
        for tool, setups in load_tools().items():
            print(f"{tool}: {', '.join(setups)}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

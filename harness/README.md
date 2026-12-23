# harness

Runs the benchmark and calls each tool. No grading logic lives here.

- `run.py` — Command-line runner: `selftest`, `run`, `grade` and `list-tools`.
- `runner.py` — Asks each setup about every company, saves the answers, and skips companies a setup already answered, so a stopped run can resume.
- `registry.py` — Reads `tools/<tool>.yaml` and builds each setup's adapter from `adapters/<tool>.py`.
- `tool_base.py` — The base class every adapter extends.
- `adapters/` — The request and response code for each tool, one file per tool.
- `models.py` — The shapes of a company and of one setup's answer.
- `company.py` — The company record every adapter returns, and how it turns into the graded fields.
- `web_research.py` — The question, output schema and response parsing that Exa, Firecrawl, Nimble, Parallel, Seltz and the model-only baseline share, and the model step that reads search results for Nimble's and Seltz's search setups.
- `vendor_values.py` — Helpers for reading values out of responses whose field names vary.
- `http_client.py` — Sends HTTP requests with retries and timing, and removes API keys before anything is saved. Calls to one vendor host share kept-open connections, and connection setup (DNS, TCP and TLS) is timed and subtracted from a call's latency.
- `llm.py` — Structured answers from an OpenAI model, on Azure OpenAI or OpenAI: the Nimble and Seltz search setups' extraction and the model judge.

## Tasks

`--tasks` takes a Hugging Face dataset file (`input_domain`, `input_name`, `hq_city`, `hq_country`, `headcount_min`, `headcount_max`, `headcount_exact`, `linkedin_url_alternates`, ...) or flat rows like `data/sample.jsonl`. `runner.truth_of` turns a dataset row into the fields the grader reads.

## What a run writes

```text
runs/<run>/
├── <setup>.jsonl           one answer per company, in the format `grade` reads
├── raw/<setup>/<domain>.json   the tool's response, with API keys removed
└── graded.json             the verdicts, written by `grade`
```

`python -m harness.run run --tasks <file>` prints the plan and stops. Add `--execute` to call the tools, which costs money. Pass the same `--out` folder again to resume a run. Each answer records `harness`: the commit it ran on, whether the checkout had uncommitted changes (`dirty`), and the setup's concurrency (`workers`). Compare latency only between answers of the same commit.

An answer's `latency_ms` is the vendor's time, without our connection setup. For a single request it excludes a retry's backoff. For the Nimble and Seltz search setups it is the search request only; the extraction model's time is ours and is saved as `extraction.latency_ms` in the raw file.

The agent setups (Firecrawl agent, Nimble agents, Parallel) start a run and then check on it. All three are timed the same way, by our own clock: from the request that starts the run until the result is in hand, less our connection setup. Status is checked every second, so a run can read up to 1 s long; Parallel's result call waits on Parallel's side and returns when the run ends. Retries during the run count. Nimble's and Parallel's own run times (`created_at` to `completed_at` / `modified_at`) are saved as `vendor_run_ms` in the raw file for reference.

ZoomInfo runs through the `gtm` CLI, so its time includes starting the CLI, and one call covers a batch of companies.

## Latency pass

`python -m harness.run latency --tasks <file> --out <folder>` times each setup on its own: one company (or one ZoomInfo batch) at a time, setups one after another. Without `--execute` it prints the plan and stops. Each setup opens its connection to the vendor first, untimed, then runs its companies in order. Answers go to `<folder>/<setup>/<setup>.jsonl`, the same format `run` writes. Pass the same `--out` again to resume.

Each answer has `latency_ms`, as above, and `item_ms`: the wall time of the item's call, divided across the companies it covered. `item_ms` includes the extraction model for Nimble and Seltz.

`--summary-only` rebuilds `latency.md` and `latency.json` from the answers on disk and calls nothing. It gives the median and 90th percentile (nearest rank) of `latency_ms` per setup, and the median `item_ms`. Model turn time is not reported, because none of these setups runs an agent turn of its own.

## What `grade` writes

`python -m harness.run grade --tasks <file> --run runs/<run>` grades every `<setup>.jsonl` in the folder (or `--setups`) and writes `graded.json`:

- `cases`: one per company, with its `case_slug` (the dataset's `case_id`, else the domain), name, domain, slice and ground truth (`reference`).
- `runs`: one per setup and company, with the answer (`normalized`), status, latency, cost, the answer's `harness`, the request settings and the raw response, and `metrics`:
  - `resolved`: 1 when the setup found the company.
  - `coverage_<field>` and `attribute_coverage_pct`: which of the five fields came back, and their share.
  - `reference_correct_<field>`: 1 or 0 for each field the ground truth has, with `judge_method` (`code` or `model`) and the model judge's `rationale`.
  - `reference_accuracy_when_present_pct` and `correct_field_yield_pct`: correct fields over fields returned, and over fields in the ground truth.

Field names in `graded.json` are `hq_location`, `industry`, `headcount_band`, `founded_year` and `linkedin_url`. A company with no answer in a setup's file, or only an error, is graded wrong on every field it has ground truth for, as on the board; `grade` prints how many, and `run` asks again for them.

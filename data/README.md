# data

This folder holds a 4-company public sample (`sample.jsonl`) for offline verification (`selftest`) and schema reference.

## Public vs. private evaluation sets

- **Public split:** 10 companies published on Hugging Face at [`openbenchmarks/OB-Company-Enrichment-Firmographics`](https://huggingface.co/datasets/openbenchmarks/OB-Company-Enrichment-Firmographics).
- **Public sample (`sample.jsonl`):** 4 well-known companies (`stripe.com`, `figma.com`, `vercel.com`, `linear.app`) used to verify the CLI and grader without API keys.
- **Private split:** The 873 companies the published leaderboard is scored on stay private so providers cannot train on them.

`--tasks` takes a Hugging Face dataset file as published, or a file in the flat schema below.

## Files and schema

- `sample.jsonl` — One JSON object per line.

| Field | Type | Description |
|---|---|---|
| `domain` | string | Canonical company domain (for example, `stripe.com`). |
| `company` | string | Company name. |
| `hq` | string | Headquarters city and country (for example, `San Francisco, United States`). |
| `industry` | string | Ground-truth industry label. |
| `employee_band` | string | Standardized employee count band (for example, `501-1000`). |
| `employee_count` | integer, optional | The exact employee count beside the band, when the source gives one (LinkedIn's member count). An answer's exact count is checked against it. |
| `founded_year` | integer | Year the company was founded. |
| `linkedin_url` | string | Canonical company LinkedIn URL. |

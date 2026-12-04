# Results layout

**Tables and the site read only `results/official/official.jsonl`** (1,355 runs, built by
`python tools/build_official_results.py`; provenance in `results/official/MANIFEST.json`, a `_source` field on
every record). Transcripts for every LLM run are in `results/official/transcripts/`.

| Path | Class | What it is |
|---|---|---|
| `official/` | **canonical** | merged results, transcripts, manifest, REPORT.md, env_info_*.json (hardware) |
| `archive/sources/haiku_official.jsonl` | source | Haiku runs (designated source for haiku) |
| `archive/sources/local_official.jsonl` | source | local-model runs, incl. gemma4_26b supplementary (designated source) |
| `archive/sources/nano_official_haiku_copy.jsonl` | historical | copy of Haiku rows made by the nano branch; never used |
| `nano_low/` | source | nano 63-day runs at low effort (designated), spend ledger `usage.jsonl` |
| `nano/` | source / historical | `nano_756.jsonl` is the designated 756-day nano source; `nano_63.jsonl` (medium effort) is superseded |
| `archive/logs/` | historical | Haiku run logs |
| `official_tools_prompt_v0/` | historical | Haiku tools runs WITHOUT the tool reminder (superseded) |
| `diag/` | historical | nano effort / ceiling diagnostics |
| `analysis/` | derived | local-model summary CSVs by the teammate |
| `smoke/`, `tooltest/` | historical | smoke and tool tests |

Directories were labeled rather than moved because teammates' configs, tests and docs reference these paths.
Known gap: tool-variant results by Haiku, nano and the local models predate the `info` channel (no M5 EPS history);
see design_bible.txt v0.8.

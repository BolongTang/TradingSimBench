# TradingSimBench website (Quarto)

```bash
pip install -r requirements.txt
quarto render        # -> _site/
quarto preview
```

- Tables and figures read ONLY `../results/official/official.jsonl` (1,355 runs, one record per planned run,
  built from the per-branch result files by `python ../tools/build_official_results.py`; see
  `../results/README.md` and `../results/official/MANIFEST.json`). Set `TSB_RESULTS=/path/to/file.jsonl` to render
  another file. Without completed results, the tables show placeholders.
- After any change to results, rebuild the canonical file first, then render.
- Paragraphs are **instructions** (yellow boxes titled "WRITE BY HAND"), written down to sentence level.
  Replace each box with your own paragraph; do not publish the boxes.
- The Reference pages include `../docs/*.md`, so edit those files, not the `.qmd` wrappers.

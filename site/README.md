# TradingSimBench website (Quarto)

```bash
pip install -r requirements.txt
quarto render        # -> _site/
quarto preview
```

- Tables and figures are computed by `_helpers.py` from `../results/official/official.jsonl`
  (override with `TSB_RESULTS=/path/to/file.jsonl`). With no results every table is a labelled placeholder.
- Paragraphs are **instructions** (yellow boxes titled "WRITE BY HAND"), written down to sentence level.
  Replace each box with your own paragraph; do not publish the boxes.
- The Reference pages include `../docs/*.md`, so edit those files, not the `.qmd` wrappers.

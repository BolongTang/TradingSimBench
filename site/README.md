# TradingSimBench website (Quarto)

```bash
pip install -r requirements.txt
quarto render        # -> _site/
quarto preview
```

- Tables and figures use the shared `../results/official/official.jsonl` and the
  final Nano files `../results/nano_low/nano_63_low.jsonl` and
  `../results/nano/nano_756.jsonl`. The dedicated files take precedence for
  overlapping completed runs. Set `TSB_RESULTS=/path/to/file.jsonl` to render
  from a single file. Without completed results, the tables show placeholders.
- Paragraphs are **instructions** (yellow boxes titled "WRITE BY HAND"), written down to sentence level.
  Replace each box with your own paragraph; do not publish the boxes.
- The Reference pages include `../docs/*.md`, so edit those files, not the `.qmd` wrappers.

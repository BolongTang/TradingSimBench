"""Rewrite the cost numbers in docs/models.md from the budget planner (run after any prompt or plan change).
Usage: python tools/refresh_cost_docs.py   (tests/test_docs_site.py fails when docs and planner disagree)"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tradingsimbench.agents.clients import Pricing, load_models  # noqa: E402
from tradingsimbench.agents.llm import VARIANTS  # noqa: E402
from tradingsimbench.budget import assumptions_for, per_call, plan, prompt_chars  # noqa: E402
from tradingsimbench.presets import env_from_preset  # noqa: E402

m = load_models(str(ROOT / "configs/models.json"))
sys_c, user_c, n = prompt_chars("M1", env_from_preset("IC-A"), 20)
spec = json.loads((ROOT / "configs/official.json").read_text())
_, per, _ = plan(spec, m, 50.0)
p = ROOT / "docs/models.md"
s = p.read_text()
s = re.sub(r"about [\d,]+ input tokens per plain call", f"about {round((sys_c + user_c) / 3, -2):,.0f} input tokens per plain call", s)
for name in ("nano", "haiku", "opus"):
    pr = Pricing(m[name]["price_in"], m[name]["price_out"])
    for v in VARIANTS:
        i, o, c = per_call(v, sys_c, user_c, n, assumptions_for(spec, m[name]), pr)
        f63 = f"{c * 63 * 1.03:.2f}" if name == "opus" else f"{c * 63 * 1.03:.3f}"
        s = re.sub(rf"\| {name} \| {v} \| [\d,]+ \| [\d,]+ \| [\d.]+ \| [\d.]+ \|",
                   f"| {name} | {v} | {i:,.0f} | {o:,.0f} | {f63} | {c * 756 * 1.03:.2f} |", s)
    s = re.sub(rf"(\| {name} \| [\d,]+ \| )[\d.]+( \|)", rf"\g<1>{per[name]:.2f}\2", s)
s = re.sub(r"\*\*Total paid\*\* \| \| \*\*[\d.]+\*\*", f"**Total paid** | | **{sum(per.values()):.2f}**", s)
p.write_text(s)
print("planned total", round(sum(per.values()), 2))

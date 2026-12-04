import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import build_official_results as b  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_canonical_file_is_complete_and_single_source():
    m = json.loads((ROOT / "results/official/MANIFEST.json").read_text())
    assert m["missing_runs"] == [] and m["llm_runs_without_transcript"] == []
    rows = [json.loads(x) for x in (ROOT / "results/official/official.jsonl").read_text().splitlines() if x]
    assert len(rows) == m["canonical_runs"] == m["planned_runs"]
    assert len({r["key"] for r in rows}) == len(rows)
    assert all(r["status"] == "ok" for r in rows)
    for r in rows:   # every LLM family comes only from its designated source
        if r["agent"].startswith("llm:nano"):
            assert r["_source"] == ("nano-756d" if r["days"] == 756 else "nano-63d-low")
        if r["agent"].startswith("llm:haiku"):
            assert r["_source"] == "haiku"


def test_transcript_name_and_plan_keys():
    assert b.key_to_transcript("IC-A|M1|llm:nano:both|0|63") == "IC-A_M1_llm-nano-both_0_63.jsonl.gz"
    spec = json.loads((ROOT / "configs/official.json").read_text())
    assert len(b.plan_keys(spec)) == 1355

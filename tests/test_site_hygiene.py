"""Citations on the website resolve to BibTeX entries, and the site has the pieces the rubric requires."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_citations_resolve_and_bibtex_is_protected():
    r = subprocess.run([sys.executable, str(ROOT / "tools/check_site.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_python_is_cited_and_footer_names_authors_and_repo():
    bib = (ROOT / "site/references.bib").read_text()
    assert "python313" in bib and "harris2020numpy" in bib and "hunter2007matplotlib" in bib
    assert "[@python313]" in (ROOT / "site/reproduce.qmd").read_text()
    cfg = (ROOT / "site/_quarto.yml").read_text()
    assert "github.com/BolongTang/TradingSimBench" in cfg and "Authors:" in cfg and "bibliography: references.bib" in cfg


def test_readme_has_ai_usage_statement_naming_models():
    t = (ROOT / "README.md").read_text()
    assert "## Use of AI tools" in t and "claude-sonnet-5-5" in t and "Claude Code" in t
    for m in ("claude-opus-5", "claude-haiku-5-5", "gpt-5-nano", "gemma4:26b"):
        assert m in t

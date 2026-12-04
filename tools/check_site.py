"""Checks for the website sources: citations against site/references.bib, and the words the prose rules forbid.

Usage: python tools/check_site.py            (exit code 1 if a citation problem is found)
Banned words are only reported (exit code unaffected): 'leverage' is also the name of initial condition IC-C
and a finance term, so each hit needs a human decision.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent / "site"
BANNED = [
    "advanced", "all-encompassing", "apt", "backdrop", "beg the question", "bridges? the gap", "bridges? a gap",
    "comprehensive", "critical", "crucial", "data-driven", "delves?", "drastic", "drives forward", "elucidat\\w*",
    "embarks?", "exploration", "fill(?:s)? (?:that|the|a) gap", "fresh perspectives?", "hidden factors?", "imperative",
    "insights? from", "insights?", "interrogat\\w*", "intricate", "intriguing", "key insights", "kind of", "leverag\\w*",
    "meticulous(?:ly)?", "multifaceted", "novel", "nuances?", "offers? crucial insight", "plummeted", "profound",
    "rapidly", "reveals", "sheds? light", "shocking", "soared", "unparalleled", "unveiling", "valuable", "wanna",
]
BANNED_RE = re.compile(r"\b(" + "|".join(BANNED) + r")\b", re.I)


def bib_keys(text: str) -> set[str]:
    return set(re.findall(r"^@\w+\{([^,\s]+),", text, re.M))


def cited_keys(text: str) -> tuple[set[str], list[str]]:
    """Keys cited with [@key] or @key, and suspicious '(@key)' forms."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)           # code cells
    text = re.sub(r"@(?:tbl|fig|sec|eq)-[\w-]+", "", text, flags=re.I)       # cross-references are not citations
    keys = set(re.findall(r"@([A-Za-z][\w:.-]*[A-Za-z0-9])", text))
    bad = re.findall(r"\(@[A-Za-z][\w:.-]*\)", text)
    return keys, bad


def main() -> int:
    bib = (SITE / "references.bib").read_text()
    have = bib_keys(bib)
    problems, banned = [], []
    for f in sorted(SITE.glob("*.qmd")):
        text = f.read_text()
        keys, bad = cited_keys(text)
        problems += [f"{f.name}: unknown citation key @{k}" for k in sorted(keys - have)]
        problems += [f"{f.name}: '{b}' should be [@key]" for b in bad]
        body = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in BANNED_RE.finditer(body):
            banned.append((f.name, m.group(0).lower()))
    for entry in re.findall(r"^\s*title\s*=\s*\{(.*)\},?\s*$", bib, re.M):
        unprotected = re.sub(r"\{[^{}]*\}", "", entry)
        if not entry.startswith("{") and re.search(r"\b[A-Z][A-Za-z]*[A-Z]\w*\b", unprotected):
            problems.append(f"references.bib: protect capitals with braces in title '{entry[:50]}'")
    for p in problems:
        print("CITATION:", p)
    from collections import Counter
    for (name, word), n in sorted(Counter(banned).items()):
        print(f"BANNED WORD: {name}: '{word}' x{n}")
    print(f"{len(have)} bib entries; {len(problems)} citation problems; {len(banned)} banned-word hits (report only)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

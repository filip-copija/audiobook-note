#!/usr/bin/env python3
"""Leak check for a knowledge note: company data, private data, configs, secrets.

Usage: python3 check_note.py note.md [--terms extra_terms.txt]
Term files: one regex per line, case-insensitive whole words; prefix "cs:" = raw case-sensitive regex.
Exit 0 = clean, 1 = findings (printed as: CATEGORY | line | match).
"""
import argparse
import re
import sys
from pathlib import Path

# Work/private terms are NOT hardcoded (public repo). They are loaded from:
#   <skill>/references/prywatne_terminy.txt, ~/.config/audiobook-note/prywatne_terminy.txt, --terms
COMPANY_TERMS = []
DEFAULT_TERM_FILES = [
    Path(__file__).resolve().parent.parent / "references" / "prywatne_terminy.txt",
    Path.home() / ".config" / "audiobook-note" / "prywatne_terminy.txt",
]

PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "IP": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "HOST/PORT": r"\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d+)?\b|\b[a-z][\w.-]*:\d{2,5}\b|\bport(?:u|em|y)?\s+\d{2,5}\b",
    "URL": r"https?://\S+",
    "PATH": r"(?:~|/home|/Users|/etc|/mnt|/var|[A-Z]:\\)[/\\][\w./\\-]+|\b[\w.-]+\.(?:json|ya?ml|toml|env|ini|conf|cfg|onnx|ckpt)\b",
    "SECRET": r"\b(?:sk-|ghp_|gho_|github_pat_|xox[bp]-|AKIA|AIza)[\w-]{8,}|\b[A-Fa-f0-9]{32,}\b|\b[A-Za-z0-9+/]{40,}={0,2}",
    "CONFIG-KEY": r"\b(?:api[_ ]?key|apikey|baseurl|base_url|api[_ ]?token|access[_ ]token|bearer|password\s*[:=]|hasło\s*[:=]|secret[_ ]?key|providers|settings\.json)\b|\.env\b",
    "CODE/CMD": r"`[^`]+`|^\s*(?:\$|sudo|pip|npm|gh|git|ollama|curl|docker)\s",
    "TICKET-NO": r"\b\d{7}\b",
    "HANDLE": r"(?<![\w.])@[\w-]{3,}",
}


def scan(text, extra_terms):
    findings = []
    company = [re.compile(t[3:]) if t.startswith("cs:") else re.compile(rf"(?<![\w-]){t}(?![\w-])", re.I)
               for t in COMPANY_TERMS + extra_terms]
    pats = {k: re.compile(v, re.M | re.I) for k, v in PATTERNS.items()}
    for n, line in enumerate(text.splitlines(), 1):
        for rx in company:
            for m in rx.finditer(line):
                findings.append(("PRIVATE-TERM", n, m.group(0)))
        for cat, rx in pats.items():
            for m in rx.finditer(line):
                findings.append((cat, n, m.group(0)))
    return findings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("note")
    ap.add_argument("--terms", help="file with extra forbidden terms (regex, one per line)")
    a = ap.parse_args()
    extra = []
    for f in DEFAULT_TERM_FILES + ([Path(a.terms)] if a.terms else []):
        if f.exists():
            extra += [l.strip() for l in f.read_text(encoding="utf-8").splitlines()
                      if l.strip() and not l.startswith("#")]
    found = scan(Path(a.note).read_text(encoding="utf-8"), extra)
    for cat, n, m in found:
        print(f"{cat} | {n} | {m}")
    print(f"WYNIK: {'CZYSTO' if not found else f'{len(found)} trafień'}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()

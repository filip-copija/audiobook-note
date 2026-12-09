#!/usr/bin/env bash
# Scans git-tracked (or only staged) files for personal data and secrets.
#
# Usage: scripts/privacy_check.sh [--staged]
#   default   scan every tracked file (working-tree content)
#   --staged  scan only staged files (index content), e.g. from a pre-commit hook
# Untracked files are never scanned.
#
# Also runs the skill's check_note.py on .md/.txt files and fails only on
# PRIVATE-TERM hits. Those terms come from each user's own, git-ignored terms
# file, so no private term ever has to live in the repository.
# Set PYTHON to choose the interpreter (default: python3).
# Exit 0 and "PRIVACY: CLEAN", or exit 1 and the list of hits.
set -euo pipefail

mode="all"
case "${1:-}" in
  "") ;;
  --staged) mode="staged" ;;
  -h | --help)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  *)
    echo "privacy_check: unknown option: $1" >&2
    exit 2
    ;;
esac

cd "$(git rev-parse --show-toplevel)"
python_bin="${PYTHON:-python3}"
check_note="skill/audiobook-note/scripts/check_note.py"

files=()
if [[ "$mode" == "staged" ]]; then
  mapfile -d '' files < <(git diff --cached --name-only --diff-filter=ACMR -z)
else
  mapfile -d '' files < <(git ls-files -z)
fi
if ((${#files[@]} == 0)); then
  echo "PRIVACY: CLEAN (no files to scan)"
  exit 0
fi

grep_args=(-I -o -n -E)
if [[ "$mode" == "staged" ]]; then
  grep_args=(--cached "${grep_args[@]}")
fi

hits=""
add_hits() { # <label> <text>; one hit per line
  local label="$1" text="$2" line
  while IFS= read -r line; do
    if [[ -n "$line" ]]; then
      hits+="${label}  ${line}"$'\n'
    fi
  done <<<"$text"
}

# Scans with git grep -o (prints file:line:match), then drops allowed matches.
scan() { # <label> <regex> [allowed-match regex]
  local label="$1" regex="$2" allowed="${3:-}" out
  out="$(git grep "${grep_args[@]}" -e "$regex" -- "${files[@]}" || true)"
  if [[ -n "$allowed" ]]; then
    out="$(grep -vE ":${allowed}\$" <<<"$out" || true)"
  fi
  add_hits "$label" "$out"
}

scan EMAIL '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' '[^:]*(noreply|example\.)[^:]*'
scan IPV4 '\b([0-9]{1,3}\.){3}[0-9]{1,3}\b' '(127\.0\.0\.1|0\.0\.0\.0)'
scan PRIVATE-KEY '-----BEGIN ([A-Z]+ )*PRIVATE KEY'
scan TOKEN '\b(sk-|ghp_|github_pat_|AKIA|AIza|xox[bp]-)[A-Za-z0-9_-]{8,}'

if [[ -f "$check_note" ]]; then
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT
  for file in "${files[@]}"; do
    [[ "$file" == *.md || "$file" == *.txt ]] || continue
    target="$file"
    if [[ "$mode" == "staged" ]]; then
      target="$tmp_dir/staged"
      git show ":$file" >"$target"
    fi
    [[ -f "$target" ]] || continue
    # check_note.py prints "CATEGORY | line | match" and exits 1 on any category.
    while IFS= read -r line; do
      if [[ "$line" == "PRIVATE-TERM | "* ]]; then
        add_hits PRIVATE-TERM "${file}:${line#PRIVATE-TERM | }"
      fi
    done < <("$python_bin" "$check_note" "$target" || true)
  done
else
  echo "privacy_check: $check_note not found, private-term scan skipped" >&2
fi

if [[ -n "$hits" ]]; then
  printf '%s' "$hits"
  echo "PRIVACY: $(grep -c . <<<"$hits") hit(s)"
  exit 1
fi
echo "PRIVACY: CLEAN"

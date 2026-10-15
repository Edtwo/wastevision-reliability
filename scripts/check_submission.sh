#!/usr/bin/env bash
# Pre-submission checks for paper/main.pdf. Exit code = number of failed checks.
cd "$(dirname "$0")/.."
PDF=paper/main.pdf
LOG=paper/main.log
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=python
FAIL=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; FAIL=$((FAIL+1)); }

[ -f "$PDF" ] || { echo "FAIL  $PDF not found"; exit 1; }
TXT=$(mktemp); pdftotext -layout "$PDF" "$TXT"

# 1. Page limit: main content (before the References heading) within 8 pages.
PAGES=$(pdfinfo "$PDF" | awk '/^Pages:/{print $2}')
REF_PAGE=""
for p in $(seq 1 "$PAGES"); do
  if pdftotext -f "$p" -l "$p" "$PDF" - | grep -qE "^([0-9]+ )?References[[:space:]]*$"; then REF_PAGE=$p; break; fi
done
if [ -z "$REF_PAGE" ]; then fail "no References heading found (pages=$PAGES)";
else
  # Content may share the References page; count it only if text precedes the heading there.
  # (review-mode header lines and line-number ruler excluded)
  BEFORE=$(pdftotext -f "$REF_PAGE" -l "$REF_PAGE" "$PDF" - | sed -E '/^([0-9]+ )?References[[:space:]]*$/,$d' \
    | grep -vE "WACV|CONFIDENTIAL|Track|^#|^\s*[0-9]+\s*$" | grep -c '[A-Za-z]')
  MAIN=$((REF_PAGE - 1)); [ "$BEFORE" -gt 3 ] && MAIN=$REF_PAGE
  if [ "$MAIN" -le 8 ]; then pass "main content spans $MAIN page(s) (total $PAGES, references start p.$REF_PAGE)";
  else fail "main content spans $MAIN pages (>8)"; fi
fi

# 2. Anonymization (PDF text, PDF metadata, LaTeX sources).
PAT='Luu|Johnathan|Allen|johna\b|johnathankluu|yahoo\.com|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}'
HITS=$( { grep -inE "$PAT" "$TXT"; pdfinfo "$PDF" | grep -iE "$PAT|^Author"; grep -rinE "$PAT" paper/main.tex paper/sections paper/tables; } 2>/dev/null | grep -vE "^Author:\s*$")
if [ -z "$HITS" ]; then pass "no identifying names or emails"; else fail "identifying strings:"; echo "$HITS" | head -20; fi
URLS=$(grep -oE "https?://[^ )}>]+" "$TXT" | sort -u | grep -vE "github\.com/ultralytics|doi\.org|arxiv\.org|proceedings\.mlr\.press|zenodo\.org|openaccess\.thecvf\.com")
if [ -z "$URLS" ]; then pass "no non-anonymous URLs"; else fail "URLs to review:"; echo "$URLS"; fi
GH=$(grep -rnoiE "github\.com/[A-Za-z0-9_-]+" "$TXT" paper/sections 2>/dev/null | grep -vi ultralytics)
if [ -z "$GH" ]; then pass "no GitHub usernames"; else fail "GitHub links:"; echo "$GH"; fi

# 3. LaTeX log: undefined references or citations; '??' in the PDF.
if grep -qiE "undefined (reference|citation)|There were undefined|Citation .* undefined|Reference .* undefined" "$LOG"; then
  fail "undefined references/citations in $LOG"; grep -iE "undefined" "$LOG" | sort -u | head
else pass "no undefined references or citations"; fi
if grep -q "^!" "$LOG"; then fail "LaTeX errors in $LOG"; grep -A2 "^!" "$LOG" | head; else pass "no LaTeX errors"; fi
if grep -q "??" "$TXT"; then fail "'??' appears in PDF text"; else pass "no '??' in PDF"; fi
if grep -q "TODO\|\\\\TODO\|INTROFINDINGS\|CONTRIB" "$TXT" paper/sections/*.tex; then fail "TODO / placeholder text remains"; grep -n "TODO\|INTROFINDINGS\|CONTRIB" paper/sections/*.tex | head; else pass "no placeholders"; fi

# 4. Every figure and table label is referenced in the text.
MISS=0
for L in $(grep -ohE "\\\\label\{(fig|tab):[^}]+\}" paper/sections/*.tex | sed 's/\\label{//;s/}//' | sort -u); do
  if ! grep -qE "\\\\(c|C)?ref\{[^}]*$L" paper/sections/*.tex; then echo "      unreferenced: $L"; MISS=1; fi
done
[ $MISS -eq 0 ] && pass "all figures and tables referenced" || fail "some figures/tables never referenced"

# 5. Numbers in the text match results.json.
if $PY scripts/check_numbers.py; then pass "numbers trace to results.json"; else fail "number check"; fi

# 6. Fonts embedded.
NOEMB=$(pdffonts "$PDF" | tail -n +3 | awk '{ if ($(NF-4) != "yes") print }')
if [ -z "$NOEMB" ]; then pass "all fonts embedded"; else fail "fonts not embedded:"; echo "$NOEMB"; fi

rm -f "$TXT"
echo "---- $FAIL check(s) failed"
exit $FAIL

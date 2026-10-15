"""Check that every number in the paper traces back to results.json.

1. Regenerates all tables and number macros from results/results.json into a temp dir and
   requires them to be byte-identical to paper/tables/ (tables cannot drift from results).
2. Scans paper/sections/*.tex for numeric literals. Results must be cited through the
   auto-generated macros; a literal is accepted only if it is a protocol constant listed
   below (a design choice, not a measured result). Anything else is flagged.
Exit code 1 on any mismatch.
"""
import filecmp
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
if not os.path.exists(PY):
    PY = sys.executable

# Protocol constants and other non-result literals that may appear in prose.
ALLOWED = {
    "0", "1", "2", "3", "5", "10", "20", "25", "30", "32", "35", "50", "60", "70", "80", "90", "95", "100", "101", "200",
    "640", "1000", "0.001", "0.002", "0.1", "0.5", "0.7", "0.8", "0.9",
}


def strip_tex(s):
    s = re.sub(r"(?<!\\)%.*", "", s)  # comments
    s = re.sub(r"\\(cite|ref|cref|Cref|label|includegraphics|input|url|href|eqref)\*?(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\[A-Za-z]+", " ", s)  # command names (macros carry the results)
    return s


def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([PY, os.path.join(ROOT, "src", "make_tables.py"), "--tag", "full", "--out", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("make_tables failed:\n" + r.stderr)
            return 1
        paper_tables = os.path.join(ROOT, "paper", "tables")
        for f in sorted(os.listdir(tmp)):
            a, b = os.path.join(tmp, f), os.path.join(paper_tables, f)
            if not os.path.exists(b) or not filecmp.cmp(a, b, shallow=False):
                print(f"MISMATCH: paper/tables/{f} differs from what results.json generates (rerun make_tables.py)")
                ok = False
    sec_dir = os.path.join(ROOT, "paper", "sections")
    for f in sorted(os.listdir(sec_dir)):
        if not f.endswith(".tex"):
            continue
        for ln, line in enumerate(open(os.path.join(sec_dir, f), encoding="utf-8"), 1):
            text = strip_tex(line)
            for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])", text):
                if m.group(1) not in ALLOWED:
                    print(f"LITERAL: sections/{f}:{ln}: '{m.group(1)}' is not a macro or protocol constant")
                    ok = False
    print("number check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

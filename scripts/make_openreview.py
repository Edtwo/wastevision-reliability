"""Write OPENREVIEW.md from paper/openreview_template.md, expanding number macros.

The abstract field is taken from paper/sections/0_abstract.tex so the OpenReview abstract and the
paper abstract are identical; numbers come from paper/tables/numbers.tex (results.json).
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def macros():
    m = {}
    for line in open(os.path.join(ROOT, "paper", "tables", "numbers.tex"), encoding="utf-8"):
        r = re.match(r"\\newcommand\{(\\[A-Za-z]+)\}\{(.*)\}\s*$", line)
        if r:
            m[r.group(1)] = r.group(2)
    return m


def expand(text, m):
    for k in sorted(m, key=len, reverse=True):
        text = text.replace(k + "{}", m[k]).replace(k, m[k])
    left = re.findall(r"\\[A-Z][A-Za-z]+", text)
    assert not left, f"unexpanded macros: {left}"
    return text


def main():
    m = macros()
    abstract = open(os.path.join(ROOT, "paper", "sections", "0_abstract.tex"), encoding="utf-8").read()
    abstract = re.sub(r"\\(begin|end)\{abstract\}", "", abstract).strip()
    abstract = re.sub(r"(?<!\\)%.*", "", abstract)
    abstract = " ".join(abstract.split())
    # Plain-text form for the OpenReview field (no TeX escapes; contains no math).
    abstract = abstract.replace("vs.\\ ", "vs. ").replace("\\%", "%").replace("~", " ")
    tpl = open(os.path.join(ROOT, "paper", "openreview_template.md"), encoding="utf-8").read()
    out = expand(tpl.replace("<<ABSTRACT>>", abstract), m)
    words = len(re.sub(r"\\[a-z]+|[{}$~]", " ", expand(abstract, m)).split())
    out = out.replace("<<ABSTRACT_WORDS>>", str(words))
    open(os.path.join(ROOT, "OPENREVIEW.md"), "w", encoding="utf-8").write(out)
    print(f"OPENREVIEW.md written; abstract {words} words")
    tpl = open(os.path.join(ROOT, "paper", "results_summary_template.md"), encoding="utf-8").read()
    open(os.path.join(ROOT, "RESULTS_SUMMARY.md"), "w", encoding="utf-8").write(expand(tpl, m))
    print("RESULTS_SUMMARY.md written")


if __name__ == "__main__":
    main()

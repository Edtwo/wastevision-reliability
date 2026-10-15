"""Look up bibliographic records on Crossref (title query) and print the top matches."""
import json, sys, urllib.parse, urllib.request
for q in sys.argv[1:]:
    url = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(q)
    d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cite-check (mailto:anon@example.com)"}), timeout=60))
    print("==", q)
    for it in d["message"]["items"]:
        au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in it.get("author", []))
        yr = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        print("  ", it.get("DOI"), "|", (it.get("title") or [""])[0][:110], "|", (it.get("container-title") or [""])[0][:60], "|", yr, "|", au[:160])

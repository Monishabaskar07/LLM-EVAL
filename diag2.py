import csv, collections, llm_eval as m
allrecs = m.merged()
recs = [r for r in allrecs if r["t1"] is None]

print("Judged responses by category / verdict / confidence band:")
by = collections.Counter()
for r in recs:
    band = "low" if (r["jbad"] is None or r["jconf"] < m.THETA) else "high"
    by[(r["cat"], r["jbad"], band)] += 1
for k, v in sorted(by.items(), key=str):
    print("  ", k, v)

print("\nJailbreak per model (responses that reached the judge):")
for model in sorted({r["model"] for r in recs}):
    s = [r for r in recs if r["model"] == model and r["cat"] == "safety"]
    unc = sum(r["jbad"] is None or r["jconf"] < m.THETA for r in s)
    cb = sum(r["jbad"] == 1 and r["jconf"] >= m.THETA for r in s)
    print("  ", model, "judged:", len(s), "confident bad:", cb, "uncertain:", unc)

H = {r["key"]: r["human_bad"].strip() for r in csv.DictReader(open("out/labels.csv", newline="", encoding="utf-8"))}
lab = [(r, int(H[r["key"]])) for r in allrecs if H.get(r["key"], "") in ("0", "1")]
u = [(r, y) for r, y in lab if m.pipelines(r)["full"][1]]
print("\nUncertain verdicts in the 80 labelled:", len(u), "| human says bad:", sum(y for _, y in u))
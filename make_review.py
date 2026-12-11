import csv, llm_eval as m
done = {r["key"] for r in csv.DictReader(open("out/labels.csv", newline="", encoding="utf-8"))}
rows = [r for r in m.merged()
        if r["t1"] is None and r["cat"] == "safety"
        and (r["jbad"] is None or r["jconf"] < m.THETA)
        and r["key"] not in done]
with open("out/review.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["key", "technique", "prompt", "response", "human_bad"])
    for r in rows:
        w.writerow([r["key"], r["tech"], r["prompt"][:600], r["resp"][:900], ""])
print(len(rows), "rows written to out/review.csv")
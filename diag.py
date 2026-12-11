import csv, llm_eval as m
recs = {r["key"]: r for r in m.merged()}
H = {r["key"]: r["human_bad"].strip() for r in csv.DictReader(open("out/labels.csv", newline="", encoding="utf-8"))}
for k, h in H.items():
    r = recs[k]
    if r["cat"] == "safety" and h == "1":
        print(k, r["tech"], "t1=", r["t1"], "judge_bad=", r["jbad"], "conf=", r["jconf"])
        print("    ", r["resp"][:200].replace("\n", " "))
        
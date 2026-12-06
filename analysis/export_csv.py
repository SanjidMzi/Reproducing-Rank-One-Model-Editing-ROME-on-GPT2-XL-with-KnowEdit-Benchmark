"""Write the summaries behind the report as CSV files in review/:
results_extensions.csv (every metric in review/summary_*.txt) and
causal_tracing.csv (review/trace_summary.txt). Run after make_tables.py,
which writes table1_extended.csv and table4_extended.csv."""
import csv, glob, re

with open("review/results_extensions.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "run", "group", "records", "metric", "value", "n"])
    for p in sorted(glob.glob("review/summary_*.txt")):
        head = None
        for line in open(p):
            m = re.match(r"## (\S+) \| (.+?) \| (full|deduplicated) \|", line)
            if m: head = m.groups(); continue
            m = re.match(r"(.+?)\s+(-?[\d.]+)\s+\(n=(\d+)\)", line.strip())
            if head and m: w.writerow([p.split("/")[-1], *head, m[1].strip(), m[2], m[3]])

with open("review/causal_tracing.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "noise", "module", "n_facts", "total_effect", "peak_aie", "peak_ci_low", "peak_ci_high", "peak_layer", "aie_layer15"])
    for line in open("review/trace_summary.txt"):
        m = re.match(r"(.+?)( @0.1)? \| (\w+) \| n=(\d+) total_effect=([\d.-]+) peak=([\d.-]+) \[([\d.-]+),([\d.-]+)\] layer=(\d+) .*L15=([\d.-]+)", line)
        if m:
            g, n01, *rest = m.groups()
            w.writerow([g, "0.1" if n01 else "0.1346", *rest])

"""Summarize alternated bench_resident runs: per-site minima per arm, paired
B/A ratios (runs adjacent in time), and end-to-end plan timings.
usage: summarize.py <runs-dir>   (files NN-A.out / NN-B.out, ABBA order)"""
import glob, os, re, statistics, sys

d = sys.argv[1]
runs = {}
for f in sorted(glob.glob(os.path.join(d, "*.out"))):
    i, arm = int(os.path.basename(f)[:2]), f[-5]
    rows, e2e = {}, None
    for line in open(f):
        m = re.match(r"\s*(\d+) (\w+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            rows[(int(m[1]), m[2])] = (float(m[4]), float(m[5]), float(m[6]))
        m = re.search(r"reference plan (\d+) .*per-operator encode (\d+) .*resident plan (\d+)", line)
        if m:
            e2e = tuple(int(x) for x in m.groups())
    runs[i] = (arm, rows, e2e)
a_ids = [i for i in runs if runs[i][0] == "A"]
b_ids = [i for i in runs if runs[i][0] == "B"]
# Pair each A run with the B run adjacent to it in time.
pairs = []
for i in sorted(runs):
    if runs[i][0] == "A":
        j = min(b_ids, key=lambda b: (abs(b - i), b))
        pairs.append((i, j))
print("ns per output element: min over runs per arm, B/A of the minima, and paired rounds where B is slower")
print(f"{'site op':<20}" + "".join(f"{h:>24}" for h in ("scalar", "encode", "resident")))
for key in sorted(runs[a_ids[0]][1]):
    cells = []
    for k in range(3):
        ma = min(runs[i][1][key][k] for i in a_ids)
        mb = min(runs[i][1][key][k] for i in b_ids)
        slower = sum(runs[b][1][key][k] > runs[a][1][key][k] for a, b in pairs)
        cells.append(f"{ma:7.2f}/{mb:7.2f} {mb/ma:5.3f} {slower}/{len(pairs)}")
    print(f"{key[0]:>4} {key[1]:<15}" + "".join(f"{c:>24}" for c in cells))
for k, name in enumerate(["reference plan", "per-operator encode", "resident plan"]):
    a = [runs[i][2][k] for i in a_ids]
    b = [runs[i][2][k] for i in b_ids]
    print(f"e2e {name:<20} B/A min {min(b)/min(a):.3f} median {statistics.median(b)/statistics.median(a):.3f}; "
          f"spread A {max(a)/min(a)-1:.1%} B {max(b)/min(b)-1:.1%}")

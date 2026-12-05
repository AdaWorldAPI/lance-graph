import gdb, collections
hits = collections.Counter()
class Counter(gdb.Breakpoint):
    def stop(self):
        hits[self.location] += 1
        return False
gdb.execute("starti", to_string=True)
syms = gdb.execute("info functions cpu_guard", to_string=True).splitlines()
for line in syms:
    line = line.strip()
    if line.startswith("0x"):
        addr = line.split()[0]
        Counter("*" + addr)
gdb.execute("continue")
total = sum(hits.values())
print(f"CAPREADS breakpoints={len(gdb.breakpoints())} distinct_hit={len(hits)} total_hits={total}")

import sys, re, collections
G, SRC = sys.argv[1], sys.argv[2]
calls = collections.defaultdict(list)   # caller -> [(callee, kind, file, off)]
nodes = {}
for line in open(G):
    f = line.rstrip('\n').split('\t')
    if f[0] == 'call' and len(f) >= 7:
        calls[f[1]].append((f[2], f[3], f[4], int(f[5])))
    elif f[0] == 'node' and len(f) >= 9:
        nodes[f[1]] = (f[2], f[3], int(f[6]), int(f[7]))
inner = 'xlog_runtime::executor/::node_dispatch/::impl#::Executor[]::execute_node_uncached_inner().'
_, path, b0, b1 = nodes[inner]
src = open(f'{SRC}/{path}', 'rb').read()
body = src[b0:b1].decode()
arms = [(m.start() + b0, m.group(1)) for m in re.finditer(r'\n {12}(?:\| )?RirNode::([A-Za-z]+)', body)]
arms.append((b1, None))
STOP = re.compile(r'::execute_node(_uncached|_uncached_inner)?\(\)\.$')
def reach(start):
    seen, stack = set(), list(start)
    while stack:
        s = stack.pop()
        if s in seen: continue
        seen.add(s)
        for c, *_ in calls.get(s, []):
            if c.startswith(('xlog_', 'cudarc')) and c not in seen and not STOP.search(c):
                stack.append(c)
    return seen
print('node_kind\tdirect_callees\treached_fns\treached_crates\tcuda_symbols_reached\tdirect')
for (a, kind), (b, _) in zip(arms, arms[1:]):
    direct = sorted({c for c, k, p, o in calls[inner] if a <= o < b and c.startswith(('xlog_', 'cudarc')) and not STOP.search(c)})
    r = reach(direct)
    crates = sorted({s.split('::')[0] for s in r})
    cuda = sum(1 for s in r if s.startswith(('xlog_cuda', 'cudarc')) or 'Cuda' in s or 'cuda' in s.split('::')[-1].lower())
    short = [d.split('::')[-1] for d in direct]
    print(f'{kind}\t{len(direct)}\t{len(r)}\t{",".join(crates)}\t{cuda}\t{" ".join(short[:6])}')

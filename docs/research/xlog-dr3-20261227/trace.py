"""Real accepted changes: lance-graph main, first parent. Source = one .rs file under a src/. Statement = module -> module.
Node = (crate, top-level module). Output: events for keep.rs."""
import subprocess, re, sys, collections
R,REF=sys.argv[1:3]; git=lambda *a:subprocess.run(['git','-C',R,*a],capture_output=True,text=True,errors='replace').stdout
cat=subprocess.Popen(['git','-C',R,'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def blob(h):
    cat.stdin.write((h+'\n').encode()); cat.stdin.flush(); hd=cat.stdout.readline().split()
    if hd[1]==b'missing': return ''
    n=int(hd[2]); d=cat.stdout.read(n); cat.stdout.read(1); return d.decode('utf8','replace')
commits=git('rev-list','--first-parent','--reverse',REF).split(); print(len(commits),'commits',file=sys.stderr)
ok=lambda p:p.endswith('.rs') and '/src/' in p and '/examples/' not in p and '/tests/' not in p and '/bin/' not in p
def where(p):
    a,b=p.split('/src/',1); c=a.split('/')[-1].replace('-','_'); top=b.split('/')[0].removesuffix('.rs'); return c,('lib' if top in('lib','main') else top)
tree=lambda c:{x.split('\t')[1]:x.split()[2] for x in git('ls-tree','-r',c).split('\n') if x and ok(x.split('\t')[1])}
crates=set()
def says(p,text):
    c,m=where(p); t=re.sub(r'//[^\n]*','',text); out=set()
    seg=lambda s:'lib' if s in('self',) or s[:1].isupper() else s
    for g in re.findall(r'\bcrate::(\w+)',t): out.add((c,seg(g)))
    for g in re.findall(r'\bcrate::\{([^;]*?)\};',t,re.S):
        for w in re.findall(r'(?:^|,)\s*(\w+)',re.sub(r'\{[^{}]*\}','',re.sub(r'\{[^{}]*\}','',g))): out.add((c,seg(w)))
    if m=='lib' :
        for g in re.findall(r'^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;',t,re.M): out.add((c,g))
    for a,b in re.findall(r'\b(\w+)::(\w+)',t):
        if a in crates and a!=c: out.add((a,seg(b))); out.add((a,'lib'))
    out.discard((c,m)); return {((c,m),o) for o in out}
first=tree(commits[0]); last=tree(commits[-1])
for t in (first,last): crates|={where(p)[0] for p in t}
node={}; N=lambda x:node.setdefault(x,len(node)); memo={}; ev=[]; src={}
def st(p,h):
    if (p,h) not in memo: memo[p,h]=frozenset((N(a),N(b)) for a,b in says(p,blob(h)))
    return memo[p,h]
S=lambda p:src.setdefault(p,len(src))
state={p:st(p,h) for p,h in first.items()}
def dump(tag,ch): ev.append(tag+' '+' '.join(f"{'+' if a else '-'}{s}:{u}:{v}" for a,s,u,v in ch))
dump('I',[(1,S(p),u,v) for p,e in state.items() for u,v in sorted(e)])
def diff(a,b,cur):
    ch=[]; new={}
    for x in git('diff-tree','-r','--no-renames',a,b).split('\n'):
        if not x: continue
        meta,p=x.split('\t',1)
        if not ok(p): continue
        h=meta.split()[3]; old=cur.get(p,frozenset()); n=frozenset() if set(h)=={'0'} else st(p,h); new[p]=n
        ch+=[(0,S(p),u,v) for u,v in sorted(old-n)]+[(1,S(p),u,v) for u,v in sorted(n-old)]
    return ch,new
known=set(commits); hist={commits[0]:0}; states=[dict(state)]
br=[]
for i,(a,b) in enumerate(zip(commits,commits[1:]),1):
    ch,new=diff(a,b,state); state={**state,**new}; states.append(state); hist[b]=i
    ps=git('rev-list','--parents','-n1',b).split()
    if len(ps)==3:   # a merged branch: its tip against the first-parent commit it last contained
        base=git('merge-base',ps[1],ps[2]).strip()
        if base in hist: d,_=diff(base,ps[2],states[hist[base]]); br.append((hist[base],i,d))
    dump('C',ch)
for b,i,d in br: dump(f'B {b} {i}',d)
roots=sorted(v for (c,m),v in node.items() if m=='lib'); print('N',len(node),'S',len(src)); print('R',*roots)
print('\n'.join(ev)); print(len(node),'nodes',len(src),'files',len(br),'branches',file=sys.stderr)

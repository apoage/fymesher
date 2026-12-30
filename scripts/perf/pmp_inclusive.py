"""FYM-P2: inclusive share of each fymesher function over the busy (non-idle) thread samples of scripts/perf/pmp_gdb.py.

    python3 scripts/perf/pmp_inclusive.py samples.txt [top_n]
"""
import sys, collections, re
rows=[l.rstrip("\n").split("\t",2) for l in open(sys.argv[1]) if l.count("\t")>=2]
busy=[st for k,t,st in rows if not (st.split(";")[-1] in ("syscall",) or "rayon_core::sleep" in st)]
c=collections.Counter()
for st in busy:
    seen=set()
    for f in st.split(";"):
        if "fymesher" in f:
            g=re.sub(r"<.*","",f); g=re.sub(r"\{closure#\d+\}","{cl}",g); g="::".join(g.split("::")[-2:])
            if g not in seen: seen.add(g); c[g]+=1
n=len(busy)
for g,v in c.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 30): print(f"{100*v/n:5.1f}% {g}")

#!/usr/bin/env python3
"""Fold pmp samples: wall share by 'stage' (main-thread view, counting a stop as busy if ANY thread is busy -> stage of
the busiest), CPU share by leaf-ish fymesher function across busy threads. Idle = rayon sleep / futex / syscall leaf."""
import sys, collections, re
IDLE = ("rayon_core::sleep", "rayon_core::registry::WorkerThread::wait_until", "std::thread::park")
def idle(st):
    leaf = st.split(";")[-1]
    return any(x in st for x in IDLE) or leaf in ("syscall", "__futex_abstimed_wait_common", "futex_wait", "epoll_wait", "nanosleep", "clock_nanosleep", "poll", "__GI___poll")
def short(f): 
    f = re.sub(r"<.*", "", f); f = re.sub(r"\{closure#\d+\}", "{cl}", f); f = re.sub(r"\{impl#\d+\}", "{impl}", f); return f
def own(st, depth):
    fr = [short(f) for f in st.split(";") if f.startswith(("fymesher", "<fymesher"))]
    fr = [f for f in fr if not f.startswith("fymesher::main") and "fymesher_cli" not in f]
    return "::".join(fr[depth].split("::")[-2:]) if len(fr) > depth else (fr[-1] if fr else "(non-fymesher)")
def deep(st):
    fr = [short(f) for f in st.split(";") if "fymesher" in f]
    return "::".join(fr[-1].split("::")[-2:]) if fr else short(st.split(";")[-1])
rows = [l.rstrip("\n").split("\t", 2) for l in open(sys.argv[1]) if l.count("\t") >= 2]
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 0
stops = collections.defaultdict(list)
for k, t, st in rows: stops[k].append((t, st))
nstop = len(stops); wall = collections.Counter(); cpu = collections.Counter(); busy_threads = []
for k, ths in stops.items():
    b = [st for t, st in ths if not idle(st)]
    busy_threads.append(len(b))
    main = [st for t, st in ths if t == "1"]
    if main and not idle(main[0]): wall[own(main[0], depth)] += 1
    elif b: wall[own(b[0], depth)] += 1
    else: wall["(idle / io wait)"] += 1
    for st in b: cpu[deep(st)] += 1
print(f"stops {nstop}; mean busy threads {sum(busy_threads)/max(nstop,1):.2f}")
print("WALL by stage (depth %d):" % depth)
for s, c in wall.most_common(8): print(f"  {100*c/nstop:5.1f}%  {s}")
tot = sum(cpu.values()) or 1
print("CPU by deepest fymesher fn:")
for s, c in cpu.most_common(8): print(f"  {100*c/tot:5.1f}%  {s}")

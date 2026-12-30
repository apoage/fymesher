# FYM-P2 poor-man's sampling profiler inside gdb (perf is blocked on the dev box: perf_event_paranoid=4).
# Usage: PMP_OUT=samples.txt PMP_INTERVAL=0.25 gdb -q -batch -x scripts/perf/pmp_gdb.py --args <fymesher> <args...>
# then: python3 scripts/perf/pmp_inclusive.py samples.txt   (inclusive share per function over busy thread samples)
#       python3 scripts/perf/pmp_fold.py samples.txt 1     (wall share by stage, CPU share by deepest fymesher fn)
# Output lines: <stop index>\t<gdb thread id>\t<frame;frame;...> (outermost first).
# gdb launches the inferior (so ptrace_scope=1 allows it); a bounded shell loop sends SIGUSR2 (PMP_MAX ticks; gdb's Python holds the GIL during commands, so a Python thread cannot) every PMP_INTERVAL s;
# gdb stops (all-stop), we record every thread's backtrace (function names), then continue without passing the signal.
import gdb, os, re, subprocess
OUT = os.environ["PMP_OUT"]; IV = float(os.environ.get("PMP_INTERVAL", "0.25")); MAXS = int(os.environ.get("PMP_MAX", "2000"))
gdb.execute("set pagination off"); gdb.execute("set print thread-events off"); gdb.execute("set print inferior-events off")
gdb.execute("handle SIGUSR2 stop print nopass"); gdb.execute("handle SIGPIPE nostop noprint pass")
gdb.execute("set confirm off"); gdb.execute("set width 0")
gdb.execute("starti", to_string=True)
pid = gdb.selected_inferior().pid
alive = [True]
ticker = subprocess.Popen(["bash", "-c", f"for i in $(seq 1 {MAXS}); do sleep {IV}; kill -USR2 {pid} 2>/dev/null || exit 0; done"])
fr = re.compile(r"^#\d+\s+(?:0x[0-9a-f]+ in )?(.+?) \(")
samples = []; stopn = [0]
while True:
    try:
        gdb.execute("continue", to_string=True)
    except gdb.error:
        break
    if not gdb.selected_inferior().pid: break
    try:
        s = gdb.execute("thread apply all bt 40", to_string=True)
    except gdb.error:
        break
    k = stopn[0]; stopn[0] += 1
    for block in s.split("\nThread ")[0:]:
        tid = block.strip().split(" ", 1)[0].replace("Thread", "").strip()
        frames = [m.group(1) for m in (fr.match(l.strip()) for l in block.splitlines()) if m]
        if frames: samples.append(f"{k}\t{tid}\t" + ";".join(reversed(frames)))
alive[0] = False
ticker.kill()
with open(OUT, "w") as f:
    for s in samples: f.write(s + "\n")

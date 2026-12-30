"""Summary of dev runs (M4 rework-1): per arm and LOD: tris/budget, nm/bnd, Hausdorff, exact loops, flow mean, mirror.
usage: python3 -I tools/m4r1_summary_v01.py <run dir>..."""
import json, sys, os, glob
for d in sys.argv[1:]:
    for a in sorted(glob.glob(os.path.join(d, '*/quad_report.json'))):
        arm = os.path.dirname(a)
        r = json.load(open(a))['report']
        for l in r['lods']:
            k = l['lod']; c = l['check']
            dj = os.path.join(arm, f'dist_L{k}.json')
            hd = '-'
            if os.path.exists(dj):
                try: hd = '%.2f' % (json.load(open(dj))['distance']['hausdorff'] * 1000)
                except Exception: pass
            gc = os.path.join(arm, f'lod{k}_guides_check_v01.json')
            ex = fl = mi = cf = '-'
            if os.path.exists(gc):
                g = json.load(open(gc)); g = g.get('check', g)
                ex = '%d/%d' % (sum(x['exists'] for x in g['exact_loops']), len(g['exact_loops']))
                miss = [x['id'] for x in g['exact_loops'] if not x['exists']]
                if miss: ex += ' (' + ','.join(miss) + ')'
                fl = '%.2f' % g['flow_mean_deg'] if g.get('flow_mean_deg') is not None else '-'
                ff = (r.get('guides') or {}).get('field_flow_mean_deg'); cf = '%.2f' % ff if ff is not None else '-'
                mi = 'yes' if (g.get('mirror') or {}).get('identical') else ('NO' if g.get('mirror') else '-')
            print(f"{os.path.basename(d)} {os.path.basename(arm):22s} L{k} {l['tris']:5d}/{l['budget']:<5d} nm {c['nonmanifold_edges']} bnd {c['boundary_edges']} H {hd:>7s} mm loops {ex:28s} flow {fl:>6s} field {cf:>6s} mirror {mi}")

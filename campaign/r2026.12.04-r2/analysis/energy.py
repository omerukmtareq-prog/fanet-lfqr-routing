import csv, collections, statistics as st
rows = list(csv.DictReader(open('../r2026.09.21-pilot03/combined_replicates.csv')))
agg = collections.defaultdict(list)
for x in rows:
    if x['phase'] not in ('final', 'fair'): continue
    g, d = float(x['generated']), float(x['delivered'])
    et, ea = float(x['e_total_per_deliv']), float(x['e_active_per_deliv'])
    agg[(x['scenario'], x['label'])].append(dict(pdr=d/g, et_d=et, ea_d=ea, et_o=et*d/g, ea_o=ea*d/g, idle_share=1-ea/et))
order = ['lfqr','heur_plus','cost_heuristic','qmr','qmr_plus','gpsr','gpsr_plus','geo_greedy','geo_plus']
out = csv.writer(open('energy_table.csv','w')); out.writerow(['scenario','label','n','pdr','E_tot_per_deliv','E_tot_per_offered','E_act_per_deliv','E_act_per_offered','idle_share'])
for sc in ('S1','S1_L02','S2','S3'):
    for lab in order:
        v = agg[(sc, lab)]
        m = {k: st.mean(r[k] for r in v) for k in v[0]}
        out.writerow([sc, lab, len(v), round(100*m['pdr'],1), round(m['et_d'],3), round(m['et_o'],3), round(m['ea_d'],3), round(m['ea_o'],3), round(m['idle_share'],3)])
        print(sc, f"{lab:15s} n={len(v)} pdr={100*m['pdr']:.1f} Etot/d={m['et_d']:.2f} Etot/o={m['et_o']:.2f} Eact/d={m['ea_d']:.3f} Eact/o={m['ea_o']:.3f} idle={m['idle_share']:.2f}")

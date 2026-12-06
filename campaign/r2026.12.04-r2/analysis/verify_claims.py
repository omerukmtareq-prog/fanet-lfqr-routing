import json, csv, statistics as st
import os
N = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'r2_numbers_raw.json')))
Q, E, S, SC_, A, T = N['qmrfilter'], N['energy'], N['sens'], N['scaling'], N['ablation'], N['tests']
ok = lambda c, msg: print(('OK  ' if c else 'FAIL') + ' ' + msg)
r1 = lambda x: round(x + 1e-9, 1)
# QMR filter section
ok([r1(Q[f'QMR, no filter|{s}']['pdr']) for s in ('S1','S1_L02','S2','S3')] == [56.6, 39.3, 43.7, 29.5], 'QMR nf PDRs')
ok([r1(Q[f'QMR+, no filter|{s}']['pdr']) for s in ('S1','S1_L02','S2','S3')] == [57.7, 39.7, 45.4, 29.4], 'QMR+ nf PDRs')
drops = [Q[f'{v}|{s}']['pdr'] - Q[f'{v}, no filter|{s}']['pdr'] for v in ('QMR','QMR+') for s in ('S1','S1_L02','S2','S3')]
ok(round(min(drops)) == 29 and round(max(drops)) == 54, f'drop range {min(drops):.2f}-{max(drops):.2f}')
ok((r1(Q['QMR|S1']['hops']), r1(Q['QMR, no filter|S1']['hops']), r1(Q['QMR|S2']['hops']), r1(Q['QMR, no filter|S2']['hops'])) == (6.0, 11.7, 5.8, 10.7), 'hops')
ok(all(Q[f'{v}, no filter|{s}']['nr'] > Q[f'{v}|{s}']['nr'] for v in ('QMR','QMR+') for s in ('S1','S1_L02','S2','S3')), 'no-route increased everywhere')
ok((r1(Q['QMR, no filter|S1_L02']['ex']), r1(Q['QMR, no filter|S3']['ex'])) == (36.5, 54.9), 'expired S1-L02/S3')
ok(all(T[f'QMR{p} (nf)|{s}']['p'] < 0.05 and T[f'QMR{p} (nf)|{s}']['mean'] > 0 for p in ('', '+') for s in ('S1','S1_L02','S2','S3')), 'LFQR > nf variants, significant')
# energy
L = lambda s, k: E[f'LFQR|{s}'][k]; Qm = lambda s, k: E[f'QMR|{s}'][k]; G = lambda s, k: E[f'GPSR|{s}'][k]
ok(round(min(L(s,'idle') for s in ('S1','S1_L02','S2','S3'))*100) == 41 and round(max(L(s,'idle') for s in ('S1','S1_L02','S2','S3'))*100) == 83, 'idle share 41-83')
ok(all(L(s,'to') < G(s,'to') for s in ('S1','S1_L02','S2','S3')), 'LFQR total/offered < GPSR all')
ok((round(L('S1_L02','to'),2), round(G('S1_L02','to'),2)) == (0.70, 0.84), '0.70 vs 0.84')
rat = [L(s,'to')/Qm(s,'to') for s in ('S1','S1_L02','S2','S3')]; print('   ratios', [round(x,3) for x in rat])
ok(all(0.965 < x < 0.976 for x in rat[:3]) and abs(rat[3]-1.035) < 0.003, 'about 3% less / 3.5% more')
ok(max(abs(x-1) for x in rat) < 0.04, 'within 4%')
ok((round(L('S3','to'),2), round(Qm('S3','to'),2)) == (0.55, 0.53), 'S3 0.55 vs 0.53')
ok(all(L(s,'ad') < G(s,'ad') and L(s,'ao') < G(s,'ao') for s in ('S1','S1_L02','S2','S3')), 'active < GPSR all (per deliv and offered)')
ok(all(L(s,'ad') < Qm(s,'ad') and L(s,'ao') < Qm(s,'ao') for s in ('S1','S1_L02','S2')), 'active < QMR in S1,S1L02,S2')
ok((round(Qm('S3','ad'),3), round(L('S3','ad'),3), round(Qm('S3','ao'),3), round(L('S3','ao'),3)) == (0.381, 0.399, 0.286, 0.324), 'S3 active numbers')
# sensitivity
best = N['sens_best']; ok(sum('lfqr' in v for v in best.values()) == 16 and sum('heur_plus' in v for v in best.values()) == 9, '16 / 9 best')
lose = {c: S[c]['heur_plus'] - S[c]['lfqr'] for c in S if 'lfqr' not in best[c]}
ok(set(lose) == {'load_0.04','buffer_100','fail_0.1'} and max(lose.values()) <= 0.3 + 1e-9, f'three conditions heur+ ahead by <=0.3: {lose}')
d = {c: S[c]['lfqr'] - S[c]['heur_plus'] for c in S}
big = {c: round(v,1) for c, v in d.items() if abs(v) > 0.45}
ok(big == {'nodes_200': 3.2, 'area_2500': 1.6, 'nodes_50': 1.1, 'range_200m': 0.9}, f'four conditions {big}')
ok(sum(abs(v) <= 0.45 for v in d.values()) == 15 and max(abs(v) for c, v in d.items() if c not in big) <= 0.4049, 'others within 0.4')
ok([(r1(S[c]['lfqr']), r1(S[c]['heur_plus'])) for c in ('nodes_200','area_2500','nodes_50','range_200m')] == [(51.7,48.5),(59.5,57.9),(95.3,94.2),(37.1,36.2)], 'pairs quoted')
ok(N['sens_vs_hplus_reps'] == {'gt': 49, 'eq': 26, 'lt': 20}, 'replicates 49/26/20')
dh = [S[c]['lfqr'] - S[c]['cost_heuristic'] for c in S]; ok(r1(min(dh)) == 0.0 and r1(max(dh)) == 9.6, 'FIFO heuristic 0.0-9.6')
# scaling
P = SC_['pdr']
ok([r1(x) for x in P['heur_plus']] == [99.8, 99.4, 75.3, 46.7] and [r1(x) for x in P['cost_heuristic']][1:] == [98.9, 69.5, 43.1], 'scaling heur+ / heur')
ok(all(round(P['heur_plus'][i],1) >= max(round(P[k][i],1) for k in P) for i in range(4)), 'heur+ highest at every size')
ok(round(SC_['dec']['qmr'][0]) == 148 and round(SC_['mem']['qmr'][0], 2) == 0.55, 'QMR 148 us / 0.55 MB at N=100')
# ablation
ok(N['abl_S1_maxabs'] < 0.1, 'S1 ablation within 0.1')
s2 = [abs(A[k][0]) for k in A if k.endswith('|S2')]; ok(max(s2) <= 2.0 + 1e-9 or round(max(s2),1) == 2.0, f'S2 within 2.0 ({max(s2):.3f})')
ne = {s: A[f'abl_no_energy_feature|{s}'] for s in ('S1_L02','S2','S3')}
ok((r1(ne['S1_L02'][0]), r1(ne['S2'][0]), r1(ne['S3'][0])) == (-0.2, -0.1, -1.7) and [r1(x) for x in ne['S3'][1]] == [-4.2, 0.7], f'no-energy {ne}')
# learning section numbers
for k, want in (('Heuristic+|S1', 0.0), ('Heuristic+|S1_L02', 0.1), ('Heuristic+|S2', 0.2), ('Heuristic+|S3', -2.0)):
    ok(r1(T[k]['mean']) == want and (k.endswith('S3') or T[k]['p'] > 0.05), k)
ok(T['Heuristic+|S3']['p'] > 0.05, 'heur+ S3 n.s.')
qp = [T[f'QMR+|{s}']['mean'] for s in ('S1','S1_L02','S2')]; ok([r1(x) for x in qp] == [4.0, 6.5, 6.3], 'QMR+ 4.0-6.5')

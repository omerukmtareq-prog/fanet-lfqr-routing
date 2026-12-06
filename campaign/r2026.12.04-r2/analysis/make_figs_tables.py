"""Tables 4-9 and Figs. 2, 5, 6, 7 of the paper, computed from the replicate-level records.
Inputs: ../r2026.09.21-pilot03/combined_replicates.csv and r2_replicates.csv.
Run from campaign/r2026.12.04-r2/; outputs go to analysis/out/{figures,tables} and analysis/out/r2_numbers_raw.json."""
import csv, json, os, statistics as st, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from stats_util import exact_wilcoxon_p, holm, boot_ci

for f in font_manager.findSystemFonts('/usr/share/texmf/fonts/opentype/public/tex-gyre'):
    if 'texgyretermes' in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'TeX Gyre Termes', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
FIG, TAB = os.path.join(OUT, 'figures') + '/', os.path.join(OUT, 'tables') + '/'
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
COL = {'lfqr': '#1F3B5A', 'heur_plus': '#5B7FA3', 'cost_heuristic': '#9BB3C9', 'qmr': '#A0522D', 'gpsr': '#6B8E23', 'geo_greedy': '#B8A26A'}
MK = {'lfqr': 'o', 'heur_plus': 's', 'cost_heuristic': 'D', 'qmr': '^', 'gpsr': 'v', 'geo_greedy': '<'}
NAME = {'lfqr': 'LFQR', 'heur_plus': 'Heuristic+', 'cost_heuristic': 'Heuristic', 'qmr': 'QMR', 'gpsr': 'GPSR', 'geo_greedy': 'Geo-greedy'}
P = {}
for f, tag in (('../r2026.09.21-pilot03/combined_replicates.csv', None), ('r2_replicates.csv', 'r2')):
    for x in csv.DictReader(open(f)):
        P[(tag or x['phase'], x['condition'], x['label'], int(x['replicate']))] = x
def v(ph, c, l, r, k='pdr', s=100.0): return s * float(P[(ph, c, l, r)][k])
SC = ('S1', 'S1_L02', 'S2', 'S3'); SCN = {'S1': 'S1', 'S1_L02': 'S1-L02', 'S2': 'S2', 'S3': 'S3'}
def save(fig, name):
    fig.savefig(FIG + name + '.pdf'); fig.savefig(FIG + name + '.png', dpi=300); plt.close(fig)
def m(x): return '$-$' + f'{-x:.1f}' if x < -0.05 else f'{abs(x) if abs(x) < 0.05 else x:.1f}'
NUM = {}

# ------------------------------------------------ Table 4 + Fig 2: paired tests, LFQR minus comparator
FAMS = [('Primary family: published protocols (Holm over 8 tests)', [('GPSR', 'final', 'gpsr'), ('QMR', 'final', 'qmr')]),
        ('Protocol-matched comparators (Holm over 8 tests)', [('GPSR+', 'fair', 'gpsr_plus'), ('QMR+', 'fair', 'qmr_plus')]),
        ('Contribution of learning: tuned FIFO heuristic (Holm over 4 tests)', [('Heuristic', 'final', 'cost_heuristic')]),
        ('Contribution of learning: heuristic+ with the same options (Holm over 4 tests)', [('Heuristic+', 'final', 'heur_plus')]),
        ('Geographic reference (Holm over 4 tests)', [('Geo-greedy', 'final', 'geo_greedy')]),
        ('QMR without its velocity filter (Holm over 8 tests)', [('QMR (nf)', 'r2', 'qmr_novf'), ('QMR+ (nf)', 'r2', 'qmr_plus_novf')])]
T = {}
for title, comps in FAMS:
    cells = [(n, sc, [v('final', sc, 'lfqr', r) - v(ph, sc, l, r) for r in range(10)]) for n, ph, l in comps for sc in SC]
    adj = holm([exact_wilcoxon_p(d) for *_, d in cells])
    for (n, sc, d), p in zip(cells, adj):
        T[(n, sc)] = dict(mean=float(np.mean(d)), ci=boot_ci(d), p=p, w=sum(x > 0 for x in d))
NUM['tests'] = {f'{n}|{sc}': t for (n, sc), t in T.items()}
def pfmt(p): return '1.000' if p >= 0.9995 else f'{p:.3f}'.lstrip('0')
L = [r'\begin{table}[!htbp]',
     r'\caption{Paired PDR differences, LFQR minus comparator, in percentage points (10 replicate pairs per cell), with 95\,\% bootstrap confidence intervals in brackets (10\,000 resamples of the replicate differences). $p_H$ is the Holm-adjusted exact two-sided Wilcoxon signed-rank $p$-value within the family; $w$ is the number of replicates in which LFQR delivered strictly more packets. (nf): without the velocity filter.}\label{tab:tests}',
     r'\scriptsize\setlength{\tabcolsep}{3pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc@{}}', r'\toprule',
     r'Comparator & S1 & S1-L02 & S2 & S3 \\', r'\midrule']
for k, (title, comps) in enumerate(FAMS):
    if k: L.append(r'\midrule')
    L.append(r'\multicolumn{5}{@{}l}{\textit{' + title + r'}}\\[2pt]')
    for n, *_ in comps:
        cells = []
        for sc in SC:
            t = T[(n, sc)]
            cells.append(r'\shortstack{' + m(t['mean']) + r'\\{}[' + m(t['ci'][0]) + ', ' + m(t['ci'][1]) + r']\\$p_H=' + pfmt(t['p']) + f'$, $w={t["w"]}$' + '}')
        L.append(n + ' & ' + ' & '.join(cells) + r' \\[3pt]')
L += [r'\botrule', r'\end{tabular*}', r'\end{table}']
open(TAB + 'tab_tests.tex', 'w').write('\n'.join(L) + '\n')

fig, axs = plt.subplots(1, 4, figsize=(400.4 / 72, 150 / 72), sharey=True)
order = [n for _, comps in FAMS[:5] for n, *_ in comps]
for ax, sc in zip(axs, SC):
    for y, n in enumerate(order):
        t = T[(n, sc)]; sig = t['p'] < 0.05; c = '#1F3B5A' if sig else '#A6A6A6'
        ax.errorbar(t['mean'], y, xerr=[[t['mean'] - t['ci'][0]], [t['ci'][1] - t['mean']]], fmt='o', ms=3.2, color=c, ecolor=c, elinewidth=0.9, capsize=1.8)
    ax.axvline(0, color='0.4', lw=0.6, ls=':'); ax.set_title(f'({"abcd"[SC.index(sc)]}) {SCN[sc]}')
    ax.grid(axis='x', lw=0.3, color='0.85'); ax.set_ylim(len(order) - 0.5, -0.5)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order)
fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
fig.text(0.5, 0.01, 'LFQR $-$ comparator PDR (percentage points)', ha='center', va='bottom', fontsize=8)
save(fig, 'fig2_paired_differences')

# ------------------------------------------------ Table 5 + Fig 5: sensitivity
SENS = [('nodes_50', r'Nodes $N=50$', 'N = 50'), ('nodes_200', r'Nodes $N=200$', 'N = 200'), ('area_500', 'Area side 500 m', 'Area 500 m'),
        ('area_1000', 'Area side 1000 m', 'Area 1000 m'), ('area_2500', 'Area side 2500 m', 'Area 2500 m'), ('speed_x0.5', r'Speed $\times0.5$', 'Speed ×0.5'),
        ('speed_x2', r'Speed $\times2$', 'Speed ×2'), ('load_0.005', 'Load 0.005', 'Load 0.005'), ('load_0.04', 'Load 0.04', 'Load 0.04'),
        ('range_200m', 'Range 200 m', 'Range 200 m'), ('range_450m', 'Range 450 m', 'Range 450 m'), ('buffer_10', 'Buffer 10', 'Buffer 10'),
        ('buffer_100', 'Buffer 100', 'Buffer 100'), ('fail_0.1', r'Failure 10\,\% (step 150)', 'Failure 10 %'), ('fail_0.2', r'Failure 20\,\% (step 150)', 'Failure 20 %'),
        ('fail_0.4', r'Failure 40\,\% (step 150)', 'Failure 40 %'), ('fail_spatial', r'Failure 20\,\%, spatial', 'Spatial failure'),
        ('fail_early', r'Failure 20\,\%, step 75', 'Early failure'), ('fail_late', r'Failure 20\,\%, step 225', 'Late failure')]
SM = ['lfqr', 'heur_plus', 'cost_heuristic', 'qmr', 'gpsr', 'geo_greedy']
def sv(c, l, r): return v('r2' if l == 'heur_plus' else 'sensitivity', c, l, r)
S = {c: {l: st.mean(sv(c, l, r) for r in range(5)) for l in SM} for c, *_ in SENS}
NUM['sens'] = S
L = [r'\begin{table}[!htbp]',
     r'\caption{Sensitivity around S1-L02 (load 0.02, five replicates of three final traces). LFQR and QMR are retrained in each condition; the tuned heuristic and heuristic+ keep their reference weights. Entries are mean PDR (\%); the highest value in each row (at the printed precision) is in bold.}\label{tab:sens}',
     r'\footnotesize\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
     r'Condition & LFQR & Heuristic+ & Heuristic & QMR & GPSR & Geo-greedy \\', r'\midrule']
best = {}
for c, tex, _ in SENS:
    vals = [round(S[c][l], 1) for l in SM]; mx = max(vals); best[c] = [l for l, x in zip(SM, vals) if x == mx]
    L.append(tex + ' & ' + ' & '.join((r'\textbf{%.1f}' % x) if x == mx else '%.1f' % x for x in vals) + r' \\')
L += [r'\botrule', r'\end{tabular}', r'\end{table}']
open(TAB + 'tab_sens.tex', 'w').write('\n'.join(L) + '\n')
NUM['sens_best'] = best
fig, ax = plt.subplots(figsize=(400.8 / 72, 190 / 72))
off = {'lfqr': -0.3, 'heur_plus': -0.18, 'cost_heuristic': -0.06, 'qmr': 0.06, 'gpsr': 0.18, 'geo_greedy': 0.3}
for l in SM:
    ax.scatter([i + off[l] for i in range(len(SENS))], [S[c][l] for c, *_ in SENS], marker=MK[l], s=16, color=COL[l], edgecolor='0.15', linewidth=0.35, label=NAME[l], zorder=3)
for b in (1.5, 4.5, 6.5, 8.5, 10.5, 12.5):
    ax.axvline(b, color='0.6', lw=0.5)
ax.set_xticks(range(len(SENS))); ax.set_xticklabels([s[2] for s in SENS], rotation=50, ha='right')
ax.set_ylabel('Packet delivery ratio (%)'); ax.grid(axis='y', lw=0.3, color='0.85'); ax.set_xlim(-0.6, len(SENS) - 0.4)
ax.legend(ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handletextpad=0.2, columnspacing=1.0)
save(fig, 'fig5_sensitivity')

# ------------------------------------------------ Table 6 + Fig 6: scaling
NS = (100, 250, 500, 1000)
def scv(n, l, k='pdr', s=100.0, R=3):
    ph = 'r2' if l == 'heur_plus' else 'scaling'
    return st.mean(v(ph, f'N{n}', l, r, k, s) for r in range(R))
SCL = {l: [scv(n, l) for n in NS] for l in ('lfqr_transfer', 'heur_plus', 'cost_heuristic', 'qmr', 'gpsr', 'geo_greedy')}
DEC = {l: [scv(n, l, 'decision_us', 1.0) for n in NS] for l in ('lfqr_transfer', 'heur_plus', 'qmr', 'gpsr')}
MEM = {'lfqr_transfer': [scv(n, 'lfqr_transfer', 'memory_bytes', 1.0) for n in NS], 'qmr': [scv(n, 'qmr', 'memory_bytes', 1e-6) for n in NS]}
NUM['scaling'] = dict(pdr=SCL, dec=DEC, mem=MEM)
def row(name, xs, fmt='%.1f', bold=None):
    return r'\quad ' + name + ' & ' + ' & '.join((r'\textbf{' + fmt % x + '}') if (bold and bold[i]) else fmt % x for i, x in enumerate(xs)) + r' \\'
colmax = [max(round(SCL[l][i], 1) for l in SCL) for i in range(4)]
def bmask(l): return [round(SCL[l][i], 1) == colmax[i] for i in range(4)]
L = [r'\begin{table}[!htbp]',
     r'\caption{Scaling at constant node density (three replicates of two final traces, 100-step window). LFQR uses the weights learned at $N=100$ without retraining; QMR is retrained at each $N$ on five training traces; the two heuristics keep their reference weights. The highest PDR at each size is in bold. Decision time is the mean Python time per forwarding decision on the cloud host; memory is the learner state per network.}\label{tab:scaling}',
     r'\footnotesize', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r' & $N=100$ & $N=250$ & $N=500$ & $N=1000$ \\', r'\midrule',
     r'\multicolumn{5}{@{}l}{PDR (\%)}\\',
     row('LFQR (transferred)', SCL['lfqr_transfer'], bold=bmask('lfqr_transfer')), row('Heuristic+', SCL['heur_plus'], bold=bmask('heur_plus')),
     row('Heuristic', SCL['cost_heuristic'], bold=bmask('cost_heuristic')), row('QMR', SCL['qmr'], bold=bmask('qmr')),
     row('GPSR', SCL['gpsr'], bold=bmask('gpsr')), row('Geo-greedy', SCL['geo_greedy'], bold=bmask('geo_greedy')),
     r'\multicolumn{5}{@{}l}{Decision time ($\mu$s)}\\',
     row('LFQR', DEC['lfqr_transfer'], '%.0f'), row('Heuristic+', DEC['heur_plus'], '%.0f'), row('QMR', DEC['qmr'], '%.0f'), row('GPSR', DEC['gpsr'], '%.0f'),
     r'\multicolumn{5}{@{}l}{Learner memory}\\', row('LFQR (bytes)', MEM['lfqr_transfer'], '%.0f'), row('QMR (MB)', MEM['qmr'], '%.2f'),
     r'\botrule', r'\end{tabular}', r'\end{table}']
open(TAB + 'tab_scaling.tex', 'w').write('\n'.join(L) + '\n')
fig, ax = plt.subplots(figsize=(242.4 / 72, 150 / 72))
for l, key in (('lfqr', 'lfqr_transfer'), ('heur_plus', 'heur_plus'), ('cost_heuristic', 'cost_heuristic'), ('qmr', 'qmr'), ('gpsr', 'gpsr'), ('geo_greedy', 'geo_greedy')):
    ax.plot(NS, SCL[key], marker=MK[l], ms=4, color=COL[l], mec='0.15', mew=0.35, lw=1.0, label='LFQR (trained at N = 100)' if l == 'lfqr' else NAME[l])
ax.set_xscale('log'); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
ax.set_xlabel('Number of UAVs (constant density)'); ax.set_ylabel('Packet delivery ratio (%)'); ax.grid(lw=0.3, color='0.85')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=0.8)
save(fig, 'fig6_scaling')

# ------------------------------------------------ Table 7 + Fig 7 (file fig8_ablation): ablation
AB = [('abl_fifo_queue', 'FIFO, no infeasible drop'), ('abl_geometry_features', 'Geometry features only'), ('abl_no_bootstrap', r'No bootstrap ($V_j=0$)'),
      ('abl_no_drop_notification', 'No drop notification'), ('abl_no_interactions', 'Interactions toggled'), ('abl_no_link_features', 'No link features'),
      ('abl_no_prune', 'No stale-destination pruning'), ('abl_no_queue_feature', 'No queue feature'), ('abl_no_energy_feature', 'No residual-energy feature'),
      ('abl_oracle_location', 'Oracle location'), ('abl_per_node_weights', 'Per-node weights'), ('abl_toggle_online', 'Online adaptation toggled'), ('abl_zero_init', 'Zero initialisation')]
A = {}
for l, _ in AB:
    ph = 'r2' if l == 'abl_no_energy_feature' else 'ablation'
    for sc in SC:
        d = [v(ph, sc, l, r) - v('final', sc, 'lfqr', r) for r in range(5)]
        A[(l, sc)] = (float(np.mean(d)), boot_ci(d))
NUM['ablation'] = {f'{l}|{sc}': x for (l, sc), x in A.items()}
L = [r'\begin{table}[!htbp]',
     r'\caption{Ablation of the selected LFQR (five replicate pairs on the final traces). Entries are the mean PDR change in percentage points when one component is removed or toggled, with 95\,\% bootstrap intervals. Negative values mean that the component helps. In S1 every change was within 0.1 percentage points.}\label{tab:ablation}',
     r'\scriptsize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}lccc@{}}', r'\toprule', r'Variant & S1-L02 & S2 & S3 \\', r'\midrule']
for l, name in AB:
    L.append(name + ' & ' + ' & '.join(f'{m(A[(l, sc)][0])} [{m(A[(l, sc)][1][0])}, {m(A[(l, sc)][1][1])}]' for sc in SC[1:]) + r' \\')
L += [r'\botrule', r'\end{tabular}', r'\end{table}']
open(TAB + 'tab_ablation.tex', 'w').write('\n'.join(L) + '\n')
NUM['abl_S1_maxabs'] = max(abs(A[(l, 'S1')][0]) for l, _ in AB)
fig, axs = plt.subplots(1, 3, figsize=(369.7 / 72, 215 / 72), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 0.8, 1.3]))
for ax, sc in zip(axs, SC[1:]):
    means = [A[(l, sc)][0] for l, _ in AB]; lo = [A[(l, sc)][0] - A[(l, sc)][1][0] for l, _ in AB]; hi = [A[(l, sc)][1][1] - A[(l, sc)][0] for l, _ in AB]
    ax.barh(range(len(AB)), means, color='#5B7FA3', edgecolor='0.2', linewidth=0.4, height=0.65)
    ax.errorbar(means, range(len(AB)), xerr=[lo, hi], fmt='none', ecolor='0.1', elinewidth=0.7, capsize=1.5)
    ax.axvline(0, color='0.3', lw=0.6); ax.set_title(f'({"abc"[SC.index(sc) - 1]}) {SCN[sc]}'); ax.grid(axis='x', lw=0.3, color='0.85')
axs[0].set_yticks(range(len(AB))); axs[0].set_yticklabels([n.replace(r'($V_j=0$)', r'($V_j$ = 0)') for _, n in AB]); axs[0].invert_yaxis()
fig.tight_layout(w_pad=0.6, rect=(0, 0.05, 1, 1))
fig.text(0.6, 0.01, 'Variant $-$ LFQR PDR (percentage points)', ha='center', va='bottom', fontsize=8)
save(fig, 'fig8_ablation')

# ------------------------------------------------ new Table: energy accounting (R3.6)
EM = [('LFQR', 'final', 'lfqr'), ('Heuristic+', 'final', 'heur_plus'), ('QMR', 'final', 'qmr'), ('QMR+', 'fair', 'qmr_plus'), ('GPSR', 'final', 'gpsr'), ('GPSR+', 'fair', 'gpsr_plus')]
E = {}
for n, ph, l in EM:
    for sc in SC:
        rows = [P[(ph, sc, l, r)] for r in range(10)]
        et = [float(x['e_total_per_deliv']) for x in rows]; ea = [float(x['e_active_per_deliv']) for x in rows]
        fr = [float(x['delivered']) / float(x['generated']) for x in rows]
        E[(n, sc)] = dict(td=st.mean(et), to=st.mean(a * b for a, b in zip(et, fr)), ad=st.mean(ea), ao=st.mean(a * b for a, b in zip(ea, fr)), idle=st.mean(1 - a / b for a, b in zip(ea, et)))
NUM['energy'] = {f'{n}|{sc}': x for (n, sc), x in E.items()}
L = [r'\begin{table}[!htbp]',
     r'\caption{Radio energy on the final traces (mean of 10 replicates). Total energy includes the idle, receive and transmit energy of all alive nodes, including the energy spent on packets that were lost and on control frames; active energy is the transmit and receive part. Per delivered: divided by the number of delivered packets; per offered: divided by the number of offered packets. Idle is the share of the total that is idle energy.}\label{tab:energy}',
     r'\scriptsize\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llccccc@{}}', r'\toprule',
     r'Scenario & Method & \multicolumn{2}{c}{Total energy (J)} & \multicolumn{2}{c}{Active energy (J)} & Idle \\',
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}', r' & & per delivered & per offered & per delivered & per offered & share \\', r'\midrule']
for k, sc in enumerate(SC):
    if k: L.append(r'\midrule')
    for j, (n, *_) in enumerate(EM):
        e = E[(n, sc)]
        L.append((SCN[sc] if j == 0 else '') + f' & {n} & {e["td"]:.2f} & {e["to"]:.2f} & {e["ad"]:.3f} & {e["ao"]:.3f} & {e["idle"]:.2f}' + r' \\')
L += [r'\botrule', r'\end{tabular*}', r'\end{table}']
open(TAB + 'tab_energy.tex', 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------ new Table: QMR velocity filter (R3.7)
Q = {}
for n, ph, l in (('QMR', 'final', 'qmr'), ('QMR, no filter', 'r2', 'qmr_novf'), ('QMR+', 'fair', 'qmr_plus'), ('QMR+, no filter', 'r2', 'qmr_plus_novf')):
    for sc in SC:
        rows = [P[(ph, sc, l, r)] for r in range(10)]
        Q[(n, sc)] = dict(pdr=st.mean(100 * float(x['pdr']) for x in rows), sd=st.stdev(100 * float(x['pdr']) for x in rows),
                          nr=st.mean(100 * float(x['loss_no_route']) for x in rows), ex=st.mean(100 * float(x['loss_expired']) for x in rows),
                          hops=st.mean(float(x['hops']) for x in rows), att=st.mean(float(x['attempts_per_delivered']) for x in rows))
NUM['qmrfilter'] = {f'{n}|{sc}': x for (n, sc), x in Q.items()}
L = [r'\begin{table}[!htbp]',
     r'\caption{QMR with and without its required-velocity candidate filter on the final traces (10 replicates of five traces). PDR is the mean $\pm$ sample SD of replicate PDRs; no-route and expired are shares of offered packets lost for these causes; hops is the mean hop count of delivered packets.}\label{tab:qmrfilter}',
     r'\scriptsize\setlength{\tabcolsep}{3pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lllccccc@{}}', r'\toprule',
     r'Scenario & Variant & Velocity & PDR & No route & Expired & Hops & Attempts \\', r' & & filter & (\%) & (\%) & (\%) & & per delivery \\', r'\midrule']
for k, sc in enumerate(SC):
    if k: L.append(r'\midrule')
    for j, n in enumerate(('QMR', 'QMR, no filter', 'QMR+', 'QMR+, no filter')):
        q = Q[(n, sc)]
        L.append((SCN[sc] if j == 0 else '') + f' & {n.split(",")[0]} & {"off" if "no filter" in n else "on"} & {q["pdr"]:.1f} $\\pm$ {q["sd"]:.1f} & {q["nr"]:.1f} & {q["ex"]:.1f} & {q["hops"]:.1f} & {q["att"]:.1f}' + r' \\')
L += [r'\botrule', r'\end{tabular*}', r'\end{table}']
open(TAB + 'tab_qmrfilter.tex', 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------ sensitivity / scaling replicate counts LFQR vs heuristic+
cnt = {'gt': 0, 'eq': 0, 'lt': 0}
for c, *_ in SENS:
    for r in range(5):
        a, b = sv(c, 'lfqr', r), sv(c, 'heur_plus', r)
        cnt['gt' if a > b + 1e-9 else ('lt' if a < b - 1e-9 else 'eq')] += 1
NUM['sens_vs_hplus_reps'] = cnt
for o in ('qmr', 'gpsr'):
    c2 = {'gt': 0, 'eq': 0, 'lt': 0}
    for c, *_ in SENS:
        for r in range(5):
            a, b = sv(c, 'lfqr', r), sv(c, o, r); c2['gt' if a > b + 1e-9 else ('lt' if a < b - 1e-9 else 'eq')] += 1
    NUM[f'sens_vs_{o}_reps'] = c2
json.dump(NUM, open(os.path.join(OUT, 'r2_numbers_raw.json'), 'w'), indent=1, default=float)
print(json.dumps({k: NUM[k] for k in ('sens_best', 'sens_vs_hplus_reps', 'sens_vs_qmr_reps', 'sens_vs_gpsr_reps', 'abl_S1_maxabs')}, indent=0))

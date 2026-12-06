"""Overview figures of the atlas: UMAP by subclass and by source study (also side by side), canonical markers on the UMAP, data-driven marker dot plot."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings, numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.sparse as sp, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
warnings.filterwarnings('ignore'); rng = np.random.default_rng(0)
OUT = os.environ.get('ATLAS_FIG_DIR', os.path.join(ROOT, 'figures')); os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300})
a = ad.read_h5ad(f'{ROOT}/reference/FINAL_rat_cortex_adult_sn_reference.h5ad')
sym = a.var['gene_name'].astype(str).values; s2i = {s: i for i, s in enumerate(sym) if s and s != 'nan'}
C = a.layers['counts'].tocsr() if sp.issparse(a.layers['counts']) else sp.csr_matrix(a.layers['counts'])
lib = np.asarray(C.sum(1)).ravel()
def expr(g):  # log1p counts per 10,000
    v = C[:, s2i[g]]; v = np.asarray(v.todense()).ravel(); return np.log1p(v / lib * 1e4)
U = a.obsm['X_umap']; sub = a.obs['subclass'].astype(str).values; study = a.obs['study'].astype(str).values
ORDER = ['L2/3 IT', 'L2/3 IT ENTl', 'L4/5 IT', 'L5 IT', 'L6 IT', 'L6 IT Car3', 'L5 ET', 'L5/6 NP', 'L6 CT', 'L6b',
         'Pvalb', 'Sst', 'Sst Chodl', 'Vip/Sncg', 'Lamp5', 'Astro', 'Oligo', 'OPC', 'Microglia/PVM', 'Endo', 'SMC-Peri', 'VLMC']
PAL = {'L2/3 IT': '#9dc8f7', 'L2/3 IT ENTl': '#6fa9e8', 'L4/5 IT': '#519ced', 'L5 IT': '#257de0', 'L6 IT': '#0f4a96', 'L6 IT Car3': '#3c5fa8',
       'L5 ET': '#00b894', 'L5/6 NP': '#8fdcc9', 'L6 CT': '#007a63', 'L6b': '#00483a', 'Pvalb': '#f47230', 'Sst': '#ec4647', 'Sst Chodl': '#b8323a',
       'Vip/Sncg': '#ee7fac', 'Lamp5': '#f2a600', 'Astro': '#8e6bd8', 'Oligo': '#6b7480', 'OPC': '#b39ddb', 'Microglia/PVM': '#c0622d',
       'Endo': '#d4a373', 'SMC-Peri': '#a1887f', 'VLMC': '#5d4037'}
o = rng.permutation(len(U)); ext = (U[:, 0].min(), U[:, 0].max(), U[:, 1].min(), U[:, 1].max())
def base(ax):
    ax.set_xlim(ext[0] - .5, ext[1] + .5); ax.set_ylim(ext[2] - .5, ext[3] + .5); ax.set_aspect('equal'); ax.axis('off')
# ---- 1: UMAP by subclass
f, ax = plt.subplots(figsize=(5.2, 5.2)); ax.scatter(U[o, 0], U[o, 1], s=.25, c=[PAL[x] for x in sub[o]], lw=0, rasterized=True); base(ax)
for k in ORDER:
    m = sub == k; ax.text(np.median(U[m, 0]), np.median(U[m, 1]), k, ha='center', va='center', fontsize=6.5, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.75))
ax.set_title(f'{len(sub):,} nuclei · 22 subclasses · 9 studies', fontsize=8)
f.savefig(f'{OUT}/G_umap_subclass.png', bbox_inches='tight'); f.savefig(f'{OUT}/G_umap_subclass.pdf', bbox_inches='tight'); plt.close(f)
# ---- 2: canonical markers on the UMAP
MK = [('Slc17a7', 'glutamatergic'), ('Gad1', 'GABAergic'), ('Cux2', 'upper-layer IT'), ('Rorb', 'L4/5 IT'), ('Fezf2', 'L5 ET'), ('Foxp2', 'L6 CT'),
      ('Pvalb', 'Pvalb'), ('Sst', 'Sst'), ('Vip', 'Vip'), ('Lamp5', 'Lamp5'), ('Gja1', 'astrocytes'), ('Mog', 'oligodendrocytes'),
      ('Pdgfra', 'OPC'), ('P2ry12', 'microglia'), ('Flt1', 'endothelium'), ('Slc6a13', 'VLMC')]
MK = [(g, l) for g, l in MK if g in s2i]
CM = LinearSegmentedColormap.from_list('m', ['#e9ecf1', '#9ec3ee', '#2f6fd0', '#0b2d6b'])
nc = 4; nr = int(np.ceil(len(MK) / nc)); f, axs = plt.subplots(nr, nc, figsize=(nc * 2.0, nr * 2.05))
for ax, (g, l) in zip(axs.ravel(), MK):
    v = expr(g); i = np.argsort(v); pos = v[v > 0]; vmin = np.percentile(pos, 30); vmax = np.percentile(pos, 99)
    ax.scatter(U[i, 0], U[i, 1], s=.12, c=np.where(v[i] < vmin, 0, v[i]), cmap=CM, vmin=0, vmax=vmax, lw=0, rasterized=True); base(ax)  # values below the 30th percentile of positive nuclei drawn as background
    ax.set_title(f'$\\it{{{g}}}$  ·  {l}', fontsize=7)
for ax in axs.ravel()[len(MK):]: ax.axis('off')
f.tight_layout(); f.savefig(f'{OUT}/H_marker_umaps.png', bbox_inches='tight'); f.savefig(f'{OUT}/H_marker_umaps.pdf', bbox_inches='tight'); plt.close(f)
# ---- 3: data-driven markers, two per subclass (Wilcoxon on up to 400 nuclei per subclass), dot plot
idx = np.concatenate([rng.choice(np.where(sub == k)[0], min(400, (sub == k).sum()), replace=False) for k in ORDER])
b = ad.AnnData(C[idx].astype(np.float32), obs=pd.DataFrame({'subclass': pd.Categorical(sub[idx], ORDER)}), var=pd.DataFrame(index=sym))
b = b[:, [s and s != 'nan' for s in sym]].copy(); b.var_names_make_unique(); sc.pp.normalize_total(b, 1e4); sc.pp.log1p(b)
sc.tl.rank_genes_groups(b, 'subclass', method='wilcoxon', n_genes=100)
r = pd.DataFrame(b.uns['rank_genes_groups']['names']); genes = []
fr = pd.DataFrame({k: np.asarray((b[b.obs.subclass == k].X > 0).mean(0)).ravel() for k in ORDER}, index=b.var_names)
for k in ORDER:
    cand = [g for g in r[k] if g not in genes and not g.startswith(('ENSRNOG', 'LOC', 'RGD')) and fr.loc[g, k] >= .4]
    cand = sorted(cand[:60], key=lambda g: -(fr.loc[g, k] - fr.loc[g].drop(k).max()))[:2]; genes += cand  # most specific: detected here, rare elsewhere
mean = pd.DataFrame({k: np.asarray(b[b.obs.subclass == k][:, genes].X.mean(0)).ravel() for k in ORDER}, index=genes).T
frac = fr.loc[genes, ORDER].T; ms = mean / mean.max(0)
f, ax = plt.subplots(figsize=(len(genes) * .2 + 1.6, len(ORDER) * .2 + .9))
yy, xx = np.meshgrid(range(len(ORDER)), range(len(genes)), indexing='ij')
ax.scatter(xx.ravel(), yy.ravel(), s=(frac.values.ravel() * 42), c=ms.values.ravel(), cmap=CM, vmin=0, vmax=1, lw=0)
ax.set_xticks(range(len(genes))); ax.set_xticklabels(genes, rotation=90, style='italic', fontsize=6); ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER, fontsize=6.5)
ax.set_xlim(-.6, len(genes) - .4); ax.set_ylim(len(ORDER) - .4, -.6); ax.tick_params(length=0); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False)
for s_, lab in [(.25, '25%'), (.5, '50%'), (1, '100%')]: ax.scatter([], [], s=s_ * 42, color='#7a8ca8', label=lab)
ax.legend(title='nuclei detected', fontsize=5.5, title_fontsize=6, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left')
ax.set_title('Top markers per subclass (colour: mean expression, scaled per gene)', fontsize=7.5, loc='left')
f.savefig(f'{OUT}/I_marker_dotplot.png', bbox_inches='tight'); f.savefig(f'{OUT}/I_marker_dotplot.pdf', bbox_inches='tight'); plt.close(f)
pd.DataFrame({'subclass': np.repeat(ORDER, 2)[:len(genes)], 'gene': genes}).to_csv(f'{OUT}/I_marker_genes.csv', index=False)
# ---- 4: UMAP by study
SP = plt.get_cmap('tab10').colors; st = sorted(set(study)); scol = {s: SP[i % 10] for i, s in enumerate(st)}
f, ax = plt.subplots(figsize=(5.2, 5.2)); ax.scatter(U[o, 0], U[o, 1], s=.25, c=[scol[x] for x in study[o]], lw=0, rasterized=True); base(ax)
for s_ in st: ax.scatter([], [], s=16, color=scol[s_], label=s_)
ax.legend(fontsize=6, frameon=False, markerscale=1, loc='lower left', ncol=2); ax.set_title('Source study (integrated)', fontsize=8)
f.savefig(f'{OUT}/J_umap_study.png', bbox_inches='tight'); f.savefig(f'{OUT}/J_umap_study.pdf', bbox_inches='tight'); plt.close(f)
# ---- 5: subclass and source study side by side on one canvas (same size and limits)
f, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 5.6), gridspec_kw=dict(wspace=.04))
a1.scatter(U[o, 0], U[o, 1], s=.22, c=[PAL[x] for x in sub[o]], lw=0, rasterized=True); base(a1)
for k in ORDER:
    m = sub == k; a1.text(np.median(U[m, 0]), np.median(U[m, 1]), k, ha='center', va='center', fontsize=6.3, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.75))
a2.scatter(U[o, 0], U[o, 1], s=.22, c=[scol[x] for x in study[o]], lw=0, rasterized=True); base(a2)
a1.set_title('Subclass', fontsize=9, fontweight='bold'); a2.set_title('Source study', fontsize=9, fontweight='bold')
hh = [plt.Line2D([], [], ls='', marker='o', ms=4, color=scol[s_]) for s_ in st]
f.legend(hh, st, loc='lower center', ncol=9, fontsize=6.3, frameon=False, handletextpad=.1, columnspacing=1.0, bbox_to_anchor=(.5, .01))
f.text(.5, .955, f'{len(sub):,} nuclei · 22 subclasses · 9 studies', ha='center', fontsize=9)
f.savefig(f'{OUT}/K_umap_subclass_study.png', dpi=220, bbox_inches='tight', pad_inches=.08); f.savefig(f'{OUT}/K_umap_subclass_study.pdf', bbox_inches='tight', pad_inches=.08); plt.close(f)
print('markers', genes)

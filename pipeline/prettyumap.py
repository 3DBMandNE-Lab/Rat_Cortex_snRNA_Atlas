"""Publication-style embeddings with numpy/scipy/matplotlib only.
render_categories: density-shaded categorical image (colour = mix of the categories in each pixel, opacity = log density)
outline_categories: smooth contour around each category (kernel-smoothed occupancy)
label_categories: halo labels at each category's density peak
render_feature: kernel-smoothed expression (Nebulosa-style) over a faint density layer of all cells"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
from matplotlib.colors import to_rgb, LinearSegmentedColormap

def extent_of(U, pad=0.04):
    x0, x1 = U[:, 0].min(), U[:, 0].max(); y0, y1 = U[:, 1].min(), U[:, 1].max(); c = ((x0 + x1) / 2, (y0 + y1) / 2); h = max(x1 - x0, y1 - y0) / 2 * (1 + pad)
    return (c[0] - h, c[0] + h, c[1] - h, c[1] + h)

def _bins(U, ext, res):
    ix = np.clip(((U[:, 0] - ext[0]) / (ext[1] - ext[0]) * res).astype(int), 0, res - 1)
    iy = np.clip(((U[:, 1] - ext[2]) / (ext[3] - ext[2]) * res).astype(int), 0, res - 1); return ix, iy

def render_categories(ax, U, cats, palette, ext=None, res=900, gamma=0.55, floor=0.28, spread=0.6, bg=None):
    ext = ext or extent_of(U); ix, iy = _bins(U, ext, res); keys = [k for k in palette if (cats == k).any()]
    rgb = np.zeros((res, res, 3)); tot = np.zeros((res, res))
    for k in keys:
        m = cats == k; H = np.zeros((res, res)); np.add.at(H, (iy[m], ix[m]), 1)
        if spread: H = gaussian_filter(H, spread)
        rgb += H[..., None] * np.array(to_rgb(palette[k])); tot += H
    occ = tot > (tot.max() * 1e-4); col = np.where(occ[..., None], rgb / np.maximum(tot, 1e-9)[..., None], 1)
    a = np.where(occ, floor + (1 - floor) * (np.log1p(tot) / np.log1p(tot.max())) ** gamma, 0)
    img = np.dstack([col, a]); ax.imshow(img, origin='lower', extent=ext, interpolation='bilinear', zorder=1)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off')
    if bg: ax.set_facecolor(bg)
    return ext

def outline_categories(ax, U, cats, palette, ext, res=360, sigma=3.0, level=0.14, lw=0.7, darken=0.65, min_n=30):
    ix, iy = _bins(U, ext, res); X = np.linspace(ext[0], ext[1], res); Y = np.linspace(ext[2], ext[3], res)
    for k, c in palette.items():
        m = cats == k
        if m.sum() < min_n: continue
        H = np.zeros((res, res)); np.add.at(H, (iy[m], ix[m]), 1); H = gaussian_filter(H, sigma)
        ax.contour(X, Y, H, levels=[H.max() * level], colors=[tuple(np.array(to_rgb(c)) * darken)], linewidths=lw, zorder=2)

def label_categories(ax, U, cats, keys=None, ext=None, fontsize=6.5, color='#1a1a1a', halo='white', res=200, rename=None):
    keys = keys or list(dict.fromkeys(cats)); ext = ext or extent_of(U); ix, iy = _bins(U, ext, res)
    for k in keys:
        m = cats == k
        if not m.any(): continue
        H = np.zeros((res, res)); np.add.at(H, (iy[m], ix[m]), 1); H = gaussian_filter(H, 2.5); j, i = np.unravel_index(H.argmax(), H.shape)
        x = ext[0] + (i + .5) / res * (ext[1] - ext[0]); y = ext[2] + (j + .5) / res * (ext[3] - ext[2])
        ax.text(x, y, (rename or {}).get(k, k), ha='center', va='center', fontsize=fontsize, fontweight='bold', color=color, zorder=4,
                path_effects=[pe.withStroke(linewidth=2.4, foreground=halo)])

FEAT = LinearSegmentedColormap.from_list('feat', ['#f3f1ec', '#fbd28b', '#f28c38', '#c8361b', '#5b0f0a'])

def render_feature(ax, U, v, ext=None, res=500, sigma=2.2, cmap=FEAT, base='#e7e9ee', vmax_q=99.5, U_bg=None, vmax=None, weight_density=True, min_cells=0.0):
    """U_bg: all cells, drawn as the grey base (e.g. when U is one group); vmax: fixed colour ceiling to compare panels;
    weight_density=False keeps the smoothed mean in the units of v (no fading of sparse regions); min_cells: smoothed cells per pixel needed to colour it."""
    ext = ext or extent_of(U if U_bg is None else U_bg); ix, iy = _bins(U, ext, res)
    N = np.zeros((res, res)); np.add.at(N, (iy, ix), 1); W = np.zeros((res, res)); np.add.at(W, (iy, ix), v)
    Ns = gaussian_filter(N, sigma); Ws = gaussian_filter(W, sigma); occ = (gaussian_filter(N, 1.0) > 0.02) & (Ns > min_cells)
    rb = max(res * 3, 360); ub = U if U_bg is None else U_bg; bx, by = _bins(ub, ext, rb); B = np.zeros((rb, rb)); np.add.at(B, (by, bx), 1)
    occ_bg = gaussian_filter(B, 1.2) > 0.02  # grey base drawn at a finer grid than the expression layer
    with np.errstate(invalid='ignore', divide='ignore'): mean = np.where(Ns > 1e-6, Ws / np.maximum(Ns, 1e-12), 0)  # smoothed mean expression
    d = mean if not weight_density else ((mean * np.clip(Ns / np.percentile(Ns[occ], 60), 0, 1) ** 0.3) if occ.any() else mean)
    if vmax is None: vmax = np.percentile(d[occ], vmax_q) if occ.any() else 1
    ax.imshow(np.dstack([np.ones((rb, rb, 1)) * np.array(to_rgb(base)), occ_bg[..., None] * 0.9]), origin='lower', extent=ext, zorder=0, interpolation='bilinear')
    rgba = cmap(np.clip(d / max(vmax, 1e-9), 0, 1)); rgba[..., 3] = occ * np.clip(d / max(vmax, 1e-9) * 3, 0, 1)
    ax.imshow(rgba, origin='lower', extent=ext, interpolation='bilinear', zorder=1)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off'); return ext

def axis_key(ax, ext, frac=0.12, label=('UMAP 1', 'UMAP 2'), color='#555555', fs=5):
    x0, y0 = ext[0] + (ext[1] - ext[0]) * 0.02, ext[2] + (ext[3] - ext[2]) * 0.02; L = (ext[1] - ext[0]) * frac
    for dx, dy in [(L, 0), (0, L)]: ax.annotate('', xy=(x0 + dx, y0 + dy), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=.6, color=color, mutation_scale=5), zorder=5)
    ax.text(x0 + L / 2, y0 - L * .12, label[0], ha='center', va='top', fontsize=fs, color=color); ax.text(x0 - L * .12, y0 + L / 2, label[1], ha='right', va='center', rotation=90, fontsize=fs, color=color)

def render_highlight(ax, U, flag, color, ext, res=300, bg='#c9ced6', fg_floor=0.55):
    """All cells as a grey density, the flagged cells as a coloured density on top."""
    render_categories(ax, U, np.full(len(U), 'all'), {'all': bg}, ext, res=res, floor=0.18, gamma=0.7)
    if flag.any(): render_categories(ax, U[flag], np.full(flag.sum(), 'on'), {'on': color}, ext, res=res, floor=fg_floor, gamma=0.4, spread=0.9)

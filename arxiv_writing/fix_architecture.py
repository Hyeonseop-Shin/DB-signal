"""Regenerate fig_architecture.pdf with wider spacing and non-overlapping arrows."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 4.5)
ax.axis('off')

# ── colour palette ──────────────────────────────────────────────────────────
C_INPUT  = '#dce8f5'   # light blue  – raw input
C_CHA    = '#d4edda'   # light green – Channel A
C_CHB    = '#fff3cd'   # light amber – Channel B
C_CHC    = '#f8d7da'   # light red   – Channel C
C_FUSE   = '#e2d9f3'   # light purple – fusion
C_OUT    = '#f0f0f0'   # light grey  – output
EDGE     = '#333333'

def box(ax, x, y, w, h, label, sublabel=None, color='#f0f0f0', fontsize=8.5):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.05",
                          linewidth=1.0, edgecolor=EDGE,
                          facecolor=color, zorder=2)
    ax.add_patch(rect)
    cy = y + h / 2 + (0.13 if sublabel else 0)
    ax.text(x + w/2, cy, label, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', zorder=3, color='#111111')
    if sublabel:
        ax.text(x + w/2, y + h/2 - 0.20, sublabel, ha='center', va='center',
                fontsize=7.0, zorder=3, color='#444444', style='italic')

def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=EDGE,
                                lw=1.2, connectionstyle='arc3,rad=0.0'),
                zorder=1)

# ── Row layout constants ─────────────────────────────────────────────────────
BW, BH = 1.55, 0.55          # standard box width / height
PAD     = 0.18               # gap between boxes
LEFT    = 0.20               # left margin

# ── Column x-positions ───────────────────────────────────────────────────────
x_raw   = LEFT               # Raw logs
x_prep  = x_raw  + BW + PAD # Pre-processing
x_cha   = x_prep + BW + PAD # Channel A / B / C  (same x)
x_score = x_cha  + BW + PAD # Score A / B / C
x_znorm = x_score+ BW + PAD # Z-norm
x_fuse  = x_znorm+ BW + PAD # Fusion
x_out   = x_fuse + BW + PAD # Output score

# ── Row y-positions (three channels) ─────────────────────────────────────────
y_a = 3.50   # Channel A top
y_b = 2.15   # Channel B
y_c = 0.80   # Channel C

# ── Raw input (tall box spanning all three rows) ─────────────────────────────
raw_h = (y_a + BH) - y_c          # span from bottom of C to top of A
raw_y = y_c
box(ax, x_raw, raw_y, BW, raw_h,
    'DB Transaction\nLogs', color=C_INPUT, fontsize=8.5)

# ── Pre-processing (two sub-boxes) ───────────────────────────────────────────
box(ax, x_prep, y_a,      BW, BH, '46-dim Features\n(V3 / 9 expts)', color=C_INPUT, fontsize=7.5)
box(ax, x_prep, y_b,      BW, BH, 'Event Stream\n(raw log)', color=C_INPUT, fontsize=7.5)
box(ax, x_prep, y_c,      BW, BH, 'Query Strings', color=C_INPUT, fontsize=7.5)

# ── Channel boxes ─────────────────────────────────────────────────────────────
box(ax, x_cha, y_a, BW, BH,
    'Channel A',  'Extended PCA\n(16/23 features)', color=C_CHA)
box(ax, x_cha, y_b, BW, BH,
    'Channel B',  'Temporal+Session\nScoring', color=C_CHB)
box(ax, x_cha, y_c, BW, BH,
    'Channel C',  'Query Content\nAnalysis', color=C_CHC)

# ── Score boxes ───────────────────────────────────────────────────────────────
box(ax, x_score, y_a, BW, BH, r'Score$_A$',  'AUC 0.950/0.976', color=C_CHA)
box(ax, x_score, y_b, BW, BH, r'Score$_B$',  'AUC 0.931',        color=C_CHB)
box(ax, x_score, y_c, BW, BH, r'Score$_C$',  'AUC 0.241',        color=C_CHC)

# ── Z-normalise (shared) ──────────────────────────────────────────────────────
znorm_h = (y_a + BH) - y_c
box(ax, x_znorm, y_c, BW, znorm_h,
    'Z-normalise\n(vs. normal\ntraining stats)', color=C_OUT, fontsize=8.0)

# ── Fusion ───────────────────────────────────────────────────────────────────
fuse_y = (y_b + BH/2) - 0.40     # vertically centred
fuse_h = 0.80
box(ax, x_fuse, fuse_y, BW, fuse_h,
    'Weighted Fusion',
    r'$0.9\,z_A + 0.1\,z_B$',
    color=C_FUSE)

# ── Output ───────────────────────────────────────────────────────────────────
out_y = fuse_y
box(ax, x_out, out_y, BW, fuse_h,
    'Anomaly Score',
    'AUC 0.970\n[0.969, 0.971]',
    color=C_OUT)

# ── Arrows: raw → pre-processing ─────────────────────────────────────────────
raw_cx = x_raw + BW         # right edge of raw box
arrow(ax, raw_cx, y_a + BH/2, x_prep,       y_a + BH/2)
arrow(ax, raw_cx, y_b + BH/2, x_prep,       y_b + BH/2)
arrow(ax, raw_cx, y_c + BH/2, x_prep,       y_c + BH/2)

# ── Arrows: pre-processing → channels ────────────────────────────────────────
arrow(ax, x_prep + BW, y_a + BH/2, x_cha,   y_a + BH/2)
arrow(ax, x_prep + BW, y_b + BH/2, x_cha,   y_b + BH/2)
arrow(ax, x_prep + BW, y_c + BH/2, x_cha,   y_c + BH/2)

# ── Arrows: channels → scores ────────────────────────────────────────────────
arrow(ax, x_cha + BW, y_a + BH/2, x_score,  y_a + BH/2)
arrow(ax, x_cha + BW, y_b + BH/2, x_score,  y_b + BH/2)
arrow(ax, x_cha + BW, y_c + BH/2, x_score,  y_c + BH/2)

# ── Arrows: scores → z-norm ──────────────────────────────────────────────────
arrow(ax, x_score + BW, y_a + BH/2, x_znorm, y_a + BH/2)
arrow(ax, x_score + BW, y_b + BH/2, x_znorm, y_b + BH/2)
arrow(ax, x_score + BW, y_c + BH/2, x_znorm, y_c + BH/2)

# ── Arrows: z-norm → fusion (only A and B) ───────────────────────────────────
fuse_cx = x_fuse           # left edge of fusion box
znorm_cx = x_znorm + BW
fuse_mid = fuse_y + fuse_h / 2
arrow(ax, znorm_cx, y_a + BH/2, fuse_cx, fuse_mid)
arrow(ax, znorm_cx, y_b + BH/2, fuse_cx, fuse_mid)

# C → fusion with dashed "zero contribution" style
ax.annotate('', xy=(fuse_cx, fuse_mid), xytext=(znorm_cx, y_c + BH/2),
            arrowprops=dict(arrowstyle='->', color='#aaaaaa',
                            lw=1.0, linestyle='dashed',
                            connectionstyle='arc3,rad=0.0'),
            zorder=1)
ax.text((znorm_cx + fuse_cx)/2, y_c + BH/2 - 0.22,
        r'$\times 0$', ha='center', va='top', fontsize=7, color='#888888')

# ── Arrow: fusion → output ────────────────────────────────────────────────────
arrow(ax, x_fuse + BW, fuse_mid, x_out, fuse_mid)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=C_CHA,   edgecolor=EDGE, label='Channel A (per-event)'),
    mpatches.Patch(facecolor=C_CHB,   edgecolor=EDGE, label='Channel B (temporal/session)'),
    mpatches.Patch(facecolor=C_CHC,   edgecolor=EDGE, label='Channel C (query content)'),
    mpatches.Patch(facecolor=C_INPUT, edgecolor=EDGE, label='Input / pre-processing'),
    mpatches.Patch(facecolor=C_FUSE,  edgecolor=EDGE, label='Fusion'),
]
ax.legend(handles=legend_items, loc='lower center',
          bbox_to_anchor=(0.5, -0.01), ncol=5,
          fontsize=7.0, framealpha=0.8, handlelength=1.2)

plt.tight_layout(pad=0.3)
out_pdf = '/workspace/dbsignal/arxiv_writing/figures/fig_architecture.pdf'
out_png = '/workspace/dbsignal/arxiv_writing/figures/fig_architecture.png'
plt.savefig(out_pdf, bbox_inches='tight', dpi=150)
plt.savefig(out_png, bbox_inches='tight', dpi=150)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
plt.close()

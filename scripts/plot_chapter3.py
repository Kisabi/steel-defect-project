"""Figures 3.1, 3.3, 3.4 for chapter 3 (values hard-coded from the thesis tables).
Run: python plot_chapter3.py   -> writes fig3_1.png, fig3_3.png, fig3_4.png (dpi 300)
"""
import matplotlib.pyplot as plt
import numpy as np

# ---- Fig 3.1: FID of StyleGAN2-ADA by epoch (Table 3.6) + Pix2Pix / SPADE reference lines
ep = [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
fid_all = [58.001, 54.234, 52.807, 68.342, 49.741, 42.636, 44.925, 45.922, 53.232, 43.672, 45.662]
fid_c2 = [131.970, 138.341, 135.688, 114.129, 112.627, 109.177, 107.070, 113.902, 116.980, 113.746, 116.129]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, y, t, p2p, spd in [(ax[0], fid_all, 'overall', 80.390, 68.125), (ax[1], fid_c2, 'class_2', 170.486, 152.108)]:
    a.plot(ep, y, 'o-', color='black', label='StyleGAN2-ADA')
    a.axhline(p2p, ls='--', color='gray', label='Pix2Pix (епоха 100)')
    a.axhline(spd, ls=':', color='gray', label='SPADE (епоха 100)')
    a.set_title(t); a.set_xlabel('Епоха'); a.set_ylabel('FID'); a.grid(alpha=.3)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig3_1.png', dpi=300); plt.close()

# ---- Fig 3.3: test mIoU vs synthetic share (Tables 3.12, 3.14)
share = [0, 25, 50, 75]
base_mean, base_min, base_max = 0.6264, 0.6154, 0.6320
mix = {'Pix2Pix': [0.611, 0.606, 0.523], 'SPADE': [0.622, 0.598, 0.543], 'StyleGAN2-ADA': [0.616, 0.592, 0.528]}
agree = {'Pix2Pix': 0.588, 'SPADE': 0.612, 'StyleGAN2-ADA': 0.594}
real_only = [base_mean, 0.617, 0.615, 0.516]
ctrl = [base_mean, 0.627, 0.608, 0.593]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.axhspan(base_min, base_max, color='lightgray', alpha=.6, label='Смуга шуму baseline')
ax.plot(share, real_only, 's--', color='gray', label='Лише реальні, скорочений бюджет')
ax.plot(share, ctrl, '^--', color='black', label='Реальні + перезважування класу 2')
for (m, y), mk in zip(mix.items(), ['o', 'D', 'v']):
    ax.plot([0] + share[1:], [base_mean] + y, mk + '-', label=m)
    ax.plot([50], [agree[m]], mk, mfc='none', color=ax.lines[-1].get_color())
ax.set_xlabel('Частка синтетичних даних, %'); ax.set_ylabel('Тестовий mIoU')
ax.set_xticks(share); ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig3_3.png', dpi=300); plt.close()

# ---- Fig 3.4: delta (mixture - matched control), mIoU and class_2 (Table 3.15)
models = ['Pix2Pix', 'SPADE', 'StyleGAN2-ADA']
d_miou = {25: [-0.016, -0.005, -0.011], 50: [-0.003, -0.010, -0.017], 75: [-0.071, -0.050, -0.065]}
d_c2 = {25: [-0.031, -0.006, -0.037], 50: [-0.037, -0.060, -0.083], 75: [-0.302, -0.231, -0.264]}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, dd, t in [(ax[0], d_miou, 'mIoU'), (ax[1], d_c2, 'IoU класу 2')]:
    x = np.arange(3)
    for i, m in enumerate(models):
        a.bar(x + (i - 1) * 0.25, [dd[s][i] for s in (25, 50, 75)], 0.25, label=m)
    a.axhline(0, color='black', lw=.8)
    a.set_xticks(x); a.set_xticklabels(['25 %', '50 %', '75 %']); a.set_title('Δ ' + t); a.grid(axis='y', alpha=.3)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig3_4.png', dpi=300); plt.close()
print('done')
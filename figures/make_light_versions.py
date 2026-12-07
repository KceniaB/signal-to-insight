"""Light-mode version of a dark-theme figure: mirror perceptual lightness (CIELAB L*), keep hues.

- Neutral pixels (background, text, axes, grid) are mirrored: the site's dark background #0d1117
  becomes the light background #f6f8fa and dark-mode text #e6edf3 becomes light-mode text #1c2128.
- Bright, saturated pixels (lines, markers, bars, nodes) keep their own lightness, capped at L*=62
  so they stay visible on a light background. Dark translucent tints (shaded bands) are mirrored
  into light tints.
- Optional rectangles (x0,y0,x1,y1) are copied unchanged, used for colour-mapped heatmaps whose
  colour scale must not change.
No data is redrawn: every mark stays exactly where it was.
Needs numpy, pillow and scikit-image.
"""
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb

def Lstar(rgb255):
    return rgb2lab((np.array(rgb255, float) / 255).reshape(1, 1, 3))[0, 0, 0]

L_BG_D, L_TX_D = Lstar([13, 17, 23]), Lstar([230, 237, 243])
L_BG_L, L_TX_L = Lstar([246, 248, 250]), Lstar([28, 33, 40])
K = (L_TX_L - L_BG_L) / (L_TX_D - L_BG_D)

def smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)

def convert(src, dst, protect=()):
    im = Image.open(src)
    has_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
    rgba = np.asarray(im.convert('RGBA'))
    rgb = rgba[..., :3].astype(np.float64) / 255
    lab = rgb2lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    L_inv = L_BG_L + K * (L - L_BG_D)
    L_keep = np.clip(L, 30, 62)
    s = smooth(C, 10, 35) * smooth(L, 25, 45)          # 1 = bright saturated mark, 0 = neutral or dark tint
    L_new = np.clip((1 - s) * L_inv + s * L_keep, 0, 100)
    neutralise = 0.25 + 0.75 * smooth(C, 4, 14)         # near-greys become true greys (no blue cast)
    out = np.stack([L_new, a * neutralise, b * neutralise], -1)
    for _ in range(8):                                  # pull chroma in until the colour fits in sRGB
        back = rgb2lab(np.clip(lab2rgb(out), 0, 1))
        bad = np.hypot(back[..., 1] - out[..., 1], back[..., 2] - out[..., 2]) > 1.5
        if not bad.any():
            break
        out[..., 1][bad] *= 0.88
        out[..., 2][bad] *= 0.88
    res = (np.clip(lab2rgb(out), 0, 1) * 255 + 0.5).astype(np.uint8)
    for x0, y0, x1, y1 in protect:
        res[y0:y1, x0:x1] = rgba[y0:y1, x0:x1, :3]
    if has_alpha:
        Image.fromarray(np.dstack([res, rgba[..., 3]]), 'RGBA').save(dst, optimize=True)
    else:
        Image.fromarray(res, 'RGB').save(dst, optimize=True)

# Figures shown on the homepage (cards and pop-ups). Run from the repo root:
#   python figures/make_light_versions.py
# Each creates <name>_light.png next to the original. The heatmap in 07_genre_bpm_zones
# keeps its original colours (protected rectangle) so its colour scale stays correct.
# Not converted on purpose: 08_training_layout.png and exercise_chat_parser_fig.png are
# screenshots of tools that are still dark-only, so their previews stay dark.
JOBS = [
    ('figures/01_activity_timeline.png', []),
    ('notebooks/08_sport_bio_navigator/08_figures/08_kg_injury_risk.png', []),
    ('figures/sleep_mmash_scatter.png', []),
    ('notebooks/09_xg_worldcup2022/09_figures/09_shot_map_all.png', []),
    ('figures/session_cadence_bpm.png', []),
    ('notebooks/09_xg_worldcup2022/team_xg_expl_fig.png', []),
    ('figures/02_model_comparison.png', []),
    ('figures/03_ecg_ppg_processing.png', []),
    ('figures/04_sleep_hr_analysis.png', []),
    ('figures/06_running_shoes_performance.png', []),
    ('figures/07_bpm_by_zone.png', []),
    ('figures/01_behavior_distribution.png', []),
    ('figures/01_rr_hrv.png', []),
    ('figures/02_kmeans_vs_groundtruth.png', []),
    ('figures/07_pace_bpm_model.png', []),
    ('figures/07_genre_bpm_zones.png', [[159, 107, 925, 884], [970, 107, 1010, 884]]),
]

if __name__ == '__main__':
    for src, protect in JOBS:
        dst = src[:-4] + '_light.png'
        convert(src, dst, protect)
        print('ok', dst)

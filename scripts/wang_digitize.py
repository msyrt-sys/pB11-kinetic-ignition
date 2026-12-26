#!/usr/bin/env python3
"""
wang_digitize.py — digitization of Figs. 3, 8 and 9 of H.-Y. Wang et al.,
Nucl. Fusion 67, 016026 (2027), from the raster images embedded in the published PDF.

The arrays FIG3, FIG8, FIG9 and FIG9_PEAKS in wang_diagnostic.py were produced by this
script. The images are not distributed with the repository; extract them from
the published PDF at native resolution, e.g. with poppler's
    pdfimages -png wang_nf.pdf img
and pass the three files (Fig. 3: 783 x 580 px, Fig. 8: 783 x 569 px, Fig. 9:
783 x 566 px).

Method. The axes are calibrated by a least-squares line through the pixel positions
of the plotted gridlines (Fig. 8: logarithmic ordinate, decades at the frame and the
1 and 10 gridlines). In each pixel column the curve centre is the mean row of the
largest contiguous cluster of pixels of the curve colour; the value at a given T is
read from a straight-line fit to the centres within +-3 columns (+-5 for the dotted
curve of Fig. 8, +-6 for the dashed curves of Fig. 9). Legend boxes are masked.
The script prints the calibration residuals and the arrays.

Usage
  python wang_digitize.py --fig3 img-006.png --fig8 img-010.png --fig9 img-011.png
(Pillow is required; it is installed with matplotlib.)
"""
import argparse

import numpy as np
from PIL import Image

T_FIG8 = (100, 120, 150, 178, 200, 225, 250, 275, 300, 325, 358, 400, 430, 450, 500, 550,
          600, 650, 700, 750, 800, 850, 900)
T_FIG3 = (100, 120, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 700, 800)
T_FIG9 = (120, 150, 178, 200, 225, 250, 275, 300, 325, 358, 400, 430)


def _load(path):
    im = np.asarray(Image.open(path).convert('RGB')).astype(int)
    return im[..., 0], im[..., 1], im[..., 2]


def _centres(mask, cols):
    out = np.full(len(cols), np.nan)
    for i, c in enumerate(cols):
        rows = np.where(mask[:, c])[0]
        if len(rows) == 0:
            continue
        groups = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
        out[i] = max(groups, key=len).mean()
    return out


def _read(cols, cen, c, w):
    sel = (np.abs(cols - c) <= w) & ~np.isnan(cen)
    if sel.sum() == 0:
        return np.nan
    if sel.sum() == 1:
        return float(cen[sel][0])
    return float(np.polyval(np.polyfit(cols[sel], cen[sel], 1), c))


def _line(px, val):
    A = np.vstack([px, np.ones_like(px)]).T
    k, b = np.linalg.lstsq(A, val, rcond=None)[0]
    return k, b, float(np.max(np.abs(val - (k * np.asarray(px) + b))))


def fig8(path):
    """Fig. 8: fusion (red), bremsstrahlung at T_e = T (black), bremsstrahlung at the
    self-consistent T_e (blue, dotted); ordinate 1e-41 MW m^3 (log), abscissa T in MeV."""
    r, g, b = _load(path)
    gx = np.array([128, 162, 195, 229, 262, 296, 329, 362.5, 396, 429.5, 463, 496, 530, 563,
                   597, 630, 664, 697, 730.5])
    kx, bx, ex = _line(gx, 0.05 * np.arange(1, 20))
    ky, by, ey = _line(np.array([489., 329.5, 170., 11.]), np.array([-1., 0., 1., 2.]))
    print(f'Fig. 8: {1/kx:.2f} px/MeV (max gridline residual {1e3*ex:.2f} keV); '
          f'{-1/ky:.2f} px/decade (max residual {ey:.4f} decade)')
    leg = np.zeros(r.shape, bool)
    leg[318:466, 340:720] = True
    masks = {'red': (r > 190) & (g < 90) & (b < 90),
             'blue': (b > 170) & (r < 110) & (g < 130),
             'black': (r < 70) & (g < 70) & (b < 70)}
    cols = np.arange(98, 762)
    out = {}
    for k, m in masks.items():
        m = m & ~leg
        m[:14, :] = False
        m[486:, :] = False
        cen = _centres(m, cols)
        w = 5 if k == 'blue' else 3
        out[k] = [10 ** (ky * _read(cols, cen, (T / 1e3 - bx) / kx, w) + by) for T in T_FIG8]
    print('FIG8 = (  # (T keV, P_fus, P_brem(T_e = T), P_brem(T_e self-consistent))')
    for i, T in enumerate(T_FIG8):
        print(f'    ({T:.0f}., {out["red"][i]:.4g}, {out["black"][i]:.4g}, {out["blue"][i]:.4g}),')
    print(')')


def fig3(path):
    """Fig. 3: <sigma v> of the Wang parameterization with the 4.7 MeV term (red),
    1e-22 m^3/s, linear ordinate."""
    r, g, b = _load(path)
    gx = np.array([102, 137, 172, 207, 241, 276, 311, 345.5, 381, 415, 450.5, 485, 520, 555,
                   589.5, 625, 659, 694, 729])
    kx, bx, ex = _line(gx, 0.05 * np.arange(1, 20))
    gy = np.array([490, 454, 417, 380, 344, 307, 271, 234, 197, 161, 124, 87.5, 51, 14])
    ky, by, ey = _line(gy, 0.5 * np.arange(0, 14))
    print(f'Fig. 3: {1/kx:.2f} px/MeV (max residual {1e3*ex:.2f} keV); {-1/ky:.2f} px per '
          f'1e-22 m^3/s (max residual {ey:.4f})')
    leg = np.zeros(r.shape, bool)
    leg[290:485, 375:730] = True
    red = (r > 200) & (g < 80) & (b < 80) & ~leg
    cols = np.arange(70, 762)
    cen = _centres(red, cols)
    vals = [ky * _read(cols, cen, (T / 1e3 - bx) / kx, 3) + by for T in T_FIG3]
    print('FIG3 = (  # (T keV, <sigma v> 1e-22 m^3/s)')
    print('    ' + ', '.join(f'({T:.0f}., {v:.4g})' for T, v in zip(T_FIG3, vals)))
    print(')')


def fig9(path):
    """Fig. 9: P_fusion/P_brem of the Wang (red), Tentori-Belloni (orange dashed) and Nevins-Swain
    (brown dash-dot) curves at T_FIG9, blank behind the legend, and their peaks."""
    r, g, b = _load(path)
    gx = np.array([119, 158, 196, 235, 274, 312, 351, 389.5, 428, 467, 505.5, 544, 583, 621,
                   660, 699, 737])
    kx, bx, ex = _line(gx, 0.10 + 0.02 * np.arange(1, 18))
    gy = np.array([26, 50.5, 75, 99, 123, 171, 195, 220, 244, 268, 292, 316.5, 340, 364.5, 389,
                   413, 437, 461])
    vy = np.array([1.25, 1.20, 1.15, 1.10, 1.05, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
                   0.55, 0.50, 0.45, 0.40, 0.35])
    ky, by, ey = _line(gy, vy)
    print(f'Fig. 9: {1/kx:.2f} px/MeV (max residual {1e3*ex:.2f} keV); {-1/ky:.2f} px/unit '
          f'(max residual {ey:.4f})')
    leg = np.zeros(r.shape, bool)
    leg[245:487, 225:757] = True
    masks = {'wang': ((r > 200) & (g < 80) & (b < 80), 3),
             'TB': ((r > 235) & (g > 95) & (g < 150) & (b < 40), 6),
             'NS': ((abs(r - 150) < 25) & (abs(g - 97) < 25) & (abs(b - 45) < 30), 6)}
    cols = np.arange(84, 754)
    peaks = []
    for k, (m, w) in masks.items():
        m = m & ~leg
        m[:5, :] = False
        m[484:, :] = False
        cen = _centres(m, cols)
        good = cols[~np.isnan(cen)]
        v = np.array([ky * _read(cols, cen, c, w) + by for c in good])
        i = int(np.nanargmax(v))
        peaks.append(f"'{k}': ({1e3 * (kx * good[i] + bx):.0f}., {v[i]:.3f})")
        curve = [(T, ky * _read(cols, cen, (T / 1e3 - bx) / kx, w) + by) for T in T_FIG9]
        print(f"FIG9['{k}'] = (" + ', '.join(f'({T:.0f}., {x:.3f})' for T, x in curve if np.isfinite(x)) + ')')
    print('FIG9_PEAKS = {' + ', '.join(peaks) + '}  # cross section: (T keV, peak P_fus/P_brem)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fig3', required=True)
    ap.add_argument('--fig8', required=True)
    ap.add_argument('--fig9', required=True)
    a = ap.parse_args()
    fig3(a.fig3)
    fig8(a.fig8)
    fig9(a.fig9)


if __name__ == '__main__':
    main()

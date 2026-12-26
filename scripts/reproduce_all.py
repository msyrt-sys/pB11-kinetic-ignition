#!/usr/bin/env python3
"""
reproduce_all.py — runs the tests and every calculation of the paper and draws the figures.
The last step compares the numbers in docs/manuscript.tex with the new results. It is
left out with --skip-tests and if --out names another directory than figures/.
The three programs in validation/ are not run again; validation_agreement.py and
test_model.py read their stored results.

Each script writes its results to figures/*.csv; figures.py draws from these files. The
output of the scripts is kept in figures/logs/. The run stops at the first error.

Usage: python reproduce_all.py [--jobs N] [--out DIR] [--skip-tests]
"""
import argparse
import os
import subprocess
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_THIS, '..'))

# (script, accepts --jobs)
SCRIPTS = (
    ('cross_section_table.py', False),      # sigma, S and reactivities
    ('margin_ledger.py', False),            # pure-fuel margins, attribution, thresholds
    ('brems_crosscheck.py', False),         # bremsstrahlung formulas
    ('alpha_margin.py', True),              # margins with alphas, steady burn
    ('published_margins.py', False),        # other published power balances
    ('wang_diagnostic.py', False),          # Wang et al., Figs. 3, 8 and 9
    ('alpha_p_scattering.py', False),       # p-4He elastic scattering
    ('kinetic_factor.py', True),            # proton distribution
    ('putvinski_factor.py', False),         # printed kinetic model of Putvinski et al.
    ('pulsed_0d_model.py', True),           # pulsed model
    ('radial_1d_model.py', False),          # radial model
    ('validation_agreement.py', False),     # comparison with the programs in validation/
    ('figures.py', False),                  # all figures
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--out', default=os.path.join(_ROOT, 'figures'))
    ap.add_argument('--skip-tests', action='store_true')
    a = ap.parse_args()
    logs = os.path.join(a.out, 'logs')
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    jobs = [] if a.skip_tests else [(os.path.join(_ROOT, 'tests', 'test_model.py'), [])]
    jobs += [(os.path.join(_THIS, s), ['--out', a.out] + (['--jobs', str(a.jobs)] if parallel else []))
             for s, parallel in SCRIPTS]
    if not a.skip_tests:
        if os.path.samefile(a.out, os.path.join(_ROOT, 'figures')):
            jobs.append((os.path.join(_ROOT, 'tests', 'test_manuscript.py'), []))
        else:
            print('  test_manuscript.py reads figures/ and is not run with --out')
    start = time.time()
    for path, options in jobs:
        name, t = os.path.basename(path), time.time()
        with open(os.path.join(logs, name.replace('.py', '.log')), 'w', encoding='utf-8') as fh:
            code = subprocess.call([sys.executable, path] + options, stdout=fh, stderr=subprocess.STDOUT, env=env)
        print(f'  {name:<26} {time.time() - t:7.1f} s   {"ok" if code == 0 else f"exit code {code}"}', flush=True)
        if code:
            sys.exit(f'{name} failed, see {fh.name}')
    print(f'  finished in {(time.time() - start) / 60.0:.1f} min')


if __name__ == '__main__':
    main()

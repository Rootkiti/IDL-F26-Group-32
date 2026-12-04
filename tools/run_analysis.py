"""Run notebooks/04_analysis.ipynb without Jupyter and print its tables.

    python tools/run_analysis.py

The tables and figures are written to results/analysis/, exactly as when the notebook is run in Jupyter.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # Windows consoles default to cp1252
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / 'notebooks')
plt.show = lambda *args, **kwargs: plt.close('all')
pd.set_option('display.width', 220, 'display.max_columns', 40, 'display.max_rows', 200)


def display(obj):
    print(obj.to_string() if hasattr(obj, 'to_string') else obj)
    print()


notebook = json.loads((ROOT / 'notebooks' / '04_analysis.ipynb').read_text(encoding='utf-8'))
namespace = {'__name__': '__main__', 'display': display}
for cell in notebook['cells']:
    if cell['cell_type'] == 'markdown':
        heading = next((line for line in cell['source'] if line.startswith('#')), None)
        if heading:
            print('\n' + '=' * 100 + '\n' + heading.strip() + '\n' + '=' * 100)
        continue
    source = ''.join(cell['source'])
    lines = source.rstrip().split('\n')
    # Like Jupyter, show the value of a final bare expression
    last = lines[-1]
    if last and not last.startswith((' ', '\t', '#')) and '=' not in last.split('(')[0] and not last.startswith(
            ('import', 'from', 'for', 'if', 'print', 'display', 'raise', 'del', 'save(')):
        lines[-1] = f'display({last})'
    elif last.startswith('save(') or last.endswith('.round(2)') or last.endswith('.round(1)'):
        lines[-1] = f'display({last})'
    try:
        exec(compile('\n'.join(lines), '04_analysis', 'exec'), namespace)
    except SystemExit as stop:
        print('Stopped:', stop)
        sys.exit(1)
print('\nAll tables and figures are in', ROOT / 'results' / 'analysis')

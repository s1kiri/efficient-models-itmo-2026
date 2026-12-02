"""Plot complete measured latency distributions from the matched XNNPACK experiment."""
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.deps/submission-work/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter, MultipleLocator
import numpy as np

DATA = ROOT / 'results/final'
ASSETS = ROOT / 'docs/assets'
COLORS = {'fp32': '#25221F', 'int8': '#AE432B'}


def load_measurements():
    phone = json.loads((DATA / 'iphone/report.json').read_text())
    runs = [('Mac', i, DATA / f'mac-xnnpack/repeat-{i}/report.json') for i in range(1, 4)]
    runs.append(('iPhone', 1, DATA / 'iphone/report.json'))
    rows = []
    for device, process, path in runs:
        report = json.loads(path.read_text())
        assert report['manifest'] == phone['manifest']
        assert report['buildConfiguration'] == 'Release' and not report['lowPowerMode']
        for variant in COLORS:
            measured = [x for x in report['trace'] if x['phase'] == 'inference' and x['variant'] == variant]
            assert [x['wallMS'] for x in measured] == report[variant]['samplesMS']
            assert len(measured) == 60
            for entry in measured:
                assert math.isfinite(entry['wallMS']) and entry['wallMS'] > 0
                rows.append({'device': device, 'process': process, 'variant': variant,
                             'iteration': entry['iteration'], 'input': entry['sample'],
                             'wall_ms': entry['wallMS'], 'source': str(path.relative_to(ROOT))})
    assert len(rows) == 480
    return rows


def main():
    rows = load_measurements()
    values = {(device, variant): np.array([r['wall_ms'] for r in rows
                if r['device'] == device and r['variant'] == variant])
              for device in ('Mac', 'iPhone') for variant in COLORS}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'figure.facecolor': 'white'})
    bin_width = 5
    low = math.floor(min(r['wall_ms'] for r in rows) / 10) * 10 - 10
    high = math.ceil(max(r['wall_ms'] for r in rows) / 10) * 10
    bins = np.arange(low, high + bin_width, bin_width)
    counts = {}
    for key, vals in values.items():
        counts[key], _ = np.histogram(vals, bins)
        assert counts[key].sum() == len(vals)  # No clipped or dropped tail observations.
    max_percent = max((c / len(values[k]) * 100).max() for k, c in counts.items())
    y_max = math.ceil((max_percent + 5) / 10) * 10

    figures = []
    for cumulative in (False, True):
        fig, axes = plt.subplots(2, 1, figsize=(11.6, 6.7), sharex=True)
        for ax, device in zip(axes, ('Mac', 'iPhone')):
            n = len(values[(device, 'fp32')])
            ax.set_title(f'{device} · {n} вызовов на вариант' +
                         (' · 3 процесса × 60' if device == 'Mac' else ' · 1 сессия × 60'),
                         loc='left', fontsize=13, fontweight='bold', pad=10)
            for variant, color in COLORS.items():
                vals = values[(device, variant)]
                if cumulative:
                    ordered = np.sort(vals)
                    # Empirical CDF: no KDE, fitted curve, or interpolation of the distribution.
                    xx = np.r_[low, ordered, high]
                    yy = np.r_[0, np.arange(1, len(vals) + 1) / len(vals) * 100, 100]
                    ax.step(xx, yy, where='post', color=color, lw=2, label=variant.upper())
                else:
                    percentages = counts[(device, variant)] / len(vals) * 100
                    ax.stairs(percentages, bins, baseline=0, color=color, fill=True, alpha=.28)
                    ax.stairs(percentages, bins, baseline=0, color=color, lw=1.5, label=variant.upper())
            ax.set_xlim(low, high)
            ax.set_ylim(0, 103 if cumulative else y_max)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.yaxis.set_major_locator(MultipleLocator(25 if cumulative else 20))
            ax.xaxis.set_major_locator(MultipleLocator(20))
            ax.set_ylabel('Доля вызовов ≤ x' if cumulative else 'Доля вызовов в интервале')
            ax.grid(axis='y', alpha=.16)
            ax.set_axisbelow(True)
            ax.legend(frameon=False, loc='lower right' if cumulative else 'upper right', ncol=2)
        axes[-1].set_xlabel('Время одного forward, мс')
        fig.suptitle('Распределение задержки · одинаковые .pte и XNNPACK CPU',
                     x=.11, ha='left', fontsize=16, fontweight='bold')
        explanation = ('Эмпирическая CDF: высота кривой показывает, какая доля вызовов уложилась в x мс.'
                       if cumulative else
                       'Интервалы по 5 мс. Проценты считаются отдельно для каждой модели на каждом устройстве.')
        fig.text(.11, .047, explanation, fontsize=9, color='#655F56')
        fig.text(.11, .022, 'Все 480 измерений, без прогревов и удаления выбросов. Два фиксированных входа, повторные вызовы.',
                 fontsize=9, color='#655F56')
        fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.14, hspace=.45)
        stem = 'latency-ecdf' if cumulative else 'latency-distribution'
        fig.savefig(ASSETS / f'{stem}.png', dpi=180)
        fig.savefig(ASSETS / f'{stem}.svg')
        figures.append(fig)
    pdf = ROOT / 'docs/latency-distribution.pdf'
    with PdfPages(pdf) as book:
        for fig in figures: book.savefig(fig)
        book.infodict().update(Title='Распределение задержки Paprika FP32 / INT8',
                              Author='Кирилл Сидорский, Илья Маршев')
    for fig in figures: plt.close(fig)
    csv_path = ROOT / 'docs/latency-distribution.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for key, vals in values.items():
        print(f'{key}: n={len(vals)}, min={vals.min():.3f}, max={vals.max():.3f} ms')
    print(pdf)


if __name__ == '__main__':
    main()

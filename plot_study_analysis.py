"""Human-readable report and optional scientific plots; no model/test inference."""
from pathlib import Path
import statistics

import numpy as np


def write_report(folder, report, classes):
    lines = ['АНАЛИЗ FINAL V2', '',
        '18 test-моделей; 15 LoRA best; 792 матрицы обновлений.',
        'Seed42/43/44; 25250 одних и тех же test-изображений на модель.',
        'Среднее ± sample SD (ddof=1). SD — не доверительный интервал.', '',
        'Метод | accuracy % | macro-F1 % | cross entropy | LoRA params | test pipeline sec']
    for name, row in report['methods'].items():
        a, f, ce, time = (row[k] for k in ('accuracy', 'macro_f1', 'test_cross_entropy', 'test_pipeline_seconds'))
        lines.append(f'{name} | {a["mean"]*100:.4f} ± {a["sample_std"]*100:.4f} | '
            f'{f["mean"]*100:.4f} ± {f["sample_std"]*100:.4f} | {ce["mean"]:.5f} | '
            f'{row["lora_parameters"]} | {time["mean"]:.2f} ± {time["sample_std"]:.2f}')
    lines += ['', 'НОРМЫ ΔW',
        'R = ||ΔW||F / ||Wbase||F; ΔW = (alpha/r) BA, CPU FP32.',
        'Группы: sqrt(sum ||ΔW||F² / sum ||Wbase||F²), только активные target-матрицы.',
        'Classifier исключён. Квадраты суммируются в FP64.',
        'Метод | Attention R % | MLP R % | все активные R %']
    for name, row in report['methods'].items():
        if name == 'LP':
            continue
        cells = []
        for group in ('attention', 'mlp', 'all_active'):
            norm = row['norms'].get(group)
            cells.append(f'{norm["mean"]*100:.4f} ± {norm["sample_std"]*100:.4f}' if norm else 'нет адаптеров')
        lines.append(name+' | '+' | '.join(cells))
    lines += ['', 'ПАРНЫЕ СРАВНЕНИЯ',
        'Разность left−right в п.п.; bootstrap 5000, class-stratified, seed2026.',
        'Общие индексы; разность correct сначала усреднена по трём seed для каждого изображения.',
        '95% percentile CI условен на этих обученных seed; интервалы описательные, без совместного покрытия.',
        '18 exact two-sided McNemar; Holm применяется один раз ко всей семье18.',
        'Серия | пара | разности seed42/43/44 | mean | bootstrap95 | значимые seed после Holm']
    for pair in report['paired_comparisons']:
        diff, interval = pair['difference_pp'], pair['bootstrap_percentile95_pp']
        values = ', '.join(f'{v:+.4f}' for v in diff['values'])
        lines.append(f'{pair["series"]} | {pair["left"]}−{pair["right"]} | {values} | '
            f'{diff["mean"]:+.4f} | [{interval[0]:+.4f}, {interval[1]:+.4f}] | '
            f'{pair["holm_significant_seeds"]}')
    lines += ['', 'ОПИСАТЕЛЬНЫЕ РАЗНОСТИ К LP (без дополнительных p-values)']
    for row in report['lp_descriptive_differences']:
        lines.append(f'{row["config"]}−LP: {row["difference_pp"]["mean"]:+.4f} п.п.')
    lines += ['', 'КЛАССЫ: 5 с минимальным средним recall для каждого метода']
    for name in report['methods']:
        worst = sorted((r for r in classes if r['config'] == name), key=lambda r: (r['recall_mean'], r['class_id']))[:5]
        lines.append(name+': '+', '.join(f'{r["class_name"]} {100*r["recall_mean"]:.2f}%' for r in worst))
    lines += ['', 'ЗАТРАТЫ ОБУЧЕНИЯ (реальные GPU, полные10 эпох, НЕ только до best)']
    for seed in (42, 43, 44):
        rows = [r for r in report['runs'] if r['seed'] == seed]
        lines.append(f'Seed{seed}: {rows[0]["train_gpu"]}, {rows[0]["train_platform"]}')
        for row in rows:
            lines.append(f'  {row["config"]}: train-job {row["wall_train_job_seconds"]/60:.2f} min, '
                f'peak allocated/reserved {row["train_peak_allocated_gib"]:.3f}/'
                f'{row["train_peak_reserved_gib"]:.3f} GiB, best epoch {row["best_epoch"]}, '
                f'weights {row["weight_bytes"]/1e6:.3f} MB')
    lines += ['', 'ИНТЕРПРЕТАЦИЯ И ОГРАНИЧЕНИЯ']
    lines.extend(report['limitations'])
    lines += ['', 'Методика:']+list(report['sources'].values())
    (folder/'report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def plot_results(folder, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'figure.dpi': 150})
    colors = {'A-iso':'#2274a5', 'M-iso':'#e78a21', 'B-iso':'#7c52a1',
              'A-16':'#2274a5', 'B-16':'#7c52a1', 'LP':'#666666'}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, layout='constrained')
    for ax, (series, methods) in zip(axes, [('iso',['LP','A-iso','M-iso','B-iso']),
                                          ('rank16',['LP','A-16','M-iso','B-16'])]):
        for i, name in enumerate(methods):
            row = report['methods'][name]['accuracy']
            ax.errorbar(i, row['mean']*100, yerr=row['sample_std']*100, fmt='o',
                        color=colors[name], capsize=5, markersize=7)
            ax.scatter(i+np.array([-.13, 0, .13]), np.asarray(row['values'])*100,
                       color=colors[name], alpha=.45, s=16)
        ax.set(xticks=range(len(methods)), xticklabels=methods, title=series,
               ylabel='Test accuracy (%)')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Food101: mean ± sample SD across 3 seeds (dots = individual seeds)')
    fig.savefig(folder/'test-accuracy.png'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    for ax, series in zip(axes, ('iso','rank16')):
        rows = [r for r in report['paired_comparisons'] if r['series'] == series]
        for i, row in enumerate(rows):
            value = row['difference_pp']['mean']
            lo, hi = row['bootstrap_percentile95_pp']
            ax.plot([lo, hi], [i, i], color='#2274a5', lw=2)
            ax.scatter([value],[i],color='#2274a5',s=35)
        ax.axvline(0, color='gray', linestyle='--', lw=1)
        ax.set(yticks=range(3), yticklabels=[r['left']+' − '+r['right'] for r in rows],
               xlabel='Accuracy difference (percentage points)', title=series)
        ax.invert_yaxis(); ax.grid(axis='x', alpha=.2)
    fig.suptitle('Paired class-stratified bootstrap 95% intervals\nConditional on 3 trained seeds; descriptive, no simultaneous coverage')
    fig.savefig(folder/'paired-effects.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout='constrained')
    names = [name for name in report['methods'] if name != 'LP']
    for offset, group, color in [(-.18,'attention','#2274a5'),(.18,'mlp','#e78a21')]:
        for i, name in enumerate(names):
            row = report['methods'][name]['norms'].get(group)
            if row:
                ax.bar(i+offset,row['mean']*100,.34,color=color,label=group if i == 2 else None)
                ax.errorbar(i+offset,row['mean']*100,yerr=row['sample_std']*100,
                            fmt='none',color='black',capsize=3)
    ax.set(xticks=range(len(names)),xticklabels=names,ylabel='Relative update norm R (%)',
           title='Best LoRA updates: grouped Frobenius ratio, mean ± sample SD')
    ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.savefig(folder/'update-norms.png'); plt.close(fig)
    suffixes = ['attention.attention.query','attention.attention.key','attention.attention.value',
                'attention.output.dense','intermediate.dense','output.dense']
    heatmaps = []
    for name in ('B-iso','B-16'):
        rows = next(r for r in report['norms'] if r['config'] == name and r['seed'] == 42)['matrices']
        lookup = {r['name']:r['relative_frobenius']*100 for r in rows}
        heatmaps.append(np.array([[lookup[f'vit.encoder.layer.{i}.'+s] for s in suffixes] for i in range(12)]))
    fig, axes = plt.subplots(1,2,figsize=(10,6.5),sharey=True,layout='constrained')
    maximum = max(float(h.max()) for h in heatmaps)
    for ax, name, heatmap in zip(axes,('B-iso','B-16'),heatmaps):
        im = ax.imshow(heatmap,vmin=0,vmax=maximum,cmap='viridis',aspect='auto')
        ax.set(xticks=range(6),xticklabels=['Q','K','V','Attn out','MLP up','MLP down'],
               yticks=range(12),ylabel='Transformer layer',title=name+' · seed42')
        ax.tick_params(axis='x',rotation=45)
    fig.colorbar(im,ax=list(axes),label='Relative Frobenius update (%)')
    fig.suptitle('Predeclared Both heatmaps: same color scale, classifier excluded')
    fig.savefig(folder/'both-update-heatmaps-seed42.png'); plt.close(fig)

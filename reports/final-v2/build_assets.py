"""Build report tables/figures directly from sealed v2 evidence; no new inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from file_utils import file_hash

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE/'figures'
NAMES = ['LP','A-iso','M-iso','B-iso','A-16','B-16']
COLORS = {'LP':'#555555','A-iso':'#277da1','M-iso':'#e58a25','B-iso':'#7a5195',
          'A-16':'#277da1','B-16':'#7a5195'}


def read(path): return json.loads((ROOT/path).read_text())
def number(value, digits=3): return f'{value:.{digits}f}'.replace('.', '{,}')
def pm(stats, multiplier=1, digits=3):
    return '$'+number(stats['mean']*multiplier,digits)+r'\pm'+number(stats['sample_std']*multiplier,digits)+'$'
def integer(value): return f'{value:,}'.replace(',', r'\,')
def esc(value): return str(value).replace('_',r'\_')


def table(headers, rows, alignment=None):
    alignment = alignment or 'l'+'r'*(len(headers)-1)
    return '\n'.join([r'\begingroup\small\setlength{\tabcolsep}{5pt}',
        r'\begin{tabular}{'+alignment+'}',r'\toprule',
        ' & '.join(headers)+r' \\',r'\midrule',
        *[' & '.join(row)+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',r'\endgroup'])


def save(fig, name):
    fig.savefig(FIG/(name+'.pdf'), bbox_inches='tight', metadata={'Creator':'build_assets.py; frozen v2 evidence'})
    fig.savefig(FIG/(name+'.png'), bbox_inches='tight', dpi=180)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    folder=ROOT/'artifacts/analysis-v2/final-analysis-v2'
    sealed=read('artifacts/analysis-v2/final-analysis-v2/checksums.json')
    for name,info in sealed['files'].items():
        assert file_hash(folder/name)==info['sha256']
    index=read('artifacts/analysis-v2/final-analysis-v2/input-index.json')
    for name,info in index.items(): assert file_hash(ROOT/name)==info['sha256']
    analysis=read('artifacts/analysis-v2/final-analysis-v2/analysis.json')
    training=read('artifacts/analysis-v2/final-training-audit-v2.json')
    selection=read('artifacts/analysis-v2/selected-lrs-v2.json')
    plan=read('final-runs-v2.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    macros={}
    rows=[]
    for name in NAMES:
        c=plan['common']['configurations'][name]
        lr=selection['selected'][name]['lr']
        rows.append([name, str(c['r_attn'])+'/'+str(c['r_mlp']),integer(c['lora_parameters']),
                     integer(c['trainable_parameters']), '$'+number(lr,3)+'$'])
    macros['ConfigurationTable']=table(['Метод',r'$r_A/r_M$','LoRA-параметры','С головой','LR'],rows)
    rows=[]
    for name in NAMES:
        m=analysis['methods'][name]
        delta = 100*(m['accuracy']['mean']-analysis['methods']['LP']['accuracy']['mean'])
        rows.append([name,pm(m['accuracy'],100), '$'+number(delta,2)+'$',
                     pm(m['macro_f1'],100),pm(m['test_cross_entropy'],digits=4)])
    macros['ResultsTable']=table(['Метод',r'Accuracy, \%',r'$\Delta_{\rm LP}$, п.п.',
                                  r'Macro-F1, \%','Cross-entropy'],rows)
    rows=[]
    for name in NAMES[1:]:
        n=analysis['methods'][name]['norms']
        rows.append([name,*[pm(n[g],100) if g in n else '---' for g in ('attention','mlp','all_active')]])
    macros['NormTable']=table(['Метод',r'$R_A$, \%',r'$R_M$, \%',r'$R_{\rm active}$, \%'],rows)
    rows=[]
    for pair in analysis['paired_comparisons']:
        lo,hi=pair['bootstrap_percentile95_pp']
        rows.append([pair['series'],pair['left']+'$-$'+pair['right'],
            '$'+number(pair['difference_pp']['mean'])+'$',
            '$['+number(lo)+r';\ '+number(hi)+']$',
            ', '.join(map(str,pair['holm_significant_seeds'])) or '---'])
    macros['PairedTable']=table(['Серия','Пара',r'$\Delta$, п.п.',r'Bootstrap 95\%, п.п.','Holm: seed'],rows,'llrrl')
    rows=[]
    for name in NAMES:
        runs=sorted([r for r in analysis['runs'] if r['config']==name],key=lambda r:r['seed'])
        rows.append([name,*['$'+number(r['accuracy']*100)+'$' for r in runs],
                     '/'.join(str(r['best_epoch']) for r in runs)])
    macros['SeedTable']=table(['Метод','Seed 42','Seed 43','Seed 44','Best epoch 42/43/44'],rows)
    rows=[]
    for name in NAMES:
        trials=sorted([r for r in selection['trials'] if r['run']['config']==name],key=lambda r:r['run']['lr'])
        cells=[]
        for trial in trials:
            if trial['status']['status']=='valid':
                value='$'+number(trial['metrics']['val_accuracy']*100,2)+'$'
                if trial['run']['lr']==selection['selected'][name]['lr']: value=r'\underline{'+value+'}'
            else:value='NV'
            cells.append(value)
        rows.append([name,*cells])
    macros['LRTable']=table(['Метод',r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$',r'$3\cdot10^{-2}$'],rows)
    rows=[]
    for name in NAMES:
        runs=[r for r in analysis['runs'] if r['config']==name]
        local=[r for r in runs if r['seed'] in (43,44)]
        remote=next(r for r in runs if r['seed']==42)
        rows.append([name,'$'+number(statistics.mean(r['wall_train_job_seconds']/60 for r in local),2)+'$',
            '$'+number(remote['wall_train_job_seconds']/60,2)+'$',
            '$'+number(statistics.mean(r['train_peak_allocated_gib'] for r in local),3)+'$',
            '$'+number(analysis['methods'][name]['test_pipeline_seconds']['mean'],2)+'$',
            '$'+number(statistics.mean(r['weight_bytes']/1e6 for r in runs),3)+'$'])
    macros['ResourceTable']=table(['Метод',r'\shortstack{Train, мин\\3060}',
        r'\shortstack{Train, мин\\4070 Ti}',r'\shortstack{Train peak\\3060, GiB}',
        r'\shortstack{Test, с\\3060}',r'\shortstack{Веса\\MB}'],rows)
    rows=[]
    for row in analysis['mcnemar_holm']:
        p=lambda v: '$'+number(v,6)+'$' if v>=.000001 else '$'+f'{v:.2e}'.replace('e-',r'\cdot10^{-')+'}$'
        rows.append([row['series'],row['left']+'$-$'+row['right'],str(row['seed']),
            str(row['left_only_correct']),str(row['right_only_correct']),p(row['p_exact']),p(row['p_holm'])])
    macros['McNemarTable']=table(['Серия','Пара','Seed',r'$b$',r'$c$',r'$p$',r'$p_{\rm Holm}$'],rows,'lllrrrr')
    rows=[]
    classes=[]
    import csv
    with (folder/'per-class-summary.csv').open() as stream: classes=list(csv.DictReader(stream))
    for name in NAMES:
        worst=sorted((r for r in classes if r['config']==name),key=lambda r:float(r['recall_mean']))[:3]
        rows.append([name,*[esc(r['class_name'])+' '+number(float(r['recall_mean'])*100,1).replace('{,}',',')+r'\%' for r in worst]])
    macros['ClassTable']=table(['Метод','Класс 1','Класс 2','Класс 3'],rows,'llll')
    slash=chr(92)
    (HERE/'tables.tex').write_text('\n\n'.join(slash+'newcommand{'+slash+name+'}{%\n'+body+'\n}' for name,body in macros.items())+'\n')

    fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True,layout='constrained')
    for ax,(series,methods) in zip(axes,[('Равные параметры',['LP','A-iso','M-iso','B-iso']),
                                      ('Ранг 16',['LP','A-16','M-iso','B-16'])]):
        for i,name in enumerate(methods):
            row=analysis['methods'][name]['accuracy']
            ax.errorbar(i,row['mean']*100,yerr=row['sample_std']*100,fmt='o',color=COLORS[name],capsize=4)
            ax.scatter(i+np.array([-.12,0,.12]),np.asarray(row['values'])*100,s=16,color=COLORS[name],alpha=.5)
        ax.set(xticks=range(4),xticklabels=methods,title=series,ylabel='Test accuracy, %');ax.grid(axis='y',alpha=.2)
    save(fig,'test-accuracy')
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,series,title in zip(axes,['iso','rank16'],['Равные параметры','Ранг 16']):
        rows=[p for p in analysis['paired_comparisons'] if p['series']==series]
        for i,p in enumerate(rows):
            ax.plot(p['bootstrap_percentile95_pp'],[i,i],lw=2,color='#277da1')
            ax.scatter([p['difference_pp']['mean']],[i],color='#277da1',s=28)
        ax.set(yticks=range(3),yticklabels=[r['left']+' − '+r['right'] for r in rows],
            xlabel='Разность accuracy, п.п.',title=title)
        ax.axvline(0,color='gray',lw=1,ls='--');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'paired-effects')
    fig,axes=plt.subplots(3,2,figsize=(8.5,8.5),layout='constrained')
    for ax,name in zip(axes.flat,NAMES):
        for style,seed in zip(['-', '--', ':'],[42,43,44]):
            r=next(r for r in training['runs'] if r['run']['config']==name and r['run']['seed']==seed)
            curve=r['validation_curve']
            ax.plot([h['step'] for h in curve],[h['eval_accuracy']*100 for h in curve],style,
                    color=COLORS[name],label='seed '+str(seed),lw=1.5)
            best=curve[r['metrics']['best_epoch']-1]
            ax.scatter([best['step']],[best['eval_accuracy']*100],marker='x',color='black',s=20)
        ax.set(title=name,xlabel='Шаг оптимизатора',ylabel='Val accuracy, %',xticks=[36,180,360])
        ax.grid(alpha=.15);ax.legend(fontsize=9,loc='lower right')
    save(fig,'final-validation')
    fig,axes=plt.subplots(3,2,figsize=(8.5,8.5),layout='constrained')
    for ax,name in zip(axes.flat,NAMES):
        r=next(r for r in training['runs'] if r['run']['config']==name and r['run']['seed']==42)
        history=json.loads((ROOT/r['path']/'history.json').read_text())
        logs=[h for h in history if 'loss' in h]
        values=np.asarray([h['loss'] for h in logs]); kernel=np.ones(10)/10
        ax.plot([h['step'] for h in logs][9:],np.convolve(values,kernel,mode='valid'),color='#277da1',label='Train, среднее 10 шагов')
        curve=r['validation_curve']
        ax.plot([h['step'] for h in curve],[h['eval_loss'] for h in curve],'-o',color='#e58a25',markersize=2,label='Validation')
        ax.set(title=name,xlabel='Шаг оптимизатора',ylabel='Cross-entropy',xticks=[36,180,360])
        ax.grid(alpha=.15);ax.legend(fontsize=9)
    save(fig,'train-validation-loss')
    fig,axes=plt.subplots(3,2,figsize=(8.5,7),layout='constrained')
    for ax,name in zip(axes.flat,NAMES):
        for color,lr in zip(['#888888','#277da1','#e58a25','#7a5195'],plan['common']['lr_grid']):
            trial=next(r for r in selection['trials'] if r['run']['config']==name and r['run']['lr']==lr)
            history=json.loads((ROOT/trial['path']/'history.json').read_text())
            h=[v for v in history if 'eval_accuracy' in v]
            if h:ax.plot([v['epoch'] for v in h],[v['eval_accuracy']*100 for v in h],color=color,label=f'LR={lr:g}')
            if trial['status']['status']!='valid': ax.text(.03,.12,'LR=0,03: NV',transform=ax.transAxes,fontsize=9,color='#7a5195')
        ax.set(title=name,xlabel='Эпоха',ylabel='Val accuracy, %',xticks=[1,5,10]);ax.grid(alpha=.15);ax.legend(fontsize=8,loc='lower right')
    save(fig,'lr-validation')
    suffixes=['attention.attention.query','attention.attention.key','attention.attention.value',
              'attention.output.dense','intermediate.dense','output.dense']
    arrays=[]
    for name in ('B-iso','B-16'):
        rows=next(n for n in analysis['norms'] if n['config']==name and n['seed']==42)['matrices']
        lookup={r['name']:r['relative_frobenius']*100 for r in rows}
        arrays.append(np.array([[lookup[f'vit.encoder.layer.{i}.'+s] for s in suffixes] for i in range(12)]))
    fig,axes=plt.subplots(1,2,figsize=(8,5.5),sharey=True,layout='constrained')
    for ax,name,array in zip(axes,['B-iso','B-16'],arrays):
        im=ax.imshow(array,vmin=0,vmax=max(float(a.max()) for a in arrays),cmap='viridis',aspect='auto')
        ax.set(xticks=range(6),xticklabels=['Q','K','V','O','MLP 1','MLP 2'],yticks=range(12),ylabel='Блок ViT',title=name+' · seed 42')
    fig.colorbar(im,ax=list(axes),label='Относительная норма ΔW, %')
    save(fig,'both-heatmaps')
    evidence={'analysis_checksums_sha256':file_hash(folder/'checksums.json'),
        'analysis_json_sha256':file_hash(folder/'analysis.json'),
        'training_audit_sha256':file_hash(ROOT/'artifacts/analysis-v2/final-training-audit-v2.json'),
        'lr_selection_sha256':file_hash(ROOT/'artifacts/analysis-v2/selected-lrs-v2.json'),
        'final_plan_hash':plan['plan_hash'],'models':18,'lora_models':15,'norm_matrices':792,
        'test_rows_per_model':25250,'final_updates':sum(r['metrics']['applied_steps'] for r in training['runs']),
        'best_at_epoch10':sum(r['metrics']['best_epoch']==10 for r in training['runs']),
        'lr_outcomes':dict(Counter(r['status']['status'] for r in selection['trials'])),
        'hypothesis_note':'No directional winner prediction was recorded in the pre-test protocol.',
        'contribution_note':'Detailed contribution table in report.tex; five full-name fields left blank.'}
    (HERE/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))


if __name__=='__main__': main()

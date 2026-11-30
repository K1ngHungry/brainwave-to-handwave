"""Validation-only motion realism report for label-conditioned DCT generators."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import CLASS_NAMES,MOTION_HZ
from .dct_oracle import frame_flow_weights
from .dct_oracle_experiment import rank,stage_pass
from .joint_learning import save_weights,write_json


def make_report(root):
    root=Path(root)
    config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    result=json.loads((root/'results.json').read_text(encoding='utf-8'))
    refs=json.loads((root/'references.json').read_text(encoding='utf-8'))
    chosen=result['selection']
    # Package both useful references so they are independently reviewable and
    # usable without the training archive or an EEG encoder.
    initial=torch.load(root/'initial.pt',map_location='cpu',weights_only=True)
    normalization={key:initial[key].numpy() for key in ('motion_mean','motion_scale')}
    filtered={'schema':'label-frame-dct-filter-v1','class_names':list(CLASS_NAMES),
              'components':config['components'],'flow':frame_flow_weights(config['checkpoint'],normalization),
              'motion_mean':initial['motion_mean'],'motion_scale':initial['motion_scale']}
    save_weights(root/'filtered_generator.pt',filtered)
    gaussian=torch.load(root/'gaussian.pt',map_location='cpu',weights_only=True)
    gaussian.update(schema='class-gaussian-dct-v1',class_names=list(CLASS_NAMES),components=config['components'],
                    motion_mean=initial['motion_mean'],motion_scale=initial['motion_scale'])
    save_weights(root/'gaussian_generator.pt',gaussian)
    recommend_filter=rank(refs['frame_filtered'])>rank(chosen['validation'])
    recommendation='previous_flow_with_fixed_DCT_projection' if recommend_filter else chosen['variant']
    recommended_scores=refs['frame_filtered'] if recommend_filter else chosen['validation']
    recommended=filtered if recommend_filter else torch.load(root/'selected_model.pt',map_location='cpu',weights_only=True)
    save_weights(root/'recommended_generator.pt',recommended)
    items={name:refs[name] for name in (f"frame_{config['eval_steps']}",'frame_filtered','gaussian')}
    items.update({row['variant']:row['validation'] for row in result['variants']})
    summary={'scope':'label-only validation pilot; no EEG and no test evaluation',
             'selected':chosen,'stage_pass':stage_pass(chosen['validation']),
             'recommended_generator':recommendation,'recommended_validation':recommended_scores,
             'recommended_stage_pass':stage_pass(recommended_scores),
             'comparisons':items,'sampling_step_sweep':result['sampling_steps']}
    write_json(root/'summary.json',summary)
    names=list(items)
    short={f"frame_{config['eval_steps']}":'Previous flow','frame_filtered':'Output filtering',
           'gaussian':'Gaussian reference','flow':'DCT flow','spectral_4':'DCT + constraints (4)',
           'spectral_schedule':'DCT + constraints (4→20)'}
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    metrics=[('movement_macro_accuracy','Movement macro (%)',100),
             ('rest_amplitude_ratio','Rest fingertip amplitude ratio',1),
             ('movement_frequency_mae_hz','Movement fingertip frequency MAE (Hz)',1)]
    for ax,(metric,title,scale) in zip(axes,metrics,strict=True):
        values=[(s[metric] if metric in s else s['realism'][metric])*scale for s in items.values()]
        ax.bar(np.arange(len(names)),values,color=['#737c8c','#b6bfce','#8b6bb1','#2280bc','#20a28c','#dd9233'][:len(names)])
        ax.set_xticks(np.arange(len(names)),[short[n] for n in names],rotation=35,ha='right',fontsize=8)
        ax.set_ylabel(title)
        ax.grid(axis='y',alpha=.2)
        if metric=='rest_amplitude_ratio': ax.axhline(1,color='black',linestyle='--',linewidth=1)
        if metric=='movement_frequency_mae_hz': ax.axhline(2,color='black',linestyle='--',linewidth=1)
    fig.suptitle('Validation only; true class labels, no EEG; Gaussian is a fitted statistical reference')
    fig.savefig(root/'comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for row in result['variants']:
        history=json.loads((root/row['variant']/'training.json').read_text(encoding='utf-8'))['history']
        checked=[x for x in history if 'validation' in x]
        epochs=[x['epoch'] for x in checked]
        axes[0].plot(epochs,[x['validation']['movement_macro_accuracy']*100 for x in checked],label=short[row['variant']])
        axes[1].plot(epochs,[x['validation']['realism']['rest_amplitude_ratio'] for x in checked])
        axes[2].plot(epochs,[x['validation']['realism']['movement_frequency_mae_hz'] for x in checked])
    for ax,title in zip(axes,('Validation movement macro (%)','Rest amplitude ratio','Frequency MAE (Hz)'),strict=True):
        ax.set_xlabel('Epoch');ax.set_ylabel(title);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)
    with np.load(root/'selected_predictions.npz') as predictions:
        fig,axes=plt.subplots(4,1,figsize=(11,9),layout='constrained')
        t=np.arange(MOTION_HZ)/MOTION_HZ
        for label,name in enumerate(CLASS_NAMES):
            index=np.flatnonzero(predictions['labels']==label)[0]
            real=predictions['target'][index]*predictions['motion_scale']+predictions['motion_mean']
            motion=predictions['generated'][index,0]*predictions['motion_scale']+predictions['motion_mean']
            axes[label].plot(t,real[:,5]*1000,color='black',label='Measured validation example')
            axes[label].plot(t,motion[:,5]*1000,color='#1676c8',label='Independent label-conditioned draw')
            axes[label].set_title(name);axes[label].set_ylabel('Index fingertip z (mm)');axes[label].grid(alpha=.2)
        axes[0].legend(fontsize=8);axes[-1].set_xlabel('Time (s)')
        fig.suptitle('First validation clip per label and first draw; phase and individual pose are not conditioned')
        fig.savefig(root/'motion_examples.png',dpi=180);plt.close(fig)
    scores=chosen['validation']
    lines=['# Label-only DCT generator: validation pilot','',
        f"Selected neural variant: **{chosen['variant']}**, epoch {chosen['epoch']}, seed {chosen['seed']}. "
        f"New-DCT neural fingertip realism gate: **{'PASS' if summary['stage_pass'] else 'NOT PASSED'}**. "
        f"Recommended neural pipeline: **{recommendation}**, gate "
        f"**{'PASS' if summary['recommended_stage_pass'] else 'NOT PASSED'}**. The recommendation compares "
        'the new DCT candidate with the fixed-filter previous neural flow, using the same validation criteria.', '',
        'This experiment uses true action labels only. It does not evaluate EEG decoding or provide '
        'an end-to-end EEG result. Training uses repetitions 1–5; selection and the results below use '
        'repetition 6. Test repetitions 7–8 are not evaluated in this pilot. These validation outcomes '
        'are for model development, not independent confirmation.','',
        '## Design','',
        f"An orthonormal DCT-II retains {config['components']} of 30 coefficients. Coefficient mean/scale "
        'and temporal targets are fitted on training motion only. The flow generates standardized DCT '
        'coefficients, decoded to 30 frames. Its attention/time/condition trunk is transferred; coordinate '
        'input/output layers and frequency-token positions are reinitialized. The original comparison '
        'is the previous flow using true labels and its EEG-dependent latent fixed to zero.','',
        'The spectral variants apply constraints to genuine rollouts starting from noise. A frozen '
        'motion CNN supplies action supervision; the scoring logistic classifier is independent. Amplitude '
        'targets are training-only mean log physical fingertip amplitudes. Spectral targets are class means '
        'of per-window normalized, non-DC fingertip power. Spectrum matching is used for executed movements; '
        'rest is controlled by amplitude. A small quaternion-unit-norm penalty is also applied.','',
        'The fixed variant uses 4-step auxiliary rollouts. The scheduled variant uses 4, then 8, then '
        '20 steps; the selection sampler always uses the fixed evaluation step count. Base corruption '
        'noise and minibatches are paired; auxiliary noise has a separate generator.','',
        'The Gaussian reference fits a class-conditional correlated Gaussian in DCT coordinates, with '
        'correlation shrinkage and class-specific coefficient scales. It is a statistical generator, '
        'not a neural training result. It checks whether learned models outperform simple training-set '
        'distribution statistics. Output filtering is a separate no-training control.','',
        '## Selection and stage gate','',
        'The gate requires movement macro ≥95%, four-class macro ≥90%, rest fingertip amplitude ratio '
        'in [0.5,2], every movement fingertip amplitude ratio in [0.5,2], and movement fingertip frequency '
        'MAE <2 Hz. The ratios are generated/measured temporal amplitude. Eligible models are ranked '
        'by frequency/amplitude error, then pose MSE. If none passes, the best diagnostic candidate is '
        'exported and explicitly marked as not passing.','',
        'Pose MSE is secondary: a class label does not specify the participant, absolute pose or movement '
        'phase of a particular validation clip. Waveform matching is not expected from class-only generation. '
        'The gate concerns fingertip motion; palm orientation metrics remain in the full JSON and require '
        'separate assessment before claiming fully realistic hand motion.','',
        '## Validation comparison','',
        '| Variant | Movement macro | Four-class macro | Rest amplitude ratio | Frequency MAE (Hz) | Mean MSE | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name,s in items.items():
        r=s['realism']
        lines.append(f"| {short[name]} | {s['movement_macro_accuracy']:.2%} | {s['task_macro_accuracy']:.2%} | "
                     f"{r['rest_amplitude_ratio']:.3f} | {r['movement_frequency_mae_hz']:.3f} | {s['mse_mean']:.4f} | "
                     f"{'PASS' if s['stage_pass'] else 'no'} |")
    lines+=['','The projected-real-motion diagnostic (not a generator) has movement macro '
        f"{refs['real_projection']['movement_macro_accuracy']:.2%} and projection MSE {refs['real_projection']['mse_mean']:.6f}.",'',
        '## Sampling-step sensitivity','','| Model | Steps | Movement macro | Rest amplitude ratio | Frequency MAE (Hz) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for steps in config['reference_steps']:
        for name,s in [('Previous flow',refs[f'frame_{steps}']),('Selected DCT',result['sampling_steps'][str(steps)])]:
            r=s['realism']
            lines.append(f"| {name} | {steps} | {s['movement_macro_accuracy']:.2%} | {r['rest_amplitude_ratio']:.3f} | {r['movement_frequency_mae_hz']:.3f} |")
    lines+=['','## Artifacts','','![Comparison](comparison.png)','','![Learning curves](learning_curves.png)','',
        '![Motion examples](motion_examples.png)','','`selected_model.pt` is the validation-selected neural model; '
        '`recommended_generator.pt` is the usable neural pipeline (possibly the previous flow plus fixed '
        'DCT projection). `filtered_generator.pt` and `gaussian_generator.pt` are standalone references. '
        'The Gaussian is statistical and is not presented as neural learning. Full metrics, representation loss, normalization, '
        'source/input hashes, epoch histories and validation predictions are retained. Normalize exported '
        'xyzw quaternions before rendering.','','```powershell',
        '.\\.venv\\Scripts\\python.exe -m motion_generation.dct_oracle_experiment --resume',
        '.\\.venv\\Scripts\\python.exe -m motion_generation.dct_oracle_sample','```','']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f"Saved report to {root}; neural stage gate {'PASS' if summary['stage_pass'] else 'NOT PASSED'}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    make_report(parser.parse_args().root)

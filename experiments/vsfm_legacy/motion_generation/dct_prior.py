"""Label-conditioned Gaussian DCT prior with a small learned residual transport.

The analytic Gaussian bridge preserves the fitted prior at initialization.
Neural corrections are selected only if motion diversity and palm dynamics
remain valid on validation. An epoch-zero selection is reported honestly.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import CLASS_NAMES,DEFAULT_PAIRS,MOTION_DIM,MOTION_HZ,PROTOCOL_NAME
from .dct_oracle import DCTCodec,conditions,integrate
from .dct_oracle_experiment import evaluate,realism,stage_pass
from .experiment import device_for,load_pairs,positive_int
from .joint_learning import cpu_state,file_hash,make_loader,save_weights,seed_all,write_json
from .metrics import fit_motion_classifier
from .models import MotionDenoiser


SCHEMA='class-prior-dct-flow-v1'


class PriorVelocity(nn.Module):
    def __init__(self,components):
        super().__init__()
        self.frames,self.motion_dim=components,MOTION_DIM
        self.network=MotionDenoiser(4,frames=components,width=64,depth=3)
        nn.init.zeros_(self.network.output[-1].weight)
        nn.init.zeros_(self.network.output[-1].bias)

    def forward(self,value,timestep,context):
        time=timestep[:,None,None]/1000
        bridge=(2*time-1)/(time.square()+(1-time).square())
        return bridge*value+0.1*self.network(value,timestep,context)


class PriorMotionFlow(nn.Module):
    def __init__(self,components=12):
        super().__init__()
        self.codec=DCTCodec(components)
        self.flow=PriorVelocity(components)
        dimension=components*MOTION_DIM
        self.register_buffer('prior_mean',torch.zeros(4,dimension))
        self.register_buffer('prior_factor',torch.eye(dimension).expand(4,-1,-1).clone())

    @torch.no_grad()
    def encode(self,motion,labels):
        z=self.codec.encode(motion).flatten(1)
        result=torch.empty_like(z)
        for i in range(4):
            keep=labels==i
            if keep.any():
                result[keep]=torch.linalg.solve_triangular(self.prior_factor[i],(z[keep]-self.prior_mean[i]).T,upper=False).T
        return result.reshape(len(z),self.codec.components,MOTION_DIM)

    def decode(self,white,labels):
        flat=white.flatten(1)
        z=self.prior_mean[labels]+torch.bmm(self.prior_factor[labels],flat[...,None]).squeeze(-1)
        return self.codec.decode(z.reshape(len(z),self.codec.components,MOTION_DIM))


@torch.no_grad()
def sample_prior(model,labels,*,draws=4,steps=20,seed=100,batch_size=128):
    device=next(model.parameters()).device
    rng=torch.Generator(device=device).manual_seed(seed)
    results=[]
    for batch in labels.repeat_interleave(draws).split(batch_size):
        noise=torch.randn((len(batch),MOTION_HZ,MOTION_DIM),device=device,generator=rng)
        white=model.codec.raw_encode(noise)
        generated=integrate(model.flow,conditions(batch),white,steps)
        results.append(model.decode(generated,batch).cpu())
    return torch.cat(results).reshape(len(labels),draws,MOTION_HZ,MOTION_DIM).numpy()


def extended_metrics(clips,scores,motion,labels):
    diversity={}
    for i,name in enumerate(CLASS_NAMES):
        own=labels==i
        real_variance=float(motion[own,:,:15].var(axis=0).mean())
        generated_variance=float(clips[own,:,:,:15].reshape(-1,MOTION_HZ,15).var(axis=0).mean())
        diversity[name]=generated_variance/max(real_variance,1e-12)
    palm={name:row['palm_orientation_rad']['amplitude_ratio'] for name,row in scores['by_class'].items()}
    palm_frequency=float(np.mean([scores['by_class'][name]['palm_orientation_rad']['dominant_frequency_mae_hz'] for name in CLASS_NAMES[1:]]))
    scores.update(diversity_ratios=diversity,palm_amplitude_ratios=palm,palm_frequency_mae_hz=palm_frequency)
    scores['extended_pass']=(stage_pass(scores) and all(.5<=v<=2 for v in diversity.values())
                             and all(.5<=v<=2 for v in palm.values()) and palm_frequency<2)
    return scores


def rank_extended(scores):
    r=realism(scores)
    cost=r['movement_frequency_mae_hz']+r['mean_amplitude_log2_error']+scores['palm_frequency_mae_hz']
    cost+=float(np.mean([abs(np.log2(max(x,1e-8))) for x in scores['diversity_ratios'].values()]))
    cost+=float(np.mean([abs(np.log2(max(x,1e-8))) for x in scores['palm_amplitude_ratios'].values()]))
    return (scores['extended_pass'],stage_pass(scores),-cost)


def checkpoint(model,pairs,selection):
    return {'schema':SCHEMA,'protocol':PROTOCOL_NAME,'components':model.codec.components,
            'class_names':list(CLASS_NAMES),'state':cpu_state(model),'selection':selection,
            'motion_mean':torch.from_numpy(pairs['motion_mean']),'motion_scale':torch.from_numpy(pairs['motion_scale'])}


def load_prior(path,device='cpu'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('schema')!=SCHEMA or saved.get('class_names')!=list(CLASS_NAMES):
        raise ValueError('Expected class-prior-dct-flow-v1 checkpoint')
    model=PriorMotionFlow(saved['components']).to(device)
    model.load_state_dict(saved['state'])
    return model.eval(),saved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('runs/motion-dct-oracle'))
    parser.add_argument('--out',type=Path,default=Path('runs/motion-dct-prior'))
    parser.add_argument('--pairs',type=Path,default=DEFAULT_PAIRS)
    parser.add_argument('--epochs',type=positive_int,default=20)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--draws',type=positive_int,default=4)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    if args.seed<0: parser.error('Seed must be nonnegative')
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'config.json').exists(): parser.error('Use a new output directory')
    torch.set_num_threads(4)
    seed_all(args.seed)
    device=device_for(args.device)
    pairs=load_pairs(args.pairs)
    train=pairs['rep']<=5;valid=pairs['rep']==6
    x=torch.as_tensor(pairs['y'][train],device=device)
    labels=torch.as_tensor(pairs['label'][train],device=device)
    vy=torch.as_tensor(pairs['y'][valid],device=device)
    vl=torch.as_tensor(pairs['label'][valid],device=device)
    gaussian=torch.load(args.source/'gaussian.pt',map_location='cpu',weights_only=True)
    initial=torch.load(args.source/'initial.pt',map_location='cpu',weights_only=True)
    dimension=gaussian['mean'].shape[1]
    model=PriorMotionFlow(dimension//MOTION_DIM).to(device)
    model.codec.load_state_dict(gaussian['codec'])
    model.prior_mean.copy_(gaussian['mean'].to(device))
    model.prior_factor.copy_(gaussian['factor'].to(device))
    for key in ('motion_mean','motion_scale'):
        if not np.array_equal(initial[key].numpy(),pairs[key]): raise ValueError('Motion normalization mismatch')
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    paths=[args.pairs,args.source/'gaussian.pt',Path(__file__),Path(__file__).with_name('dct_oracle.py'),Path(__file__).with_name('dct_oracle_experiment.py'),Path(__file__).with_name('models.py'),Path(__file__).with_name('metrics.py')]
    config['sha256']={str(path):file_hash(path) for path in paths}
    write_json(args.out/'config.json',config)
    white=model.encode(x,labels)
    loader=make_loader((white,labels),128,args.seed)
    rng=torch.Generator(device=device).manual_seed(args.seed+1000)
    optimizer=torch.optim.AdamW(model.flow.network.parameters(),lr=1e-4)
    counts=labels.bincount(minlength=4).float();weights=counts.sum()/(4*counts)
    classifier=fit_motion_classifier(pairs['y'][train],pairs['label'][train])
    best,best_state,best_epoch=None,None,0
    history=[];start=time.perf_counter()
    for epoch in range(args.epochs+1):
        total=0.
        if epoch:
            model.train()
            for target,label in loader:
                t=torch.rand((len(label),1,1),device=device,generator=rng)
                noise=torch.randn(target.shape,device=device,generator=rng)
                point=noise.lerp(target,t)
                context=conditions(label)
                velocity=model.flow(point,t[:,0,0]*1000,context)
                error=(velocity-(target-noise)).square().mean(dim=(1,2))
                residual=model.flow.network(point,t[:,0,0]*1000,context)
                loss=(error*(.5+.5*weights[label])).mean()+.01*residual.square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite residual-prior loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.flow.network.parameters(),1,error_if_nonfinite=True)
                optimizer.step();total+=loss.item()*len(label)
        row={'epoch':epoch,'training_loss':total/len(x)}
        if epoch%5==0 or epoch in (1,args.epochs):
            model.eval()
            clips=sample_prior(model,vl,draws=args.draws)
            scores=evaluate(clips,(vy,vl),pairs,classifier)
            scores=extended_metrics(clips,scores,pairs['y'][valid],pairs['label'][valid])
            row['validation']=scores
            if best is None or rank_extended(scores)>rank_extended(best):best,best_state,best_epoch=scores,cpu_state(model),epoch
            print(f"prior residual {epoch}/{args.epochs}: movement {scores['movement_macro_accuracy']:.2%}, rest amplitude {scores['realism']['rest_amplitude_ratio']:.3f}, rest palm {scores['palm_amplitude_ratios']['rest']:.3f}, frequency {scores['realism']['movement_frequency_mae_hz']:.3f}, diversity {list(round(v,3) for v in scores['diversity_ratios'].values())}, extended_pass={scores['extended_pass']}, best={best_epoch}, {time.perf_counter()-start:.0f}s",flush=True)
        history.append(row)
    model.load_state_dict(best_state)
    selection={'epoch':best_epoch,'seed':args.seed,'validation':best,'learned_correction_selected':best_epoch>0}
    save_weights(args.out/'selected_model.pt',checkpoint(model,pairs,selection))
    clips=sample_prior(model,vl,draws=args.draws)
    np.savez_compressed(args.out/'predictions.npz',generated=clips,target=pairs['y'][valid],labels=pairs['label'][valid],motion_mean=pairs['motion_mean'],motion_scale=pairs['motion_scale'])
    write_json(args.out/'results.json',{'selection':selection,'history':history})
    report(args.out,args.source)


def report(root,source):
    data=json.loads((root/'results.json').read_text(encoding='utf-8'))
    selected=data['selection'];s=selected['validation'];r=s['realism']
    original=json.loads((source/'results.json').read_text(encoding='utf-8'))['selection']['validation']
    label='learned residual selected' if selected['epoch']>0 else 'epoch zero: fitted Gaussian prior; no learned gain established'
    lines=['# Gaussian DCT prior with residual flow: validation follow-up','',
        f"Selected epoch {selected['epoch']}: **{label}**. Extended motion gate: **{'PASS' if s['extended_pass'] else 'NOT PASSED'}**.",'',
        'True class labels only; no EEG and no test evaluation. A fitted class-conditional Gaussian DCT prior '
        'preserves training-set covariance and pose diversity. An analytic Gaussian bridge reproduces that '
        'prior at initialization; a zero-initialized, small neural velocity residual is trained with flow matching. '
        'If learning harms validation diversity or realism, epoch zero remains eligible.','',
        '| Metric | Earlier DCT neural model | Selected prior/residual model |',
        '| --- | ---: | ---: |',
        f"| Movement macro | {original['movement_macro_accuracy']:.2%} | {s['movement_macro_accuracy']:.2%} |",
        f"| Four-class macro | {original['task_macro_accuracy']:.2%} | {s['task_macro_accuracy']:.2%} |",
        f"| Rest fingertip amplitude ratio | {original['realism']['rest_amplitude_ratio']:.3f} | {r['rest_amplitude_ratio']:.3f} |",
        f"| Fingertip frequency MAE (Hz) | {original['realism']['movement_frequency_mae_hz']:.3f} | {r['movement_frequency_mae_hz']:.3f} |",
        f"| Rest palm orientation amplitude ratio | {original['by_class']['rest']['palm_orientation_rad']['amplitude_ratio']:.3f} | {s['palm_amplitude_ratios']['rest']:.3f} |",
        f"| Mean pose MSE | {original['mse_mean']:.4f} | {s['mse_mean']:.4f} |",'',
        '## Diversity and palm checks','',
        'Ratios compare generated and measured validation distributions. Diversity is the mean per-frame '
        'fingertip variance across independently generated clips of the same label, divided by real '
        'within-class variance. It detects collapse to a single class pose, even when each clip moves.','',
        '| Class | Across-sample diversity ratio | Palm temporal amplitude ratio |','| --- | ---: | ---: |']
    for name in CLASS_NAMES:lines.append(f"| {name} | {s['diversity_ratios'][name]:.3f} | {s['palm_amplitude_ratios'][name]:.3f} |")
    lines+=['','The extended gate requires the earlier fingertip criteria, diversity and palm amplitude '
        'ratios in [0.5,2] for every class, and mean movement palm frequency error below 2 Hz. '
        'It is still a one-seed validation development result, not evidence of EEG decoding or complete '
        'anatomical realism. MSE is secondary for label-only generation because subject and phase are unspecified.','',
        f"Palm movement frequency MAE: {s['palm_frequency_mae_hz']:.3f} Hz.",'',
        'The strong statistical prior is an explicit source of performance. A selected epoch zero means '
        'the correction network has not demonstrated a benefit. Do not attribute prior matching to neural learning.','',
        '[Earlier ablations and figures](../motion-dct-oracle/REPORT.md)','','```powershell',
        '.\\.venv\\Scripts\\python.exe -m motion_generation.dct_oracle_sample --checkpoint runs/motion-dct-prior/selected_model.pt --out runs/motion-dct-prior/sample.npz','```','']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()

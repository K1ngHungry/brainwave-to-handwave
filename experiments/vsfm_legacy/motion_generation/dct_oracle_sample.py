"""Generate one-second physical-unit hand clips from action labels alone."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .dct_oracle import DCTCodec,conditions,load_dct_model,sample_motion
from .eeg_flow import sample_flow
from .models import MotionDenoiser
from .experiment import device_for,positive_int


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('runs/motion-dct-oracle/recommended_generator.pt'))
    parser.add_argument('--labels',type=int,nargs='+',default=[0,1,2,3],help='0 rest; 1 open/close; 2 wrist rotation; 3 tapping')
    parser.add_argument('--draws',type=positive_int,default=10)
    parser.add_argument('--steps',type=positive_int,default=20)
    parser.add_argument('--seed',type=int,default=100)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--out',type=Path,default=Path('runs/motion-dct-oracle/sample.npz'))
    args=parser.parse_args()
    if any(label not in range(4) for label in args.labels) or args.seed<0 or args.out.suffix!='.npz':
        parser.error('Expected labels 0-3, nonnegative seed and NPZ output')
    if args.out.resolve()==args.checkpoint.resolve():
        parser.error('Output must not overwrite the checkpoint')
    torch.set_num_threads(4)
    device=device_for(args.device)
    labels=torch.as_tensor(args.labels,device=device)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if saved.get('schema')=='class-prior-dct-flow-v1':
        from .dct_prior import load_prior,sample_prior
        model,saved=load_prior(args.checkpoint,device)
        clips=sample_prior(model,labels,steps=args.steps,draws=args.draws,seed=args.seed)
    elif saved.get('schema')=='label-frame-dct-filter-v1':
        from types import SimpleNamespace
        model=MotionDenoiser(4,width=64,depth=3).to(device).eval()
        model.load_state_dict(saved['flow'])
        codec=DCTCodec(saved['components']).to(device)
        settings=SimpleNamespace(seed=args.seed,steps=args.steps,samples=args.draws,batch_size=128)
        raw=sample_flow(model,conditions(labels).cpu(),settings,device)
        clips=codec.project(torch.as_tensor(raw,device=device)).cpu().numpy()
    elif saved.get('schema')=='class-gaussian-dct-v1':
        from types import SimpleNamespace
        from .dct_oracle_experiment import sample_gaussian
        codec=DCTCodec(saved['components']).to(device)
        codec.load_state_dict(saved['codec'])
        settings=SimpleNamespace(eval_seed=args.seed,draws=args.draws,batch_size=128)
        clips=sample_gaussian(codec,saved,labels,settings,device)
    else:
        model,saved=load_dct_model(args.checkpoint,device)
        clips=sample_motion(model,labels,steps=args.steps,draws=args.draws,seed=args.seed)
    motion=clips*saved['motion_scale'].numpy()+saved['motion_mean'].numpy()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,motion=motion,labels=np.asarray(args.labels),class_names=np.asarray(saved['class_names']),
                        seed=np.asarray(args.seed),steps=np.asarray(args.steps))
    print(f'Saved {args.out}, motion {motion.shape}; meters and raw xyzw quaternions, normalize before rendering.')


if __name__=='__main__':
    main()

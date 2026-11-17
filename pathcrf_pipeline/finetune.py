"""Fine-tune 120 with partial, geometry-generated labels; never reads answer keys.

python -m pathcrf_pipeline.finetune --phase train
python -m pathcrf_pipeline.finetune --phase predict
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from games import GAME, half_video_blocks
from . import OUTPUT
from .cleaned import load_clean_tracking, prepare_clean_window
from .infer import load_model
from .prepare import PITCH, file_sha256, runs, window_schedule
from .rules import build_rules, segments_from_rules
from .run import execute, install_ground_truth_guard

EXPERIMENT = OUTPUT/'finetune120_clean'
# Published interval is documented in DATA.md; no GT file is used to get it.
PUBLIC = (11185,18685)  # half-open video frames
PURGE = 750            # 30 seconds around the public window
CONFIG = {'seed':20261117,'epochs':3,'lr':0.00002,'weight_decay':0.0001,
          'grad_clip':1.0,'batch_size':1,'threads':4,
          'minimum_labels_per_window':5,'control_radius_m':1.5,
          'nearest_player_margin_m':1.0,'maximum_ball_speed_m_s':12.0,
          'minimum_control_run_frames':15,'trim_control_run_frames':5,
          'macro_weight':0.25,'teacher_kl_weight':0.1,
          'validation':'last 20% of each half; 10s purge on either side',
          'training':'non-overlapping 10s windows outside validation and public + 30s purge',
          'checkpoint_selection':'minimum partial-CRF validation loss among three trained epochs',
          'human_labels_used':False,'public_labels_used_for_training_or_selection':False}


def confident_controls(positions,ball):
    """Player index only when sustained visible control has clear spatial support.

    Interpolated ball frames are never accepted as training labels. Unknown is -1.
    """
    distance = np.linalg.norm((positions-ball[:,None,:])*PITCH,axis=-1)
    distance[~np.isfinite(distance)] = np.inf
    order = np.argsort(distance,axis=1)[:,:2]
    first = distance[np.arange(len(ball)),order[:,0]]
    second = distance[np.arange(len(ball)),order[:,1]]
    speed = np.r_[np.nan,np.linalg.norm(np.diff(ball*PITCH,axis=0),axis=-1)*25]
    inside = np.isfinite(ball).all(-1) & (ball>=0).all(-1) & (ball<=1).all(-1)
    with np.errstate(invalid='ignore'):
        confident = inside & (first<=CONFIG['control_radius_m']) & (
            second-first>=CONFIG['nearest_player_margin_m']) & (speed<=CONFIG['maximum_ball_speed_m_s'])
    owner = np.where(confident,order[:,0],-1).astype(np.int16)
    result = np.full(len(owner),-1,np.int16)
    for slot in np.unique(owner[owner>=0]):
        for a,b in runs(owner==slot):
            if b-a>=CONFIG['minimum_control_run_frames']:
                trim=CONFIG['trim_control_run_frames']
                result[a+trim:b-trim]=slot
    return result


def split_window(half,start,end):
    if start<PUBLIC[1]+PURGE and end>PUBLIC[0]-PURGE:
        return None
    _,a,b = next(block for block in half_video_blocks(GAME) if block[0]==half)
    boundary = a+int((b-a+1)*0.8)
    if end<=boundary-250:
        return 'train'
    if start>=boundary+250:
        return 'validation'
    return None


def path_feasible(crf,allowed):
    """Boolean reachability with native sparse transitions, not a finite penalty."""
    incoming=crf.inc_idx.cpu().numpy().clip(min=0)
    valid=crf.inc_mask.cpu().numpy()
    reachable=allowed[0].copy()
    for row in allowed[1:]:
        reachable=row & (reachable[incoming]&valid).any(axis=1)
    return bool(reachable.any())


def constraints_for_nodes(model,nodes,active):
    src,dst=model.comp_src.cpu().numpy(),model.comp_dst.cpu().numpy()
    allowed=np.broadcast_to(active[src]&active[dst],(len(nodes),len(src))).copy()
    known=nodes>=0
    allowed[known] &= (src[None,:]==nodes[known,None]) & (dst[None,:]==nodes[known,None])
    return allowed


def partial_crf_loss(crf,emissions,allowed,known_count):
    """-log P(all observed controls); unknown times marginalize every legal edge."""
    if known_count<1:
        raise ValueError('A partial target needs at least one known control')
    restricted=emissions.masked_fill(~allowed,-1e4)
    return (crf._compute_logZ(emissions)-crf._compute_logZ(restricted)).mean()/known_count


def prepare_examples(data,rules,model):
    owner=confident_controls(data['positions'],data['ball_observed'])
    owner[~rules['active'] | rules['dead']] = -1
    records=[]; counts=Counter(); digest=hashlib.sha256()
    for half,start,end in window_schedule(segments_from_rules(rules),stride=250):
        split=split_window(half,start,end)
        if split is None or end-start!=250:
            counts['excluded_split_or_short']+=1; continue
        prepared,info=prepare_clean_window(data,start,end)
        if prepared is None:
            counts[info['reason']]+=1; continue
        selected=np.r_[np.arange(0,250,5),249]
        slots=owner[start+selected]
        mapping={slot:node for node,slot in enumerate(prepared['node_slot']) if slot>=0}
        nodes=np.array([mapping.get(int(s),-1) for s in slots],np.int64)
        known=int((nodes>=0).sum())
        if known<CONFIG['minimum_labels_per_window']:
            counts['too_few_confident_controls']+=1; continue
        allowed=constraints_for_nodes(model,nodes,prepared['active'])
        if not path_feasible(model.crf,allowed):
            counts['infeasible_geometry_constraints']+=1; continue
        x=np.ascontiguousarray(prepared['tensor'][selected])
        record={'half':half,'start':start,'end_exclusive':end,'split':split,
                'known_controls':known,'home_labels':int(np.sum(prepared['node_team'][nodes[nodes>=0]]==0)),
                'away_labels':int(np.sum(prepared['node_team'][nodes[nodes>=0]]==1)),
                'controller_slots':sorted(set(int(s) for s in slots[nodes>=0]))}
        digest.update(json.dumps(record,sort_keys=True).encode()); digest.update(x.tobytes())
        digest.update(nodes.tobytes()); digest.update(allowed.tobytes())
        records.append((record,torch.from_numpy(x)[None],torch.from_numpy(nodes),
                        torch.from_numpy(allowed)[None],torch.from_numpy(prepared['active'])))
        counts[split]+=1
    if counts['train']<10 or counts['validation']<5:
        raise ValueError(f'Insufficient independent weakly labelled sequences: {dict(counts)}')
    return records,{'counts':dict(counts),'examples_sha256':digest.hexdigest(),
                    'geometry_labeled_frames_full':int((owner>=0).sum())}


@torch.no_grad()
def validation(model,examples):
    model.eval(); total=0.; count=0; correct=0; known_total=0
    for rec,x,nodes,allowed,active in examples:
        if rec['split']!='validation': continue
        _,logits,_=model(x)
        logits=logits.index_select(2,model.valid_orig_edge_ids)
        valid=active[model.comp_src]&active[model.comp_dst]
        logits=logits.masked_fill(~valid[None,None],-1e4)
        n=rec['known_controls']
        total+=partial_crf_loss(model.crf,logits,allowed,n).item()*n
        count+=n
        tags=model.crf.decode(logits)[0]
        known=nodes>=0
        correct+=int(((model.comp_src[tags]==nodes)&(model.comp_dst[tags]==nodes))[known].sum())
        known_total+=int(known.sum())
    return {'partial_crf_nll_per_control':total/count,'weak_control_accuracy':correct/known_total,
            'known_controls':known_total}


def train(data,rules,epochs=None):
    if epochs is not None: CONFIG['epochs']=epochs
    EXPERIMENT.mkdir(parents=True,exist_ok=True)
    best_path=EXPERIMENT/'model'/'state_dict_best_weak_validation.pt'
    if best_path.exists():
        raise FileExistsError('Training result already exists; preserve it or choose a new experiment directory')
    model,model_info=load_model(CONFIG['threads'],120)
    np.random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    torch.use_deterministic_algorithms(True)
    examples,example_info=prepare_examples(data,rules,model)
    manifest={'config':CONFIG,'initial_model':model_info,'data':data['provenance'],**example_info,
              'public_exclusion_half_open':[PUBLIC[0]-PURGE,PUBLIC[1]+PURGE],
              'examples':[r[0] for r in examples],
              'warning':'Weak supervision on one match, not supervised retraining or proof of generalization.'}
    (EXPERIMENT/'plan.json').write_text(json.dumps(manifest,indent=2))
    np.savez_compressed(EXPERIMENT/'training_examples.npz',
        inputs=np.concatenate([r[1].numpy() for r in examples]),
        control_nodes=np.stack([r[2].numpy() for r in examples]),
        active_nodes=np.stack([r[4].numpy() for r in examples]))
    print('Frozen training plan:',json.dumps({**example_info,'config':CONFIG}),flush=True)
    initial=validation(model,examples)
    print('Initial weak validation:',initial,flush=True)
    history=[{'epoch':0,'validation':initial}]
    # Teacher logits anchor uncertain frames to the original checkpoint. They
    # are not training control labels and never come from any human answer key.
    teacher={}
    with torch.no_grad():
        for i,(rec,x,nodes,allowed,active) in enumerate(examples):
            if rec['split']=='train':
                _,logits,_=model(x)
                z=logits.index_select(2,model.valid_orig_edge_ids)
                valid=active[model.comp_src]&active[model.comp_dst]
                teacher[i]=z.masked_fill(~valid[None,None],-1e4).softmax(-1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    indices=[i for i,r in enumerate(examples) if r[0]['split']=='train']
    rng=np.random.default_rng(CONFIG['seed']); best=float('inf'); best_epoch=None
    started=time.perf_counter()
    best_path.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,CONFIG['epochs']+1):
        model.train(); totals=Counter()
        for step,i in enumerate(rng.permutation(indices)):
            rec,x,nodes,allowed,active=examples[i]
            optimizer.zero_grad(set_to_none=True)
            macro,logits,_=model(x)
            z=logits.index_select(2,model.valid_orig_edge_ids)
            valid=active[model.comp_src]&active[model.comp_dst]
            z=z.masked_fill(~valid[None,None],-1e4)
            partial=partial_crf_loss(model.crf,z,allowed,rec['known_controls'])
            known=nodes>=0
            source=macro[0,:,:,0].masked_fill(~active[None],-1e4)
            destination=macro[0,:,:,1].masked_fill(~active[None],-1e4)
            aux=(F.cross_entropy(source[known],nodes[known])+F.cross_entropy(destination[known],nodes[known]))/2
            unknown=~known
            kl=F.kl_div(z[0,unknown].log_softmax(-1),teacher[i][0,unknown],reduction='batchmean') if unknown.any() else z.sum()*0
            loss=partial+CONFIG['macro_weight']*aux+CONFIG['teacher_kl_weight']*kl
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['grad_clip'],error_if_nonfinite=True)
            optimizer.step()
            totals['loss']+=float(loss.detach()); totals['partial_nll']+=float(partial.detach())
            totals['grad_norm']+=float(norm)
            if (step+1)%25==0 or step==len(indices)-1:
                print(f'Epoch {epoch}/{CONFIG["epochs"]}: {step+1}/{len(indices)} batches; loss {totals["loss"]/(step+1):.4f}; elapsed {time.perf_counter()-started:.1f}s',flush=True)
        val=validation(model,examples)
        row={'epoch':epoch,'train':{k:v/len(indices) for k,v in totals.items()},'validation':val,
             'elapsed_seconds':time.perf_counter()-started}
        history.append(row)
        if val['partial_crf_nll_per_control']<best:
            best=val['partial_crf_nll_per_control']; best_epoch=epoch
            torch.save(model.state_dict(),best_path)
        torch.save(model.state_dict(),best_path.parent/'state_dict_last.pt')
        (EXPERIMENT/'history.json').write_text(json.dumps(history,indent=2))
        print('Epoch completed:',json.dumps(row),'best epoch',best_epoch,flush=True)
    if file_sha256(best_path)==model_info['checkpoint_sha256']:
        raise RuntimeError('Checkpoint did not change during training')
    checkpoint=torch.load(best_path,map_location='cpu',weights_only=True)
    original,_=load_model(CONFIG['threads'],120)
    original_state=original.state_dict()
    changed=[name for name,value in checkpoint.items() if not torch.equal(value,original_state[name])]
    train_spans=[(r[0]['start'],r[0]['end_exclusive']) for r in examples if r[0]['split']=='train']
    val_spans=[(r[0]['start'],r[0]['end_exclusive']) for r in examples if r[0]['split']=='validation']
    assert not any(a<d and c<b for a,b in train_spans for c,d in val_spans)
    summary={'best_epoch':best_epoch,'epochs_completed':CONFIG['epochs'],'initial_validation':initial,
             'best_validation':history[best_epoch]['validation'],'checkpoint_sha256':file_sha256(best_path),
             'changed_state_tensors':len(changed),'changed_parameter_names':changed,
             'train_validation_frames_disjoint':True,'original_weights_unchanged':True,
             'seconds':time.perf_counter()-started,'training_config':CONFIG,**example_info}
    (EXPERIMENT/'training_summary.json').write_text(json.dumps(summary,indent=2))
    print('Training finished:',json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['train','predict'],required=True)
    parser.add_argument('--epochs',type=int,default=3)
    args=parser.parse_args()
    if args.epochs<1: raise ValueError('epochs must be positive')
    install_ground_truth_guard()
    data=load_clean_tracking(); rules=build_rules(data)
    if args.phase=='train':
        train(data,rules,args.epochs)
    else:
        best=EXPERIMENT/'model'/'state_dict_best_weak_validation.pt'
        summary=json.loads((EXPERIMENT/'training_summary.json').read_text())
        if file_sha256(best)!=summary['checkpoint_sha256']:
            raise ValueError('Trained checkpoint provenance mismatch')
        for name,checkpoint in [('pretrained_clean',None),('finetuned_clean',best)]:
            execute(trial=120,threads=4,output_dir=EXPERIMENT/name,data=data,rules=rules,checkpoint_path=checkpoint)


if __name__=='__main__':
    main()

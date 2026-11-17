"""Evaluate the frozen clean-input/fine-tuning experiment with the public scorer."""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import ROOT, OUTPUT
from .finetune import EXPERIMENT, PUBLIC, PURGE
from .infer import CHECKPOINT_SHA256
from .prepare import file_sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    training=json.loads((EXPERIMENT/'training_summary.json').read_text())
    plan=json.loads((EXPERIMENT/'plan.json').read_text())
    clean=EXPERIMENT/'pretrained_clean'; tuned=EXPERIMENT/'finetuned_clean'
    summaries={name:json.loads((folder/'run_summary.json').read_text())
               for name,folder in [('pretrained_clean',clean),('finetuned_clean',tuned)]}
    assert summaries['pretrained_clean']['input_fingerprint_sha256']==summaries['finetuned_clean']['input_fingerprint_sha256']
    assert summaries['pretrained_clean']['tracking_provenance']==summaries['finetuned_clean']['tracking_provenance']==plan['data']
    assert file_sha256(clean/'results'/'rules_only.csv')==file_sha256(tuned/'results'/'rules_only.csv')
    assert summaries['pretrained_clean']['checkpoint_sha256']==CHECKPOINT_SHA256[120]
    assert summaries['finetuned_clean']['checkpoint_sha256']==training['checkpoint_sha256']
    assert file_sha256(ROOT/'pathcrf'/'saved'/'120'/'model'/'state_dict_best_acc.pt')==CHECKPOINT_SHA256[120]
    for rec in plan['examples']:
        assert not (rec['start']<PUBLIC[1]+PURGE and rec['end_exclusive']>PUBLIC[0]-PURGE)
    train=[r for r in plan['examples'] if r['split']=='train']
    val=[r for r in plan['examples'] if r['split']=='validation']
    assert not any(a['start']<b['end_exclusive'] and b['start']<a['end_exclusive'] for a in train for b in val)
    # Reuse the earlier raw 120 reference only if it is byte-identical to the
    # already recorded checkpoint comparison. No old score is copied below.
    old=OUTPUT/'checkpoints'/'120'
    prior=pd.read_csv(OUTPUT/'checkpoints'/'comparison'/'scoreboard.csv').set_index('submission')
    for mode,filename in [('model','pathcrf_model'),('combined','pathcrf_rules')]:
        assert file_sha256(old/'results'/f'{filename}.csv')==prior.loc[f'120_{mode}','prediction_sha256']
    out=EXPERIMENT/'comparison'; out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT/'evaluation'))
    import run_evaluation as evaluator
    import possession_metrics as pm
    gt_path=ROOT/'evaluation'/'gt'/'BAR-ATH_possession_gt_public.csv'
    truth=pm.label_codes(pm.read_label_csv(str(gt_path)))
    candidates=[]
    for name,folder in [('original_raw',old),('pretrained_clean',clean),('finetuned_clean',tuned)]:
        for mode,filename in [('model','pathcrf_model'),('combined','pathcrf_rules')]:
            candidates.append((f'{name}_{mode}',folder/'results'/f'{filename}.csv'))
    for name,folder in [('rules_raw',old),('rules_clean',clean)]:
        candidates.append((name,folder/'results'/'rules_only.csv'))
    candidates.extend((name,ROOT/'evaluation'/'results'/f'{name}.csv') for name in
                      ['baseline_raw','baseline_smooth25','baseline_smooth50','baseline_smooth125'])
    results={}; predictions={}; rows=[]
    for name,path in candidates:
        result,reason=evaluator.score_submission(str(path),truth,pm.TAUS,args.bootstrap)
        if reason: raise ValueError(f'{name}: {reason}')
        result=evaluator.json_safe(result)
        results[name]=result
        table=pd.read_csv(path)
        assert np.array_equal(table['frame'],np.arange(len(truth)))
        predictions[name]=pm.label_codes(table['label'].to_numpy())
        row={'method':name,'macro_f1':result['macro_f1'],'spell_f1':result['spell_f1_mean'],
             'spell_p05':result['spell_bootstrap_low'],'spell_p95':result['spell_bootstrap_high'],
             'predicted_possessions':result['n_pred_spells'],'public_abstentions':result['n_abstain_on_graded'],
             'prediction_sha256':file_sha256(path)}
        rows.append(row)
        (out/f'{name}.json').write_text(json.dumps(result,indent=2))
        print(f'{name}: macroF1={row["macro_f1"]:.6f}, spellF1={row["spell_f1"]:.6f}',flush=True)
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    tuned_score=results['finetuned_clean_combined']['spell_f1_mean']
    clean_score=results['pretrained_clean_combined']['spell_f1_mean']
    raw_score=results['original_raw_combined']['spell_f1_mean']
    validation={'same_clean_input_tensors':True,'same_clean_rules':True,
        'original_reference_predictions_unchanged':True,'original_checkpoint_unchanged':True,
        'public_excluded_from_training_and_validation':True,'training_validation_disjoint':True,
        'exports_valid':True,'public_gt_used_only_in_this_evaluation_process':True,
        'public_gt_sha256':file_sha256(gt_path),'public_frames':int((truth!=pm.X).sum()),
        'public_possessions':results['original_raw_combined']['n_gt_spells'],
        'combined_spell_delta_retraining_only':tuned_score-clean_score,
        'combined_spell_delta_cleaning_only':clean_score-raw_score,
        'combined_spell_delta_over_current':tuned_score-raw_score,
        'full_match_changed_frames_cleaning':int((predictions['original_raw_combined']!=predictions['pretrained_clean_combined']).sum()),
        'full_match_changed_frames_training':int((predictions['pretrained_clean_combined']!=predictions['finetuned_clean_combined']).sum()),
        'bootstrap_draws':args.bootstrap,'bootstrap_percentiles':[5,95],
        'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in
            [ROOT/'pathcrf_pipeline'/name for name in ('cleaned.py','finetune.py','infer.py','run.py','rules.py','prepare.py','compare_finetune.py')]}}
    diagnostic_path=ROOT/'data'/'processed'/'BAR-ATH_tactical_validation.json'
    if diagnostic_path.exists():
        validation['preprocessing_synthetic_diagnostics']=json.loads(diagnostic_path.read_text())
    for name,folder in [('pretrained_clean',clean),('finetuned_clean',tuned)]:
        covered=pd.read_parquet(folder/'frame_audit.parquet')['model_covered'].to_numpy()
        validation[f'{name}_public_coverage_pct']=float(100*covered[truth!=pm.X].mean())
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    description={'original_raw':'Original 120, original tracking',
                 'pretrained_clean':'Original 120, cleaned tracking',
                 'finetuned_clean':'Fine-tuned 120, cleaned tracking'}
    lines=['# PathCRF 120: cleaning and fine-tuning experiment','',
        'This is an actual fine-tuning run from the released 120 weights. Original weights and prior predictions are preserved.',
        'Training uses algorithm-generated partial player-control constraints, not human possession annotations.',
        'The public answer key was opened only by this final evaluation, after training/checkpoint selection and full-match prediction completed. This public passage has already been inspected in earlier project work, so it is not a pristine test set.',
        '',f'## Public correctness check ({validation["public_frames"]:,} frames, {validation["public_possessions"]} possessions)','',
        '| Pipeline | Model macroF1 | Model spellF1 | Combined macroF1 | Combined spellF1 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for name,label in description.items():
        m=results[f'{name}_model']; c=results[f'{name}_combined']
        lines.append(f'| {label} | {m["macro_f1"]:.4f} | {m["spell_f1_mean"]:.4f} | {c["macro_f1"]:.4f} | {c["spell_f1_mean"]:.4f} |')
    lines+=['','Combined means model output with the established fallback/dead-ball rule layer. The same rule algorithm is used throughout; cleaned tracking and the teammate\'s interpolated ball feed both clean-input runs.',
        f'Cleaning-only spellF1 change: **{clean_score-raw_score:+.4f}**. Retraining-only change on identical clean inputs: **{tuned_score-clean_score:+.4f}**. Total change versus the current pipeline: **{tuned_score-raw_score:+.4f}**.',
        '', 'These numbers describe this small published passage; they cannot establish full-match performance or select a submission. The updated rules reserve this key for correctness checks, not tuning. No epoch, threshold, or hyperparameter was selected using these scores.', '',
        '| Baseline / rules | macroF1 | spellF1 |','| --- | ---: | ---: |']
    for name in ['baseline_raw','baseline_smooth25','baseline_smooth50','baseline_smooth125','rules_raw','rules_clean']:
        r=results[name]; lines.append(f'| {name} | {r["macro_f1"]:.4f} | {r["spell_f1_mean"]:.4f} |')
    lines+=['','## Training protocol','',
        f'- Started from the original 120 `state_dict_best_acc.pt`; all trainable parameters were fine-tuned for {training["epochs_completed"]} epochs, seed {plan["config"]["seed"]}, AdamW learning rate {plan["config"]["lr"]}, batch size 1, CPU with four threads.',
        f'- {len(train)} training sequences / {sum(r["known_controls"] for r in train):,} control observations; {len(val)} validation sequences / {sum(r["known_controls"] for r in val):,} observations. Each sequence is 10 seconds, sampled at 5 FPS with its final endpoint.',
        '- A label requires an observed (not interpolated) ball within 1.5 m of one player, at least 1 m farther from the second player, ball speed at most 12 m/s, and 15 continuous frames. Five frames are trimmed at each end. These are noisy control proxies, not verified possession labels.',
        '- Confident controls constrain self-loop edge states. Unknown frames marginalize all legal CRF paths. Infeasible constraints and windows with fewer than five observations are discarded. The auxiliary source/destination heads use the same controls. Original-model probability distillation on unknown frames limits drift.',
        '- Validation is the final 20% of each half; a 10-second margin on each side separates train/validation. Public frames 11185..18684 and 30 seconds on either side are excluded from both sets. Training windows do not overlap each other.',
        f'- Epoch {training["best_epoch"]} was selected using the lowest weak validation partial-CRF loss among the trained epochs. Initial loss {training["initial_validation"]["partial_crf_nll_per_control"]:.4f}; selected loss {training["best_validation"]["partial_crf_nll_per_control"]:.4f}. These losses measure agreement with the geometry proxy, not human-label accuracy.',
        f'- {training["changed_state_tensors"]} state tensors changed. Best checkpoint SHA256: `{training["checkpoint_sha256"]}`.',
        '', '## What the cleaned adapter uses','',
        '- Clean X/Y are converted from the real 105.3 x 68 m pitch to normalized coordinates, then to the model\'s 105 x 68 m pitch. Movement features are computed only within a single complete tracklet. Masked glides are never filled back in.',
        '- Corrected per-frame team labels are checked for consistency inside each window. Stable raw slot order is retained. The existing adapter still removes persistent duplicates and rejects unresolved >11 players per team.',
        '- Stitch IDs, team confidence and goalkeeper votes are available but are not new neural input channels. This experiment retains the approved positional goalkeeper fallback and the existing conservative player selection. It does not claim a global physical-identity repair.',
        f'- The teammate\'s pipeline masked {plan["data"]["masked_glide_cells"]:,} glide cells; its ball interpolator recovered {plan["data"]["ball_interpolated_frames"]} frames. Ball coordinates are used for algorithmic supervision/rules, never as a ninth model input.',
        '- The separate out_of_bounds final pipeline is not substituted into this controlled experiment. Its README calls its outputs tentative. The existing bounds/stoppage rules are retained and applied identically to both cleaned-input cases.',
        '', '## Verification and limitations','',
        '- Both cleaned-input runs have identical tensor fingerprints, accepted windows, goalkeeper flags and rule-file hashes. Predictions cover every submission row; model-only abstains where a valid window is unavailable.',
        f'- Model coverage over the active full match: {summaries["pretrained_clean"]["model_coverage_pct"]:.2f}%; over the public passage: {validation["pretrained_clean_public_coverage_pct"]:.2f}%. The rest of the combined output comes from rules.',
        '- Training/prediction enforce a filesystem audit guard that blocks answer-key access. The evaluation process is separate. Public labels were not used to choose training controls, checkpoints or hyperparameters.',
        '- One match and weak labels limit what this experiment can establish. Better agreement with ball proximity can reinforce tracker errors. No full-match or other-match human-label result is available.',
        '- The teammate\'s synthetic diagnostics reproduced 200/200 injected teleport detections, 292/292 short-gap fills, 90/100 stitch recoveries and 60/60 duplicate detections. The general team-label heuristic recovered 0/4 injected flips; the kickoff-specific test recovered 102/145 decisions with two false flips. These diagnostics do not establish possession accuracy.',
        '- Scores include official 1,000-draw (default) segment bootstrap 5th-95th percentile intervals in scores.csv. Wide intervals reflect the small 17-possession sample. They are not proof that the model generalizes.',
        '', '## Reproduce','', 'From possession/:', '', '```powershell',
        'python -m tracker_preprocessing.pipeline',
        'python -m unittest pathcrf_pipeline.test_finetune pathcrf_pipeline.test_pipeline -v',
        'python -m pathcrf_pipeline.finetune --phase train',
        'python -m pathcrf_pipeline.finetune --phase predict',
        'python -m pathcrf_pipeline.compare_finetune --bootstrap 1000',
        '```','',
        'Training deliberately refuses to overwrite an existing trained checkpoint. To rerun, archive the experiment folder first. Keep model/data artifacts local; pathcrf/output/ and data/processed/ are ignored by Git.',
        '', '[Training history](../history.json) · [Frozen plan](../plan.json) · [Scores](scores.csv) · [Validation](validation.json) · [Timeline](public_timeline.png)']
    (out/'FINETUNE_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    plot_timeline(predictions,truth,out,pm)
    print(json.dumps(validation,indent=2),flush=True)


def plot_timeline(predictions,truth,out,pm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    names=['Ground truth','Original 120 / raw','Original 120 / clean','Fine-tuned 120 / clean']
    series=[truth,predictions['original_raw_combined'],predictions['pretrained_clean_combined'],predictions['finetuned_clean_combined']]
    matrix=np.stack(series)[:,PUBLIC[0]:PUBLIC[1]]
    fig,ax=plt.subplots(figsize=(14,3.2))
    ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#3274A1','#E1812C','#777777','#eeeeee']),vmin=0,vmax=3,extent=[0,300,3.5,-.5])
    ax.set_yticks(range(4),names); ax.set_xlabel('Seconds from public-window start')
    ax.set_title('Public correctness check: home blue, away orange, dead gray, abstain white')
    fig.tight_layout(); fig.savefig(out/'public_timeline.png',dpi=160); plt.close(fig)


if __name__=='__main__':
    main()

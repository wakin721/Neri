"""Build a portable Chinese-species Part-Zoom model from the local 82k research dataset."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from system.dinov3 import partzoom as pz
from system.dinov3.model import DinoV3RidgeWithinModel
from system.dinov3.encoder import PREPROCESSING, sha256
from system.dinov3.balanced_unknown_calibration import fit_unknown_threshold
from system.dinov3.context import FastCausalHistoryIndex, adapt_with_history

def partition(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:4],'big')%3==0

def train(root, output):
    sys.path.insert(0,str(root))
    from training import part_zoom_82k_benchmark as exp
    source=root/'runs/part_zoom_82k_20261204'
    events,meta=exp.build_event_manifest()
    assert meta==json.loads((source/'event_manifest_meta.json').read_bytes())
    with np.load(source/'features_5view.npz') as data:
        x=pz.unit(np.stack([data[k] for k in ('cls_full','cls_fg','cls_head','cls_body','cls_app')],axis=1).astype('float32'))
        vis=np.column_stack((np.ones(len(x)),data['vis_zoom'])).astype('float32')
    assert len(events)==len(x)
    lab=np.array([r['species'] for r in events])
    camera=np.array([r['camera'] for r in events])
    seq=np.array([r['event'] for r in events])
    tr=np.array([r['split']=='train' for r in events])
    classes=np.unique(lab[tr]); known=np.isin(lab,classes)
    cal_cam=np.array([partition(c) for c in camera])
    cal_sp=np.array([partition(s) for s in lab])
    cal=~tr & cal_cam & (known|cal_sp)
    test=~tr & ~cal_cam & (known|~cal_sp)
    assert all(not(set(camera[a]) & set(camera[b])) for a,b in ((tr,cal),(tr,test),(cal,test)))
    assert not(set(lab[cal & ~known]) & set(lab[test & ~known]))
    assert len(np.unique(lab[cal & ~known]))>1
    dates={}
    info=json.loads((root/'data/current_reviewed_training_split.json').read_bytes())
    for f in [Path(info['root'])/'current_reviewed.jsonl',root/'runs/local_parameter_validation_20261130/added/reviewed.jsonl']:
        for line in f.read_text('utf8').splitlines():
            r=json.loads(line); dates[r['sha256']]=r.get('datetime')
    def adapted(mask):
        rows=[dict(camera_component=r['camera'],seq_id=r['event'],datetime=dates.get(r['sha256']),image_id=r['id'])
              for r,keep in zip(events,mask) if keep]
        return adapt_with_history(x[mask,0],FastCausalHistoryIndex(rows).build(),temperature=.1,alpha=.1)
    print('bank, calibration, evaluation:',tr.sum(),cal.sum(),test.sum(),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    asset=output/'partzoom-assets'
    asset.mkdir(exist_ok=False)
    weights,=(root/'models/dinov3-vitb16').glob('*.pth')
    encoder_hash=sha256(weights)
    model=DinoV3RidgeWithinModel(inference_recipe='experiment_full',
          metadata=dict(preprocessing=PREPROCESSING,encoder_sha256=encoder_hash))
    model.fit(x[tr,0],lab[tr],camera[tr],seq[tr])
    cal_ad=adapted(cal)
    model.calibrate(x[cal,0],lab[cal],camera[cal],seq[cal],sites=camera[cal],contents=seq[cal],adapted_features=cal_ad)
    model.save(asset/'history.zip')
    y=np.searchsorted(classes,lab[tr])
    means,white,coef=[],[],[]
    for m in range(5):
        wh=exp.exp.ShrinkageWhitener(.25).fit(x[tr,m],y)
        means.append(wh.mean);white.append(wh.W)
        coef.append(exp.fit_ridge_gpu(wh.transform(x[tr,m]),y,len(classes),np.eye(768,dtype='float32')))
    nets=[]
    def save_net(seed,net):
        torch.save(net.state_dict(),asset/f'p0_{seed}.pt')
        nets.append(net)
    print('Training two five-view heads (36 epochs per seed)',flush=True)
    exp.train_p0_5view(x[tr],vis[tr],y,x[cal],vis[cal],len(classes),use_chimera=False,on_fitted=save_net)
    bases,centers=pz.class_geometry(x[tr],vis[tr],y)
    a=dict(classes=classes,bank_x=x[tr],bank_v=vis[tr],bank_y=y,bases=bases,centers=centers,means=means,white=white,coef=coef)
    head=pz.PartZoomHead(a,nets,'cuda')
    _,geom,confidence=head.branches(x[cal],vis[cal])
    k=known[cal]
    scale=pz.robust_scale(geom[k]);scale[0,-2:]=0;scale[1,-2:]=np.maximum(geom[k,-2:].std(0),1e-4)
    a['geometry_scale']=scale
    part=pz.standard(geom,scale) @ np.array([.45,.30,.12,.09,.04])
    def old(mask,ad):
        return model.predict(x[mask,0],camera[mask],seq[mask],sites=camera[mask],contents=seq[mask],adapted_features=ad)
    old_cal=old(cal,cal_ad)
    scales=[pz.robust_scale(v[k]) for v in (part,confidence,old_cal['known_score'])]
    hybrid=.65*pz.standard(part,scales[0])+.35*pz.standard(confidence,scales[1])
    scales.append(pz.robust_scale(hybrid[k]));a['scales']=np.stack(scales)
    score=.5*pz.standard(old_cal['known_score'],scales[2])+.5*pz.standard(hybrid,scales[3])
    threshold=fit_unknown_threshold(score[~k],lab[cal][~k],target=.9,weighting='species')['threshold']
    a['threshold']=np.array(threshold)
    np.savez_compressed(asset/'constants.npz',**a)
    old_test=old(test,adapted(test))
    logits,scores=head.fusion(x[test],vis[test],old_test['fused_scores'],old_test['known_score'])
    accepted=scores>=threshold
    k=known[test];correct=classes[logits.argmax(1)]==lab[test]
    report=dict(bank=int(tr.sum()),classes=classes.tolist(),calibration=int(cal.sum()),evaluation=int(test.sum()),
                test_known=int(k.sum()),test_unknown=int((~k).sum()),known_correct_release=int(sum(k & correct & accepted)),
                known_wrong_release=int(sum(k & ~correct & accepted)),unknown_release=int(sum(~k & accepted)),
                threshold=float(threshold),training_epochs=36,seeds=[11,29],cache_sha256=sha256(source/'features_5view.npz'),
                sampling='one source crop per single-species event; disjoint bank/calibration/evaluation cameras')
    shutil.copyfile(source/'spatial_localizer_old39.pt',asset/'localizer.pt')
    shutil.copyfile(weights,asset/'encoder.pth')
    base=root/'runs/neri13preview_20261130/package'
    orig=json.loads((base/'Neri1.3preview.neri.json').read_bytes())
    shutil.copytree(base/orig['encoder_code'],asset/'encoder-code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    manifest={k:orig[k] for k in ('schema_version','backend','architecture','head_type','inference_recipe','feature_dim','preprocessing','event_aggregation','requires_detector','supports_video_all','supports_video_fast')}
    manifest.update(head_type='partzoom_hybrid_with_history',display_name='Neri-PartZoom-48',local_learning_mode='candidate_memory_v1',checkpoint='partzoom-assets/history.zip',checkpoint_sha256=sha256(asset/'history.zip'),
                    encoder_weights='partzoom-assets/encoder.pth',encoder_code='partzoom-assets/encoder-code',encoder_sha256=encoder_hash)
    manifest['partzoom']={k:dict(path='partzoom-assets/'+name,sha256=sha256(asset/name)) for k,name in
                          [('constants','constants.npz'),('localizer','localizer.pt'),('network1','p0_11.pt'),('network2','p0_29.pt')]}
    (output/'training-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    (output/'Neri-PartZoom-48.neri.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('research_root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=4): train(args.research_root.resolve(),args.output.resolve())

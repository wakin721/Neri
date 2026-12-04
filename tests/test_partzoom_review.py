import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from system import detection_db as db
from system.backend.partzoom_review import label_selection
from system.dinov3.observation_support import make_dinov3_observation_id
from system.dinov3.rejection_clustering import cluster_rejections


def test_review_updates_only_included_tracks_and_retries(tmp_path):
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(2,768))
    x = np.stack([centers[i//8]+rng.normal(scale=.02,size=768) for i in range(16)])
    x = (x/np.linalg.norm(x,axis=1,keepdims=True)).astype('float32')
    paths = [tmp_path/f'{i}.jpg' for i in range(16)]
    ids = [make_dinov3_observation_id(p,0,[0,0,8,8]) for p in paths]
    members = cluster_rejections(x,ids,['camera']*16,ids,ids,model_fingerprint='test',
        part_views=(np.repeat(x[:,None],5,axis=1),np.ones((16,5),np.float32),np.ones(16)))
    cluster = members[ids[0]]['cluster_id']
    selected = [oid for oid in ids if members[oid]['cluster_id']==cluster]
    reps = [oid for oid in selected if members[oid]['representative_rank']]
    assert len(selected)==8 and len(reps)==3
    excluded = next(oid for oid in selected if oid not in reps)
    selected.remove(excluded)
    for oid,path in zip(ids,paths):
        Image.new('RGB',(8,8)).save(path)
        box = dict(observation_id=oid,rejection_cluster=members[oid],物种='Unknown',边界框=[0,0,8,8])
        db.upsert_media_batch(db.get_db_path(str(tmp_path)),[(path.stem,path.name,{'检测框':[box,{'物种':'家羊'}]})],[])
    req = SimpleNamespace(input_path=str(tmp_path),classification_model_path='test',cluster_id=cluster,
                          observation_ids=selected,confirmed_observation_ids=reps[:1],species_name='岩羊',feedback_operation_id='op1')
    with pytest.raises(ValueError): label_selection(req)
    def saved(path):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(tmp_path/'detections.db')) as conn:
            return json.loads(conn.execute('select detection_json from detections where base_name=?',(path.stem,)).fetchone()[0])['检测框']
    assert all(saved(p)[0]['物种']=='Unknown' for p in paths)
    req.confirmed_observation_ids=reps
    for _ in range(2): assert len(label_selection(req)['items'])==7
    for oid,p in zip(ids,paths):
        boxes=saved(p)
        assert boxes[0]['物种']==('岩羊' if oid in selected else 'Unknown')
        assert boxes[1]=={'物种':'家羊'}
    req.species_name='牦牛'
    with pytest.raises(ValueError): label_selection(req)

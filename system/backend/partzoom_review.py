"""Apply a reviewed selection of target tracks to their saved detection boxes."""
from collections import defaultdict
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3

from system.detection_db import get_db_path
from system.dinov3.observation_support import parse_dinov3_observation_id, _set_candidate_name, _UNKNOWN_SPECIES
from .dino_feedback_service import _recompute_detection_summary


def label_selection(request):
    from . import job_manager, preview_service
    root = Path(request.input_path).expanduser().resolve()
    name = request.species_name.strip()
    if not name or name in _UNKNOWN_SPECIES or name in {"空","empty"}:
        raise ValueError("请输入明确的物种名称")
    selected = set(request.observation_ids)
    checked = set(request.confirmed_observation_ids)
    if not checked or not checked <= selected:
        raise ValueError("请先核对保留的代表连拍")
    by_path = defaultdict(set)
    for oid in selected:
        path, _, _ = parse_dinov3_observation_id(oid)
        path = Path(path).resolve()
        if not path.is_file() or not (path == root or path.is_relative_to(root)):
            raise ValueError("检测目标已移出当前目录")
        by_path[path].add(oid)
    units, confirmed_units = set(), set()
    ranked = set()
    with ExitStack() as stack:
        databases = {}
        for directory in sorted({p.parent for p in by_path}):
            db = Path(get_db_path(str(directory)))
            conn = stack.enter_context(closing(sqlite3.connect(db.as_uri()+"?mode=rw",uri=True,timeout=15)))
            conn.execute("BEGIN IMMEDIATE")
            databases[directory] = conn
        for path, ids in sorted(by_path.items()):
            conn = databases[path.parent]
            row = conn.execute("SELECT detection_json FROM detections WHERE base_name=? AND image_filename=?",
                               (path.stem,path.name)).fetchone()
            if row is None:
                raise ValueError("检测结果已变更，请刷新")
            data = json.loads(row[0])
            found = set()
            for box in data.get("检测框",[]):
                oid = box.get("observation_id")
                if oid not in ids: continue
                cluster = box.get("rejection_cluster") or {}
                unit = cluster.get("review_unit")
                if not unit or cluster.get("cluster_id") != request.cluster_id or not cluster.get("density_verified"):
                    raise ValueError("检测框已不属于当前簇，请刷新")
                if data.get("sequence_pending") or data.get("image_annotation"):
                    raise ValueError("该文件状态已变更，请刷新")
                found.add(oid)
                units.add(unit)
                if int(cluster.get("representative_rank") or 0)>0: ranked.add(unit)
                if oid in checked: confirmed_units.add(unit)
                if box.get("cluster_review_operation") == request.feedback_operation_id and box.get("物种")==name:
                    continue
                if box.get("物种") not in _UNKNOWN_SPECIES or box.get("feedback_status")=="confirmed":
                    raise ValueError("已有人工标注，请刷新后再操作")
                box.update(物种=name,feedback_status="confirmed",label_source="cluster_review",
                           cluster_review_operation=request.feedback_operation_id,learning_eligible=False)
                _set_candidate_name(box,name)
            if found != ids:
                raise ValueError("检测目标缺失，请刷新")
            _recompute_detection_summary(data)
            conn.execute("UPDATE detections SET detection_json=?,updated_at=strftime('%s','now') WHERE base_name=? AND image_filename=?",
                         (json.dumps(data,ensure_ascii=False),path.stem,path.name))
        if len(confirmed_units)<min(3,len(units)) or not ranked<=confirmed_units:
            raise ValueError("请核对代表连拍，或将异类移出本次赋标")
        for conn in databases.values(): conn.commit()
    return {"operation_id":request.feedback_operation_id,"feature_events":0,"learning":{},
            "items":[preview_service._reload_validation_item(path,root) for path in by_path]}

"""FastAPI routes for DINOv3 joint-model human feedback."""
from __future__ import annotations

import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import AfterValidator, BaseModel, Field, field_validator

from .models import SimilarRejectionSearchResponse


# Stored annotations need only the file and the identity of the saved box.
# An empty dropdown must never turn into a filesystem path for learning.
OptionalFeedbackModel = Annotated[
    str | None, AfterValidator(lambda value: (value or "").strip() or None)
]


class DinoV3BoxFeedbackRequest(BaseModel):
    input_path: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    classification_model_path: OptionalFeedbackModel = None
    observation_id: str = Field(..., min_length=1)
    action: str
    species_name: str | None = None
    bbox: list[float] | None = None
    previous_bbox: list[float] | None = None
    feedback_operation_id: str = Field(..., min_length=1)


class FixedReviewSeed(BaseModel):
    observation_id: str = Field(min_length=1)
    bbox: list[float] = Field(min_length=4, max_length=4)
    species: str = Field(min_length=1)
    track_id: str | None = None


class FalsePositiveReviewRequest(BaseModel):
    input_path: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    classification_model_path: OptionalFeedbackModel = None
    observation_id: str = Field(min_length=1)
    bbox: list[float] = Field(min_length=4, max_length=4)
    scope: Literal["burst", "camera"]
    burst_paths: list[str] = Field(default_factory=list, max_length=500)
    track_review: bool = False
    progressive: bool = False
    # Manual review supplies the exact editable members of the clicked track.
    seeds: list[FixedReviewSeed] | None = Field(default=None, min_length=1, max_length=10000)


class FixedReviewRequest(BaseModel):
    input_path: str = Field(min_length=1)
    scope: Literal["fixed"]
    seeds: list[FixedReviewSeed] = Field(min_length=1, max_length=10000)


class RefineReviewRequest(BaseModel):
    scope: Literal["refine"]
    review_id: str = Field(min_length=1)


class FalsePositiveApplyRequest(BaseModel):
    frame_only: bool = False
    review_id: str = Field(min_length=1)
    observation_ids: list[str] = Field(min_length=1, max_length=10000)
    keep_size: Literal["larger", "smaller"] | None = None
    recommendation_scores: dict[str, float] = Field(default_factory=dict)


class FalsePositiveSettings(BaseModel):
    enabled: bool = True
    min_events: int = Field(default=3, ge=3)
    position: Literal["high", "standard"] = "high"
    appearance: Literal["high", "standard"] = "high"
    apply_history: bool = True
    apply_future: bool = True
    export_exclude: bool = True
    show_boxes: bool = True


class CameraMemoryRequest(BaseModel):
    camera_path: str = Field(min_length=1)
    settings: FalsePositiveSettings | None = None
    forget_rule_ids: list[str] = Field(default_factory=list)


class DinoV3FeedbackRevertRequest(BaseModel):
    classification_model_path: OptionalFeedbackModel = None
    feedback_operation_id: str = Field(..., min_length=1)


class DinoV3LearningRequest(BaseModel):
    classification_model_path: str = Field(..., min_length=1)
    include_species: bool = False


class DinoV3CalibrationRequest(DinoV3LearningRequest):
    calibration_path: str = Field(..., min_length=1)


class TgefAdaptationRequest(BaseModel):
    classification_model_path: str = Field(..., min_length=1)
    enabled: bool
    revision: str = Field(..., min_length=1)
    mode: Literal["manual", "auto_full"] = "manual"
    positive_species: list[str] = Field(default_factory=list)
    negative_species: list[str] = Field(default_factory=list)
    profile: Literal["standard", "strict"] = "standard"
    source: str = ""


class HistoryScanRequest(DinoV3LearningRequest):
    roots: list[str] = Field(..., min_length=1)


class HistoryJobRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


class HistoryImportRequest(HistoryJobRequest):
    groups: list[str] = Field(..., min_length=1)


class DinoRejectionClustersRequest(BaseModel):
    classification_model_path: str = Field(..., min_length=1)
    observation_ids: list[str] = Field(..., max_length=10000)


class DinoClusterFeedbackRequest(BaseModel):
    input_path: str = Field(..., min_length=1)
    classification_model_path: str = Field(..., min_length=1)
    cluster_id: str = Field(..., min_length=1)
    observation_ids: list[str] = Field(..., min_length=1, max_length=10000)
    species_name: str = Field(..., min_length=1)
    feedback_operation_id: str = Field(..., min_length=1)
    previous_boxes: dict[str, list[float]] | None = None


class DinoClusterReviewRequest(DinoClusterFeedbackRequest):
    empty_observation_ids: list[str] = Field(default_factory=list, max_length=10000)
    classification_model_path: OptionalFeedbackModel = None


class PartZoomClusterReviewRequest(DinoClusterReviewRequest):
    confirmed_observation_ids: list[str] = Field(..., min_length=1, max_length=3)


class SimilarRejectionSearchRequest(BaseModel):
    input_path: str = Field(..., min_length=1)
    classification_model_path: OptionalFeedbackModel = None
    expected_feature_space: str | None = Field(default=None, min_length=1)
    expected_feature_dimension: int | None = Field(default=None, gt=0)
    search_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._~:-]+$",
    )
    positive_observation_ids: list[str] = Field(..., min_length=1, max_length=64)
    negative_observation_ids: list[str] = Field(default_factory=list, max_length=64)
    limit: int = Field(default=200, ge=1, le=1000)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    include_noise: bool = True


class SimilarRejectionReviewRequest(BaseModel):
    empty_observation_ids: list[str] = Field(default_factory=list, max_length=10000)
    input_path: str = Field(..., min_length=1)
    classification_model_path: OptionalFeedbackModel = None
    expected_feature_space: str | None = Field(default=None, min_length=1)
    expected_feature_dimension: int | None = Field(default=None, gt=0)
    observation_ids: list[str] = Field(..., min_length=1, max_length=10000)
    species_name: str = Field(..., min_length=1)
    feedback_operation_id: str = Field(..., min_length=1)
    previous_boxes: dict[str, list[float]] | None = None


class ScopedReviewRequest(BaseModel):
    empty_observation_ids: list[str] = Field(default_factory=list, max_length=10000)
    input_path: str = Field(..., min_length=1)
    classification_model_path: OptionalFeedbackModel = None
    feedback_operation_id: str = Field(..., min_length=1)
    species_name: str = Field(..., min_length=1)
    scope: Literal["rejected", "animals", "track", "complete", "keep"]
    observation_ids: list[str] = Field(..., min_length=1, max_length=10000)
    previous_boxes: dict[str, list[float]]
    previous_species: dict[str, str]
    previous_tracks: dict[str, str]


TrackSuggestionReferenceIds = Annotated[
    list[str],
    Field(min_length=1, max_length=3),
]


class TrackSuggestionQuery(BaseModel):
    observation_id: str = Field(..., min_length=1)
    references: dict[str, TrackSuggestionReferenceIds] = Field(
        ...,
        min_length=1,
        max_length=2,
    )

    @field_validator("observation_id")
    @classmethod
    def _normalize_observation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("observation_id 不能为空")
        return cleaned

    @field_validator("references")
    @classmethod
    def _normalize_references(
        cls,
        value: dict[str, list[str]],
    ) -> dict[str, list[str]]:
        normalized: dict[str, list[str]] = {}
        for raw_species, raw_ids in value.items():
            species = raw_species.strip()
            if not species:
                raise ValueError("参考物种名不能为空")
            if species in normalized:
                raise ValueError("参考物种名不能重复")
            identifiers: list[str] = []
            for raw_identifier in raw_ids:
                identifier = raw_identifier.strip()
                if not identifier:
                    raise ValueError("参考 observation_id 不能为空")
                identifiers.append(identifier)
            normalized[species] = identifiers
        return normalized


class ReviewQualityRequest(BaseModel):
    input_path: str = Field(min_length=1)
    tracks: list[list[str]] = Field(min_length=1, max_length=64)

    @field_validator("tracks")
    @classmethod
    def _validate_tracks(cls, tracks):
        if any(len(track) < 2 for track in tracks) or sum(map(len, tracks)) > 10000:
            raise ValueError("请分批提交含多个框的轨迹")
        ids = [identifier for track in tracks for identifier in track]
        if len(ids) != len(set(ids)) or any(not identifier for identifier in ids):
            raise ValueError("检测框标识缺失或重复")
        return tracks


class EmptyPriorityRequest(BaseModel):
    input_path: str = Field(min_length=1)
    # Representative first, followed by other observations in the review track.
    tracks: list[list[str]] = Field(min_length=1, max_length=20000)

    @field_validator("tracks")
    @classmethod
    def _validate_tracks(cls, tracks):
        if any(not track for track in tracks) or sum(map(len, tracks)) > 50000:
            raise ValueError("轨迹为空或数量超限")
        ids = [identifier for track in tracks for identifier in track]
        if len(ids) != len(set(ids)) or any(not identifier.strip() for identifier in ids):
            raise ValueError("检测框标识缺失或重复")
        return tracks


class TrackSuggestionsRequest(BaseModel):
    input_path: str = Field(..., min_length=1)
    queries: list[TrackSuggestionQuery] = Field(..., min_length=1, max_length=100)

    @field_validator("input_path")
    @classmethod
    def _normalize_input_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("input_path 不能为空")
        return cleaned


class TrackSuggestion(BaseModel):
    species: str = Field(..., min_length=1)
    similarity: float


class TrackSuggestionsResponse(BaseModel):
    suggestions: dict[str, TrackSuggestion]


def dino_feedback_router() -> APIRouter:
    router = APIRouter(prefix="/api/dino", tags=["dino", "feedback"])

    def learning_call(callback, *args):
        try:
            return callback(*args)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (RuntimeError, OSError, sqlite3.OperationalError) as exc:
            raise HTTPException(status_code=409, detail=f"模型更新未完成：{exc}") from exc

    @router.post("/learning/status")
    def learning_status(request: DinoV3LearningRequest):
        from .dinov3_learning import learning_status as status
        return learning_call(status, request.classification_model_path, request.include_species)

    @router.post("/learning/update")
    def learning_update(request: DinoV3LearningRequest):
        from .dinov3_learning import update_model
        return learning_call(update_model, request.classification_model_path)

    @router.post("/learning/tgef-adaptation")
    def configure_tgef(request: TgefAdaptationRequest):
        from .tgef_adaptation import configure
        return learning_call(configure, request)

    @router.post("/learning/history/roots")
    def history_roots(request: DinoV3LearningRequest):
        from .history_import import recent_roots
        return learning_call(recent_roots)

    @router.post("/learning/history/scan")
    def history_scan(request: HistoryScanRequest):
        from .history_import import start_scan
        return learning_call(start_scan, request.classification_model_path, request.roots)

    @router.post("/learning/history/import")
    def history_import(request: HistoryImportRequest):
        from .history_import import start_import
        return learning_call(start_import, request.job_id, request.groups)

    @router.post("/learning/history/status")
    def history_status(request: HistoryJobRequest):
        from .history_import import status
        return learning_call(status, request.job_id)

    @router.post("/learning/history/cancel")
    def history_cancel(request: HistoryJobRequest):
        from .history_import import status
        return learning_call(status, request.job_id, True)

    @router.post("/learning/discard")
    def learning_discard(request: DinoV3LearningRequest):
        from .dinov3_learning import discard_pending
        return learning_call(discard_pending, request.classification_model_path)

    @router.post("/learning/retry")
    def learning_retry(request: DinoV3LearningRequest):
        from .dinov3_learning import schedule_learning, learning_status
        learning_call(schedule_learning, request.classification_model_path)
        return learning_call(learning_status, request.classification_model_path)

    @router.post("/learning/calibration")
    def learning_calibration(request: DinoV3CalibrationRequest):
        from .dinov3_learning import import_calibration
        return learning_call(import_calibration, request.classification_model_path, request.calibration_path)

    @router.post("/feedback/partzoom-cluster")
    def partzoom_cluster(request: PartZoomClusterReviewRequest):
        from .partzoom_review import label_selection
        return learning_call(label_selection,request)

    @router.post("/feedback/cluster-review")
    def cluster_review(request: DinoClusterReviewRequest):
        from .cluster_review import apply_cluster_review
        return learning_call(apply_cluster_review, request)

    @router.post(
        "/feedback/similar-search",
        response_model=SimilarRejectionSearchResponse,
    )
    def similar_search(request: SimilarRejectionSearchRequest):
        from .rejection_search import (
            SearchAlreadyActive,
            SearchCancelled,
            search_similar_rejections,
        )

        try:
            return learning_call(search_similar_rejections, request)
        except SearchCancelled as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except SearchAlreadyActive as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/feedback/similar-search/{search_id}")
    def similar_search_progress(search_id: str):
        from .rejection_search import (
            SimilarSearchNotFound,
            get_similar_search_progress,
        )

        try:
            return get_similar_search_progress(search_id)
        except SimilarSearchNotFound as exc:
            raise HTTPException(status_code=404, detail="相似检索任务不存在或已结束") from exc

    @router.delete("/feedback/similar-search/{search_id}")
    def cancel_similar_search_request(search_id: str):
        from .rejection_search import (
            SimilarSearchNotFound,
            cancel_similar_search,
        )

        try:
            return cancel_similar_search(search_id)
        except SimilarSearchNotFound as exc:
            raise HTTPException(status_code=404, detail="相似检索任务不存在或已结束") from exc

    @router.post("/feedback/similar-review")
    def similar_review(request: SimilarRejectionReviewRequest):
        from .cluster_review import apply_similar_review
        return learning_call(apply_similar_review, request)

    @router.post("/feedback/scoped-review")
    def scoped_review(request: ScopedReviewRequest):
        from .cluster_review import apply_scoped_review
        return learning_call(apply_scoped_review, request)

    @router.post(
        "/feedback/track-suggestions",
        response_model=TrackSuggestionsResponse,
    )
    def track_suggestions(request: TrackSuggestionsRequest):
        from .track_suggestions import suggest_tracks
        return learning_call(suggest_tracks, request)

    @router.post("/feedback/review-quality")
    async def review_quality(request: Request, inputs: ReviewQualityRequest):
        from .review_quality_backfill import run_batch
        return await run_batch(request, inputs)

    @router.post("/feedback/empty-priority")
    async def empty_priority(request: Request, inputs: EmptyPriorityRequest):
        from .suspected_empty import rank_tracks, worker
        from .preview_priority import run_background_review
        return await run_background_review(request, inputs, worker, rank_tracks, "priority")

    @router.post("/feedback/cluster")
    def cluster(_request: DinoClusterFeedbackRequest):
        raise HTTPException(
            status_code=400,
            detail="联合模型不支持按簇确认，请逐框人工校验。",
        )

    @router.post("/feedback/rejection-clusters")
    def rejection_clusters(_request: DinoRejectionClustersRequest):
        return {}

    @router.post("/feedback/false-positives/review")
    def review_false_positives(request: FalsePositiveReviewRequest | FixedReviewRequest):
        from .false_positive_review import preview_review
        return learning_call(preview_review, request)

    @router.post("/feedback/false-positives/search")
    def search_false_positives(request: FalsePositiveReviewRequest | FixedReviewRequest | RefineReviewRequest):
        from .false_positive_jobs import SearchCapacityError, start_search

        try:
            return start_search(request)
        except SearchCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @router.get("/feedback/false-positives/search/{job_id}")
    def false_positive_search_status(job_id: str):
        from .false_positive_jobs import JobNotFound, get_search

        try:
            return get_search(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="查找任务不存在或已过期") from exc

    @router.delete("/feedback/false-positives/search/{job_id}")
    def cancel_false_positive_search(job_id: str):
        from .false_positive_jobs import JobNotFound, cancel_search

        try:
            return cancel_search(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="查找任务不存在或已过期") from exc

    @router.post("/feedback/false-positives/search/{job_id}/photos")
    def request_false_positive_search_photos(job_id: str):
        from .false_positive_jobs import JobNotFound, request_search_photos

        try:
            return request_search_photos(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="查找任务不存在或已过期") from exc

    @router.post("/feedback/false-positives/apply")
    def apply_false_positives(request: FalsePositiveApplyRequest):
        from .false_positive_review import apply_review
        return learning_call(apply_review, request)

    @router.delete("/feedback/false-positives/review/{review_id}")
    def discard_false_positive_review(review_id: str):
        from .false_positive_review import discard_review
        return discard_review(review_id)

    @router.post("/feedback/false-positives/settings")
    def false_positive_settings(request: CameraMemoryRequest):
        from .false_positive import camera_settings
        return learning_call(camera_settings, request.camera_path,
                             request.settings.model_dump() if request.settings else None,
                             request.forget_rule_ids)

    @router.post("/feedback/box")
    def box(request: DinoV3BoxFeedbackRequest):
        from .dino_feedback_service import apply_box_feedback

        try:
            return apply_box_feedback(request)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/feedback/observations/{observation_id}/explain")
    def explain(
        observation_id: str,
        classification_model_path: str = Query(..., min_length=1),
    ):
        from .dino_feedback_service import explain_feedback_observation

        try:
            return explain_feedback_observation(
                classification_model_path,
                observation_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/feedback/observations/{observation_id}/example")
    def example(
        observation_id: str,
        classification_model_path: str = Query(..., min_length=1),
    ):
        from .dino_feedback_service import render_feedback_observation_example

        try:
            content = render_feedback_observation_example(
                classification_model_path,
                observation_id,
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=60"},
        )

    @router.post("/feedback/revert")
    def revert(request: DinoV3FeedbackRevertRequest):
        from .dino_feedback_service import revert_feedback_operation

        try:
            return revert_feedback_operation(request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (RuntimeError, OSError, sqlite3.OperationalError) as exc:
            raise HTTPException(status_code=409, detail=f"撤销未完成：{exc}") from exc

    return router

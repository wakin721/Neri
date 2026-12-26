import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../models/dino_explanation.dart';
import '../models/dino_feedback.dart';
import '../models/export_result.dart';
import '../models/job.dart';
import '../models/rejection_cluster.dart';
import '../models/review_frame.dart';
import '../models/settings.dart';

const _backgroundDecodeThreshold = 64 * 1024;

Future<List<DetectionItem>> decodeDetectionItems(Uint8List body) =>
    _decode(body, _parseItems);

Future<List<DetectionItem>> decodePreviewChanges(Uint8List body) =>
    _decode(body, _parsePreviewChanges);

Future<DetectionItem> decodeDetectionItem(Uint8List body) =>
    _decode(body, _parseItem);

Future<List<ProcessingJob>> decodeProcessingJobs(Uint8List body) =>
    _decode(body, _parseJobs);

Future<ProcessingJob> decodeProcessingJob(Uint8List body) =>
    _decode(body, _parseJob);

Future<List<String>> decodePreviewDirectories(Uint8List body) =>
    _decode(body, _parseDirectories);

Future<NeriSettings> decodeSettings(Uint8List body) =>
    _decode(body, _parseSettings);

Future<Map<String, dynamic>> decodeJsonObject(Uint8List body) =>
    _decode(body, _parseObject);

Future<ReviewFrame> decodeReviewFrame(Uint8List body) =>
    _decode(body, _parseReviewFrame);

ReviewFrame _parseReviewFrame(Uint8List body) =>
    ReviewFrame.fromJson(_parseObject(body));

Future<dynamic> decodeJsonValue(Uint8List body) => _decode(body, _readJson);

Future<Map<String, RejectionCluster>> decodeRejectionClusters(Uint8List body) =>
    _decode(body, _parseRejectionClusters);

Future<SimilarRejectionSearchResult> decodeSimilarRejectionSearch(
  Uint8List body,
) => _decode(body, _parseSimilarRejectionSearch);

Future<DinoClusterReviewResult> decodeDinoClusterReview(Uint8List body) =>
    _decode(body, _parseDinoClusterReview);

Future<DinoFeatureExplanation> decodeDinoFeatureExplanation(Uint8List body) =>
    _decode(body, _parseDinoFeatureExplanation);

Future<DinoBoxFeedbackResult> decodeDinoBoxFeedback(Uint8List body) =>
    _decode(body, _parseDinoBoxFeedback);

Future<DinoFeedbackRevertResult> decodeDinoFeedbackRevert(Uint8List body) =>
    _decode(body, _parseDinoFeedbackRevert);

Future<ClusterLearningResult> decodeClusterLearningResult(Uint8List body) =>
    _decode(body, _parseClusterLearningResult);

Future<ValidationExportResult> decodeValidationExport(Uint8List body) =>
    _decode(body, _parseValidationExport);

Future<List<ModelClassInfo>> decodeModelClasses(Uint8List body) =>
    _decode(body, _parseModelClasses);

Future<T> _decode<T>(Uint8List body, T Function(Uint8List) parse) async {
  return body.length < _backgroundDecodeThreshold
      ? parse(body)
      : compute(parse, body);
}

dynamic _readJson(Uint8List body) => jsonDecode(utf8.decode(body));

Map<String, dynamic> _parseObject(Uint8List body) =>
    _readJson(body) as Map<String, dynamic>;

Map<String, RejectionCluster> _parseRejectionClusters(Uint8List body) =>
    _parseObject(body).map(
      (key, value) => MapEntry(
        key,
        RejectionCluster.fromJson(value as Map<String, dynamic>),
      ),
    );

SimilarRejectionSearchResult _parseSimilarRejectionSearch(Uint8List body) =>
    SimilarRejectionSearchResult.fromJson(_parseObject(body));

DinoClusterReviewResult _parseDinoClusterReview(Uint8List body) =>
    DinoClusterReviewResult.fromJson(_parseObject(body));

DinoFeatureExplanation _parseDinoFeatureExplanation(Uint8List body) =>
    DinoFeatureExplanation.fromJson(_parseObject(body));

DinoBoxFeedbackResult _parseDinoBoxFeedback(Uint8List body) =>
    DinoBoxFeedbackResult.fromJson(_parseObject(body));

DinoFeedbackRevertResult _parseDinoFeedbackRevert(Uint8List body) =>
    DinoFeedbackRevertResult.fromJson(_parseObject(body));

ClusterLearningResult _parseClusterLearningResult(Uint8List body) =>
    ClusterLearningResult.fromJson(_parseObject(body));

ValidationExportResult _parseValidationExport(Uint8List body) =>
    ValidationExportResult.fromJson(_parseObject(body));

List<ModelClassInfo> _parseModelClasses(Uint8List body) =>
    (_readJson(body) as List<dynamic>)
        .whereType<Map<String, dynamic>>()
        .map(ModelClassInfo.fromJson)
        .toList();

List<DetectionItem> _parseItems(Uint8List body) =>
    _readItems(_readJson(body) as List<dynamic>);

List<DetectionItem> _parsePreviewChanges(Uint8List body) {
  final items = (_readJson(body) as Map<String, dynamic>)['items'];
  if (items is! List) {
    throw const FormatException('预览局部刷新响应缺少 items');
  }
  return _readItems(items);
}

List<DetectionItem> _readItems(List<dynamic> items) => items
    .whereType<Map<String, dynamic>>()
    .map(DetectionItem.fromJson)
    .toList();

DetectionItem _parseItem(Uint8List body) =>
    DetectionItem.fromJson(_readJson(body) as Map<String, dynamic>);

List<ProcessingJob> _parseJobs(Uint8List body) =>
    (_readJson(body) as List<dynamic>)
        .whereType<Map<String, dynamic>>()
        .map(ProcessingJob.fromJson)
        .toList();

ProcessingJob _parseJob(Uint8List body) =>
    ProcessingJob.fromJson(_readJson(body) as Map<String, dynamic>);

List<String> _parseDirectories(Uint8List body) =>
    (_readJson(body) as List<dynamic>).cast<String>();

NeriSettings _parseSettings(Uint8List body) =>
    NeriSettings.fromJson(_readJson(body) as Map<String, dynamic>);

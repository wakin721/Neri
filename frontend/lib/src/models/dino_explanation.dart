class DinoNearestSpecies {
  const DinoNearestSpecies({
    required this.name,
    required this.nearestPrototypeIndex,
    required this.squaredDistance,
    required this.cosineScore,
    required this.source,
    this.registryId,
    this.registrationStatus,
  });

  factory DinoNearestSpecies.fromJson(Map<String, dynamic> json) {
    return DinoNearestSpecies(
      name: json['name']?.toString() ?? '',
      nearestPrototypeIndex:
          (json['nearest_prototype_index'] as num?)?.toInt() ?? -1,
      squaredDistance: (json['squared_distance'] as num?)?.toDouble() ?? 0,
      cosineScore: (json['cosine_score'] as num?)?.toDouble() ?? 0,
      source: json['source']?.toString() ?? '',
      registryId: (json['registry_id'] as num?)?.toInt(),
      registrationStatus: json['registration_status']?.toString(),
    );
  }

  final String name;
  final int nearestPrototypeIndex;
  final double squaredDistance;
  final double cosineScore;
  final String source;
  final int? registryId;
  final String? registrationStatus;
}

class DinoProjectionPoint {
  const DinoProjectionPoint({
    required this.kind,
    required this.species,
    required this.source,
    required this.prototypeIndex,
    required this.x,
    required this.y,
    this.registryId,
    this.registrationStatus,
  });

  factory DinoProjectionPoint.fromJson(Map<String, dynamic> json) {
    return DinoProjectionPoint(
      kind: json['kind']?.toString() ?? 'prototype',
      species: json['species']?.toString() ?? '',
      source: json['source']?.toString() ?? '',
      prototypeIndex: (json['prototype_index'] as num?)?.toInt(),
      x: (json['x'] as num?)?.toDouble() ?? 0,
      y: (json['y'] as num?)?.toDouble() ?? 0,
      registryId: (json['registry_id'] as num?)?.toInt(),
      registrationStatus: json['registration_status']?.toString(),
    );
  }

  final String kind;
  final String species;
  final String source;
  final int? prototypeIndex;
  final double x;
  final double y;
  final int? registryId;
  final String? registrationStatus;

  bool get isCurrent => kind == 'current';
}

class DinoFeatureProjection {
  const DinoFeatureProjection({
    required this.method,
    required this.species,
    required this.points,
  });

  factory DinoFeatureProjection.fromJson(Map<String, dynamic> json) {
    return DinoFeatureProjection(
      method: json['method']?.toString() ?? '',
      species: (json['species'] as List<dynamic>? ?? const <dynamic>[])
          .map((value) => value.toString())
          .toList(growable: false),
      points: (json['points'] as List<dynamic>? ?? const <dynamic>[])
          .whereType<Map<String, dynamic>>()
          .map(DinoProjectionPoint.fromJson)
          .toList(growable: false),
    );
  }

  final String method;
  final List<String> species;
  final List<DinoProjectionPoint> points;
}

class DinoNearestExample {
  const DinoNearestExample({
    required this.kind,
    required this.species,
    this.registrationId,
    this.eventId,
    this.observationId,
  });

  factory DinoNearestExample.fromJson(Map<String, dynamic> json) {
    return DinoNearestExample(
      kind: json['kind']?.toString() ?? '',
      species: json['species']?.toString() ?? '',
      registrationId: (json['registration_id'] as num?)?.toInt(),
      eventId: (json['event_id'] as num?)?.toInt(),
      observationId: json['observation_id']?.toString(),
    );
  }

  final String kind;
  final String species;
  final int? registrationId;
  final int? eventId;
  final String? observationId;
}

class DinoFeatureExplanation {
  const DinoFeatureExplanation({
    required this.species,
    required this.accepted,
    required this.bestKnownSpecies,
    required this.knownScore,
    required this.threshold,
    required this.rejectionMode,
    required this.nearestSpecies,
    required this.projection,
    required this.currentExampleAvailable,
    this.nearestPrototypeIndex,
    this.squaredDistance,
    this.classMargin,
    this.adjustedDistanceScore,
    this.scoreThreshold,
    this.compatibilityEvidence,
    this.discriminationEvidence,
    this.trustScore,
    this.top3Cosine,
    this.nearestExample,
  });

  factory DinoFeatureExplanation.fromJson(Map<String, dynamic> json) {
    final projection = json['projection'];
    final nearestExample = json['nearest_example'];
    final rejection = json['rejection'];
    return DinoFeatureExplanation(
      species: json['species']?.toString() ?? 'Unknown',
      accepted: json['accepted'] == true,
      bestKnownSpecies: json['best_known_species']?.toString() ?? '',
      knownScore: (json['known_score'] as num?)?.toDouble() ?? 0,
      threshold: (json['threshold'] as num?)?.toDouble() ?? 0,
      rejectionMode: rejection is Map<String, dynamic>
          ? rejection['mode']?.toString() ?? ''
          : '',
      nearestPrototypeIndex: (json['nearest_prototype_index'] as num?)?.toInt(),
      squaredDistance: (json['squared_distance'] as num?)?.toDouble(),
      classMargin: (json['class_margin'] as num?)?.toDouble(),
      adjustedDistanceScore: (json['adjusted_distance_score'] as num?)
          ?.toDouble(),
      compatibilityEvidence: (json['compatibility_evidence'] as num?)
          ?.toDouble(),
      discriminationEvidence: (json['discrimination_evidence'] as num?)
          ?.toDouble(),
      trustScore: (json['trust_score'] as num?)?.toDouble(),
      top3Cosine: (json['top3_cosine'] as num?)?.toDouble(),
      scoreThreshold: (json['score_threshold'] as num?)?.toDouble(),
      nearestSpecies:
          (json['nearest_species'] as List<dynamic>? ?? const <dynamic>[])
              .whereType<Map<String, dynamic>>()
              .map(DinoNearestSpecies.fromJson)
              .toList(growable: false),
      projection: DinoFeatureProjection.fromJson(
        projection is Map<String, dynamic>
            ? projection
            : const <String, dynamic>{},
      ),
      currentExampleAvailable: json['current_example_available'] == true,
      nearestExample: nearestExample is Map<String, dynamic>
          ? DinoNearestExample.fromJson(nearestExample)
          : null,
    );
  }

  final String species;
  final bool accepted;
  final String bestKnownSpecies;
  final double knownScore;
  final double threshold;
  final String rejectionMode;
  final int? nearestPrototypeIndex;
  final double? squaredDistance;
  final double? classMargin;
  final double? adjustedDistanceScore;
  final double? scoreThreshold;
  final double? compatibilityEvidence;
  final double? discriminationEvidence;
  final double? trustScore;
  final double? top3Cosine;
  final List<DinoNearestSpecies> nearestSpecies;
  final DinoFeatureProjection projection;
  final bool currentExampleAvailable;
  final DinoNearestExample? nearestExample;
}

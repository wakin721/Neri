import 'package:flutter/material.dart';

import '../dino_validation_selection.dart';
import '../models/job.dart';
import '../utils/detection_box_label.dart';
import 'detection_media_viewer_impl.dart' as impl;

export 'detection_media_viewer_impl.dart' hide DetectionMediaViewer;

class DetectionMediaViewer extends StatelessWidget {
  const DetectionMediaViewer({
    required this.item,
    required this.visibleBoxes,
    required this.showDetections,
    required this.onOpenExternal,
    this.isFavorite = false,
    this.onToggleFavorite,
    this.selectedObservationId,
    this.scoreFocus,
    this.onDismissFocus,
    this.onDetectionBoxSelected,
    this.boxEditing,
    this.pauseVideo = false,
    super.key,
  });

  final DetectionItem item;
  final List<DetectionBox> visibleBoxes;
  final bool showDetections;
  final VoidCallback onOpenExternal;
  final bool isFavorite;
  final VoidCallback? onToggleFavorite;
  final String? selectedObservationId;
  final impl.DetectionBoxFocus? scoreFocus;
  final VoidCallback? onDismissFocus;
  final ValueChanged<DetectionBox?>? onDetectionBoxSelected;
  final impl.DetectionBoxEditing? boxEditing;
  final bool pauseVideo;

  @override
  Widget build(BuildContext context) {
    final selectionCallback = onDetectionBoxSelected;
    final shown =
        visibleBoxes.any((b) => b.isSuspect && b.falsePositive['show'] == false)
        ? visibleBoxes
              .where((b) => !b.isSuspect || b.falsePositive['show'] != false)
              .toList()
        : visibleBoxes;
    return Listener(
      onPointerDown: scoreFocus == null ? null : (_) => onDismissFocus?.call(),
      child: impl.DetectionMediaViewer(
        scoreFocus: scoreFocus,
        item: item,
        visibleBoxes: detectionBoxesWithDisplayMetadata(item, shown),
        showDetections: showDetections,
        onOpenExternal: onOpenExternal,
        isFavorite: isFavorite,
        onToggleFavorite: onToggleFavorite,
        selectedObservationId: selectedObservationId,
        boxEditing: boxEditing,
        pauseVideo: pauseVideo,
        onDetectionBoxSelected: selectionCallback == null
            ? null
            : (box) {
                recordDinoValidationBoxSelection(item, box);
                selectionCallback(box);
              },
      ),
    );
  }
}

import 'package:flutter/material.dart';

/// Shared by validation and the guided exercise. Callers own all writes.
List<Widget> detectionBoxBatchActions({
  required int? clusterNumber,
  required VoidCallback? onCluster,
  VoidCallback? onSearchSimilar,
  required VoidCallback? onBurst,
  required VoidCallback? onCamera,
  ColorScheme? guideColors,
}) {
  final highlight = guideColors == null
      ? null
      : MenuItemButton.styleFrom(
          backgroundColor: guideColors.primaryContainer,
          foregroundColor: guideColors.onPrimaryContainer,
          side: BorderSide(color: guideColors.primary, width: 2),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
        );
  return [
    if (clusterNumber != null)
      MenuItemButton(
        key: const ValueKey('cluster-batch-review-box-menu'),
        style: highlight,
        leadingIcon: const Icon(Icons.fact_check_rounded),
        onPressed: onCluster,
        child: Text('按簇批量标注（簇$clusterNumber）'),
      ),
    if (onSearchSimilar != null)
      MenuItemButton(
        key: const ValueKey('similar-rejection-search-box-menu'),
        leadingIcon: const Icon(Icons.image_search_rounded),
        onPressed: onSearchSimilar,
        child: const Text('搜相似拒识框（全库）'),
      ),
    if (onCamera != null)
      SubmenuButton(
        key: const ValueKey('linked-empty-box-menu'),
        style: clusterNumber == null ? highlight : null,
        leadingIcon: const Icon(Icons.filter_none_rounded),
        menuChildren: [
          MenuItemButton(
            key: const ValueKey('linked-empty-burst'),
            style: clusterNumber == null ? highlight : null,
            leadingIcon: const Icon(Icons.burst_mode_outlined),
            onPressed: onBurst,
            child: const Text('连拍组对应框'),
          ),
          MenuItemButton(
            key: const ValueKey('linked-empty-camera'),
            leadingIcon: const Icon(Icons.camera_alt_outlined),
            onPressed: onCamera,
            child: const Text('同机位相似框'),
          ),
        ],
        child: const Text('联动标空'),
      ),
  ];
}

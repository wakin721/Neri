import 'package:flutter/material.dart';

/// Both validation and the local practice open the same combined review.
class BucketReviewButton extends StatelessWidget {
  const BucketReviewButton({super.key, required this.onPressed});

  final VoidCallback? onPressed;

  @override
  Widget build(BuildContext context) => IconButton(
    key: const ValueKey('bucket-review-menu'),
    tooltip: '异常审核与按簇标注',
    icon: const Icon(Icons.fact_check_rounded),
    visualDensity: VisualDensity.compact,
    constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
    onPressed: onPressed,
  );
}

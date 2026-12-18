import 'package:flutter/material.dart';

import 'rounded_scroll_viewport.dart';
import 'section_card.dart';

/// Keep the page title on the workspace surface, above the grouped controls.
class SettingsSection extends StatelessWidget {
  const SettingsSection({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.child,
    this.action,
    this.grouped = true,
    super.key,
  });

  final String title;
  final String subtitle;
  final IconData icon;
  final Widget child;
  final Widget? action;
  final bool grouped;

  @override
  Widget build(BuildContext context) {
    final heading = SectionHeading(
      title: title,
      icon: icon,
      subtitle: subtitle,
    );
    final header = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (action == null)
          heading
        else
          LayoutBuilder(
            builder: (context, constraints) {
              if (constraints.maxWidth <
                  MediaQuery.textScalerOf(context).scale(440)) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [heading, const SizedBox(height: 8), action!],
                );
              }
              return Row(
                children: [
                  Expanded(child: heading),
                  const SizedBox(width: 16),
                  action!,
                ],
              );
            },
          ),
        const SizedBox(height: 18),
      ],
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        // Let the heading scroll too when it would crowd out the controls.
        final scale = MediaQuery.textScalerOf(context);
        final pinHeader =
            !constraints.hasBoundedHeight ||
            (constraints.maxHeight >= scale.scale(240) &&
                constraints.maxWidth >= scale.scale(280));
        Widget body = pinHeader
            ? child
            : Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [header, child],
              );
        if (constraints.hasBoundedHeight) {
          body = SingleChildScrollView(
            physics: const AlwaysScrollableScrollPhysics(),
            child: body,
          );
        }
        body = grouped
            ? RoundedScrollCard(inset: 10, child: body)
            : RoundedScrollViewport(radius: 20, child: body);
        if (!pinHeader) return body;
        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            header,
            if (constraints.hasBoundedHeight) Flexible(child: body) else body,
          ],
        );
      },
    );
  }
}

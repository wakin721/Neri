part of 'main_window.dart';

class _NavigationRailEntry {
  const _NavigationRailEntry({
    required this.label,
    required this.icon,
    required this.selectedIcon,
  });

  final String label;
  final IconData icon;
  final IconData selectedIcon;
}

class _AvailableSoftwareUpdate {
  const _AvailableSoftwareUpdate({
    required this.release,
    required this.installDirectory,
  });

  final AppUpdateRelease release;
  final Directory installDirectory;
}

class _NativeNavigationRail extends StatelessWidget {
  const _NativeNavigationRail({
    required this.guideTargets,
    required this.selectedIndex,
    required this.entries,
    required this.onDestinationSelected,
  });

  final int selectedIndex;
  final OnboardingTargets guideTargets;
  final List<_NavigationRailEntry> entries;
  final ValueChanged<int> onDestinationSelected;

  // Include the former rail/content gutter so destinations are centered in
  // the entire visible sidebar while the content boundary stays in place.
  static const _width = 88.0;

  @override
  Widget build(BuildContext context) {
    // Keep the native, fixed rail and its stable Windows semantics tree.
    return NavigationRail(
      backgroundColor: Colors.transparent,
      labelType: NavigationRailLabelType.all,
      minWidth: _width,
      selectedIndex: selectedIndex,
      groupAlignment: -1,
      scrollable: true,
      leading: const SizedBox(height: 16),
      useIndicator: true,
      onDestinationSelected: onDestinationSelected,
      destinations: [
        for (final (index, entry) in entries.indexed)
          NavigationRailDestination(
            icon: Icon(entry.icon),
            selectedIcon: NeriEntrance(
              key: ValueKey(selectedIndex == index),
              initialScale: .78,
              offset: 0,
              child: Icon(entry.selectedIcon),
            ),
            label: Padding(
              padding: const EdgeInsets.only(top: 2, bottom: 6),
              child: Text(
                entry.label,
                key: switch (entry.label) {
                  '预览' => guideTargets.preview,
                  '校验' => guideTargets.validation,
                  _ => null,
                },
              ),
            ),
          ),
      ],
    );
  }
}

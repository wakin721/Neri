import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../utils/species_search.dart';
import 'app_menu_style.dart';

class ValidationTargets {
  const ValidationTargets({this.species = const {}, this.clusters = const {}});

  final Set<String> species;
  final Set<int> clusters;
  bool get isEmpty => species.isEmpty && clusters.isEmpty;

  String get summary => [
    if (species.isNotEmpty)
      species.length == 1 ? species.first : '${species.length} 个物种',
    if (clusters.isNotEmpty)
      clusters.length == 1 ? '簇${clusters.first}' : '${clusters.length} 个簇',
  ].join(' + ');
}

enum GroupValidationStatus {
  all('全部'),
  pending('未校验'),
  manualReview('需人工校验'),
  complete('已校验');

  const GroupValidationStatus(this.label);
  final String label;
}

enum SpeciesGroupOrder {
  standard('默认顺序'),
  nameAscending('物种名 · A → Z'),
  nameDescending('物种名 · Z → A'),
  mostFiles('文件数量 · 从多到少'),
  fewestFiles('文件数量 · 从少到多');

  const SpeciesGroupOrder(this.label);
  final String label;
}

typedef ValidationGroupView = ({
  GroupValidationStatus status,
  SpeciesGroupOrder order,
  ValidationTargets targets,
});

const defaultValidationGroupView = (
  status: GroupValidationStatus.all,
  order: SpeciesGroupOrder.standard,
  targets: ValidationTargets(),
);

typedef ValidationBoxFilters = ({
  String selected,
  Map<String, double> thresholds,
});

const defaultValidationBoxFilters = (
  selected: 'global',
  thresholds: <String, double>{'global': 0.25},
);

const validationFiltersKey = 'validation_filters';

Map<String, dynamic> encodeValidationFilters(
  ValidationGroupView view,
  ValidationBoxFilters boxes,
) => {
  'status': view.status.name,
  'order': view.order.name,
  'species': view.targets.species.toList()..sort(),
  'clusters': view.targets.clusters.toList()..sort(),
  'selected': boxes.selected,
  'thresholds': boxes.thresholds,
};

(ValidationGroupView, ValidationBoxFilters) decodeValidationFilters(
  Object? raw,
) {
  if (raw is! Map) {
    return (defaultValidationGroupView, defaultValidationBoxFilters);
  }
  final names = raw['species'];
  final numbers = raw['clusters'];
  final targets = ValidationTargets(
    species: names is List
        ? names
              .whereType<String>()
              .map((s) => s.trim())
              .where((s) => s.isNotEmpty)
              .toSet()
        : const {},
    clusters: numbers is List
        ? numbers.whereType<int>().where((n) => n > 0).toSet()
        : const {},
  );
  final view = (
    status:
        GroupValidationStatus.values
            .where((v) => v.name == raw['status'])
            .firstOrNull ??
        GroupValidationStatus.all,
    order:
        SpeciesGroupOrder.values
            .where((v) => v.name == raw['order'])
            .firstOrNull ??
        SpeciesGroupOrder.standard,
    targets: targets.isEmpty ? const ValidationTargets() : targets,
  );
  final thresholds = {...defaultValidationBoxFilters.thresholds};
  final saved = raw['thresholds'];
  if (saved is Map) {
    for (final entry in saved.entries) {
      final key = entry.key;
      final value = entry.value;
      if (key is String &&
          key.trim().isNotEmpty &&
          value is num &&
          value >= 0.05 &&
          value <= 0.95) {
        thresholds[key.trim()] = value.toDouble();
      }
    }
  }
  final selected = raw['selected'];
  return (
    view,
    (
      selected: selected is String && selected.trim().isNotEmpty
          ? selected.trim()
          : 'global',
      thresholds: thresholds,
    ),
  );
}

class ValidationGroupMenu extends StatelessWidget {
  const ValidationGroupMenu({
    super.key,
    required this.view,
    required this.availableTargets,
    required this.onChanged,
  });

  final ValidationGroupView view;
  final ValueListenable<ValidationTargets?> availableTargets;
  final ValueChanged<ValidationGroupView>? onChanged;

  @override
  Widget build(BuildContext context) {
    final active = view != defaultValidationGroupView;
    final compact = MediaQuery.sizeOf(context).width < 680;
    final theme = Theme.of(context);
    final targets = view.targets;
    Future<void> pickTargets() async {
      final selection = await showDialog<ValidationTargets>(
        context: context,
        builder: (_) => ValueListenableBuilder<ValidationTargets?>(
          valueListenable: availableTargets,
          builder: (_, available, _) =>
              _TargetPicker(available: available, selected: targets),
        ),
      );
      if (!context.mounted || selection == null) return;
      onChanged?.call((
        status: view.status,
        order: view.order,
        targets: selection,
      ));
    }

    Widget heading(String title) => Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 4),
      child: Text(
        title,
        style: theme.textTheme.labelMedium?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );

    Widget option(String label, ValidationGroupView next) {
      final selected = view == next;
      return MenuItemButton(
        closeOnActivate: false,
        style: appMenuItemStyle(context, selected: selected).copyWith(
          minimumSize: const WidgetStatePropertyAll(Size(200, 40)),
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        ),
        leadingIcon: selected
            ? const Icon(Icons.check_rounded, size: 20)
            : const SizedBox(width: 20),
        onPressed: onChanged == null ? null : () => onChanged!(next),
        child: Text(label),
      );
    }

    return MenuAnchor(
      alignmentOffset: const Offset(0, 8),
      consumeOutsideTap: true,
      clipBehavior: Clip.antiAlias,
      style: appDropdownMenuStyle(context).copyWith(
        alignment: AlignmentDirectional.bottomStart,
        maximumSize: WidgetStatePropertyAll(
          Size(
            double.infinity,
            (MediaQuery.sizeOf(context).height - kToolbarHeight - 24).clamp(
              120.0,
              620.0,
            ),
          ),
        ),
      ),
      menuChildren: [
        MenuItemButton(
          leadingIcon: const Icon(Icons.category_outlined, size: 20),
          trailingIcon: const Icon(Icons.chevron_right_rounded, size: 20),
          onPressed: onChanged == null ? null : pickTargets,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text('物种和聚类簇'),
              if (!targets.isEmpty)
                SizedBox(
                  width: 152,
                  child: Text(
                    targets.summary,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.primary,
                    ),
                  ),
                ),
            ],
          ),
        ),
        const Divider(height: 8, indent: 12, endIndent: 12),
        heading('校验状态'),
        for (final status in GroupValidationStatus.values)
          option(status.label, (
            status: status,
            order: view.order,
            targets: targets,
          )),
        const Divider(height: 8, indent: 12, endIndent: 12),
        heading('排序方式'),
        for (final order in SpeciesGroupOrder.values)
          option(order.label, (
            status: view.status,
            order: order,
            targets: targets,
          )),
        const Divider(height: 8, indent: 12, endIndent: 12),
        MenuItemButton(
          leadingIcon: const Icon(Icons.restart_alt_rounded, size: 20),
          onPressed: active && onChanged != null
              ? () => onChanged!(defaultValidationGroupView)
              : null,
          child: const Text('恢复默认'),
        ),
      ],
      builder: (context, controller, _) {
        void toggle() =>
            controller.isOpen ? controller.close() : controller.open();
        final press = onChanged == null ? null : toggle;
        final icon = Badge(
          isLabelVisible: active,
          backgroundColor: theme.colorScheme.primary,
          child: const Icon(Icons.filter_list_rounded, size: 20),
        );
        const key = ValueKey('validation-group-filter');
        return Tooltip(
          message: active
              ? [
                  if (!targets.isEmpty) targets.summary,
                  view.status.label,
                  view.order.label,
                ].join(' · ')
              : '筛选和排序物种分组',
          child: compact
              ? IconButton.filledTonal(key: key, onPressed: press, icon: icon)
              : FilledButton.tonal(
                  key: key,
                  onPressed: press,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      icon,
                      const SizedBox(width: 8),
                      Text(
                        targets.clusters.length == 1 && targets.species.isEmpty
                            ? '簇${targets.clusters.first}'
                            : view.status == GroupValidationStatus.all
                            ? '筛选'
                            : view.status.label,
                      ),
                      const SizedBox(width: 4),
                      const Icon(Icons.arrow_drop_down_rounded),
                    ],
                  ),
                ),
        );
      },
    );
  }
}

class _TargetPicker extends StatefulWidget {
  const _TargetPicker({required this.available, required this.selected});

  final ValidationTargets? available;
  final ValidationTargets selected;

  @override
  State<_TargetPicker> createState() => _TargetPickerState();
}

class _TargetPickerState extends State<_TargetPicker> {
  late final species = {...widget.selected.species};
  late final clusters = {...widget.selected.clusters};
  List<String> names = const [];
  List<int> numbers = const [];
  SpeciesSearchIndex speciesIndex = SpeciesSearchIndex(const <String>[]);
  String nameQuery = '';
  String numberQuery = '';

  @override
  void initState() {
    super.initState();
    _updateChoices();
  }

  @override
  void didUpdateWidget(_TargetPicker oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.available != widget.available) _updateChoices();
  }

  void _updateChoices() {
    final available = widget.available;
    if (available == null) {
      names = const [];
      numbers = const [];
      speciesIndex = SpeciesSearchIndex(const <String>[]);
      nameQuery = '';
      numberQuery = '';
      return;
    }
    names = available.species.toList()..sort();
    numbers = available.clusters.toList()..sort();
    speciesIndex = SpeciesSearchIndex(names);
    species.retainAll(available.species);
    clusters.retainAll(available.clusters);
  }

  Widget choices<T>({
    required String title,
    required List<T> values,
    required int total,
    required Set<T> selected,
    required String Function(T) label,
    required Widget searchField,
  }) {
    return Expanded(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  '$title（$total）',
                  style: Theme.of(context).textTheme.titleSmall,
                ),
              ),
              TextButton(
                onPressed: selected.isEmpty
                    ? null
                    : () => setState(selected.clear),
                child: Text(
                  selected.isEmpty ? '不限' : '清除 (${selected.length})',
                ),
              ),
            ],
          ),
          searchField,
          const SizedBox(height: 6),
          Expanded(
            child: values.isEmpty
                ? Center(
                    child: Text(total == 0 ? '当前目录暂无$title' : '没有匹配的$title'),
                  )
                : ListView.builder(
                    primary: false,
                    itemCount: values.length,
                    itemBuilder: (context, index) {
                      final value = values[index];
                      return CheckboxListTile(
                        controlAffinity: ListTileControlAffinity.leading,
                        contentPadding: EdgeInsets.zero,
                        dense: true,
                        title: Text(label(value)),
                        value: selected.contains(value),
                        onChanged: (checked) => setState(() {
                          if (checked == true) {
                            selected.add(value);
                          } else {
                            selected.remove(value);
                          }
                        }),
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('物种和聚类簇'),
      content: SizedBox(
        width: 520,
        height: 360,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '直接勾选已有物种或簇，可多选。两栏都选时需同时满足。',
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 8),
            if (widget.available == null)
              const Expanded(
                child: Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 12),
                      Text('正在加载物种和聚类簇…'),
                    ],
                  ),
                ),
              )
            else
              Expanded(
                child: Row(
                  children: [
                    choices<String>(
                      title: '物种',
                      total: names.length,
                      values: speciesIndex.search(nameQuery),
                      selected: species,
                      label: (name) => name,
                      searchField: TextField(
                        key: const ValueKey('validation-group-species-search'),
                        decoration: const InputDecoration(
                          isDense: true,
                          hintText: '搜索物种',
                          prefixIcon: Icon(Icons.search_rounded, size: 20),
                          border: OutlineInputBorder(),
                        ),
                        onChanged: (text) =>
                            setState(() => nameQuery = text.trim()),
                      ),
                    ),
                    const VerticalDivider(width: 32),
                    choices<int>(
                      title: '聚类簇',
                      total: numbers.length,
                      values: numbers
                          .where(
                            (n) =>
                                numberQuery.isEmpty ||
                                n.toString() == numberQuery,
                          )
                          .toList(),
                      selected: clusters,
                      label: (n) => '簇$n',
                      searchField: TextField(
                        decoration: const InputDecoration(
                          isDense: true,
                          hintText: '搜索簇编号',
                          prefixIcon: Icon(Icons.search_rounded, size: 20),
                          border: OutlineInputBorder(),
                        ),
                        onChanged: (text) => setState(() {
                          numberQuery = text.trim().replaceFirst(
                            RegExp(r'^簇?\s*#?\s*'),
                            '',
                          );
                        }),
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text('取消'),
        ),
        FilledButton(
          onPressed: widget.available == null
              ? null
              : () => Navigator.pop(
                  context,
                  species.isEmpty && clusters.isEmpty
                      ? const ValidationTargets()
                      : ValidationTargets(
                          species: Set.unmodifiable(species),
                          clusters: Set.unmodifiable(clusters),
                        ),
                ),
          child: const Text('应用'),
        ),
      ],
    );
  }
}

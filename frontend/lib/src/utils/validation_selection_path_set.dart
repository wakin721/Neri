import 'dart:collection';

/// Maintains selected group signatures alongside a mutable path selection.
class ValidationSelectionPathSet extends SetBase<String> {
  ValidationSelectionPathSet(this._signatureForPath);

  final String? Function(String path) _signatureForPath;
  final Set<String> _paths = <String>{};
  final Map<String, int> _signatureCounts = <String, int>{};

  @override
  int get length => _paths.length;

  @override
  bool get isEmpty => _paths.isEmpty;

  @override
  Iterator<String> get iterator => _paths.iterator;

  @override
  Set<String> toSet() => Set<String>.of(_paths);

  bool hasSelectedGroup(String signature) =>
      _signatureCounts.containsKey(signature);

  Iterable<String> get selectedGroupSignatures => _signatureCounts.keys;

  void refreshGroupSignatures() {
    _signatureCounts.clear();
    for (final path in _paths) {
      _addSignature(path);
    }
  }

  void _addSignature(String path) {
    final signature = _signatureForPath(path);
    if (signature == null || signature.isEmpty) return;
    _signatureCounts[signature] = (_signatureCounts[signature] ?? 0) + 1;
  }

  void _removeSignature(String path) {
    final signature = _signatureForPath(path);
    if (signature == null || signature.isEmpty) return;
    final count = (_signatureCounts[signature] ?? 0) - 1;
    if (count <= 0) {
      _signatureCounts.remove(signature);
    } else {
      _signatureCounts[signature] = count;
    }
  }

  @override
  bool add(String value) {
    if (!_paths.add(value)) return false;
    _addSignature(value);
    return true;
  }

  @override
  void addAll(Iterable<String> elements) {
    for (final element in elements) {
      add(element);
    }
  }

  @override
  bool contains(Object? element) => _paths.contains(element);

  @override
  String? lookup(Object? element) => _paths.lookup(element);

  @override
  bool remove(Object? value) {
    if (value is! String || !_paths.remove(value)) return false;
    _removeSignature(value);
    return true;
  }

  @override
  void removeAll(Iterable<Object?> elements) {
    for (final element in elements.toList(growable: false)) {
      remove(element);
    }
  }

  @override
  void retainAll(Iterable<Object?> elements) {
    final retained = elements.toSet();
    removeWhere((path) => !retained.contains(path));
  }

  @override
  void removeWhere(bool Function(String element) test) {
    final removed = _paths.where(test).toList(growable: false);
    for (final path in removed) {
      remove(path);
    }
  }

  @override
  void clear() {
    _paths.clear();
    _signatureCounts.clear();
  }
}

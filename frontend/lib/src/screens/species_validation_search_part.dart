part of 'species_validation_screen.dart';

class _SimilarSearchRun {
  _SimilarSearchRun(this.api, this.id);

  final NeriApiClient api;
  final String id;
  final cancelled = Completer<SimilarRejectionSearchResult?>();

  void cancel() {
    if (cancelled.isCompleted) return;
    cancelled.complete(null);
    unawaited(api.cancelSimilarSearch(id).catchError((_) {}));
  }
}

extension _SpeciesValidationSearch on SpeciesValidationScreenState {
  Future<SimilarRejectionSearchResult?> _searchWithProgress({
    required bool rerank,
    required Future<SimilarRejectionSearchResult> Function(String id) search,
  }) async {
    if (!mounted || _similarSearch != null) return null;
    final run = _SimilarSearchRun(widget.apiClient, _newFeedbackOperationId());
    _similarSearch = run;
    // Use the same modal above the validation page and the reranking dialog.
    // Removing this entry never pops a route the user navigated to meanwhile.
    final overlay = OverlayEntry(
      builder: (_) => _SimilarSearchProgressCard(run: run, rerank: rerank),
    );
    Overlay.of(context).insert(overlay);
    try {
      return await Future.any<SimilarRejectionSearchResult?>([
        search(run.id),
        run.cancelled.future,
      ]);
    } on TimeoutException {
      run.cancel();
      throw const _FalsePositiveSearchException('检索超时，请重试');
    } finally {
      overlay.remove();
      overlay.dispose();
      if (identical(_similarSearch, run)) _similarSearch = null;
    }
  }
}

class _SimilarSearchProgressCard extends StatefulWidget {
  const _SimilarSearchProgressCard({required this.run, required this.rerank});
  final _SimilarSearchRun run;
  final bool rerank;

  @override
  State<_SimilarSearchProgressCard> createState() =>
      _SimilarSearchProgressCardState();
}

class _SimilarSearchProgressCardState
    extends State<_SimilarSearchProgressCard> {
  Timer? _timer;
  SimilarSearchProgress? _progress;

  @override
  void initState() {
    super.initState();
    _schedule();
  }

  void _schedule() {
    _timer = Timer(const Duration(milliseconds: 300), _poll);
  }

  Future<void> _poll() async {
    final run = widget.run;
    try {
      final next = await run.api.similarSearchProgress(run.id);
      if (mounted && !run.cancelled.isCompleted && next != null) {
        setState(() => _progress = next);
      }
    } catch (_) {
      // A transient progress failure must not discard the main search.
    }
    if (mounted && !run.cancelled.isCompleted) _schedule();
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final status = _progress;
    final fraction = status != null && status.total > 0
        ? status.progress
        : null;
    final phase = status?.phase ?? '';
    final theme = Theme.of(context);
    return Focus(
      autofocus: true,
      onKeyEvent: (_, event) {
        if (event.logicalKey != LogicalKeyboardKey.escape) {
          return KeyEventResult.ignored;
        }
        if (event is KeyDownEvent) widget.run.cancel();
        return KeyEventResult.handled;
      },
      child: Stack(
        fit: StackFit.expand,
        children: [
          const ModalBarrier(dismissible: false, color: Colors.black26),
          Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 440),
              child: Card(
                key: const ValueKey('similar-search-progress'),
                margin: const EdgeInsets.all(24),
                child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              widget.rerank ? '重新排列相似拒识框' : '搜索相似拒识框',
                              style: theme.textTheme.titleSmall,
                            ),
                          ),
                          if (fraction != null)
                            Text(
                              '${(fraction * 100).round()}%',
                              style: theme.textTheme.titleSmall,
                            ),
                        ],
                      ),
                      const SizedBox(height: 12),
                      LinearProgressIndicator(value: fraction, minHeight: 7),
                      const SizedBox(height: 10),
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              [
                                phase.isEmpty ? '正在准备检索…' : phase,
                                if (status != null && status.total > 0)
                                  '${status.completed}/${status.total} ${status.unit}'
                                      .trim()
                                else if (status != null && status.completed > 0)
                                  '已检查 ${status.completed} 个${status.unit}',
                              ].join(' · '),
                              style: theme.textTheme.bodySmall,
                            ),
                          ),
                          TextButton(
                            key: const ValueKey('similar-search-cancel'),
                            onPressed: widget.run.cancel,
                            child: const Text('取消'),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

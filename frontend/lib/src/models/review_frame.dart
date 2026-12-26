import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' show Rect;

/// Full, unannotated photo or video frame. Coordinates are normalized to the
/// decoded image. The first rectangle is the selected observation.
class ReviewFrame {
  const ReviewFrame(this.bytes, {this.boxes = const []});

  final Uint8List bytes;
  final List<Rect> boxes;

  factory ReviewFrame.fromJson(Map<String, dynamic> json) {
    final encoded = json['image_base64'];
    final raw = json['boxes'];
    if (encoded is! String || encoded.isEmpty || raw is! List) {
      throw const FormatException('原图数据不完整');
    }
    final boxes = <Rect>[];
    for (final row in raw) {
      if (row is! List ||
          row.length != 4 ||
          !row.every((v) => v is num && v.isFinite && v >= 0 && v <= 1)) {
        throw const FormatException('识别框坐标无效');
      }
      final values = row.cast<num>();
      final rect = Rect.fromLTRB(
        values[0].toDouble(),
        values[1].toDouble(),
        values[2].toDouble(),
        values[3].toDouble(),
      );
      if (rect.isEmpty) throw const FormatException('识别框尺寸无效');
      boxes.add(rect);
    }
    return ReviewFrame(base64Decode(encoded), boxes: boxes);
  }
}

typedef ReviewFrameLoader = Future<ReviewFrame> Function(String observationId);

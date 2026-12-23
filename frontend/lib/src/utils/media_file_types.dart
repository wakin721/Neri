const imageMediaExtensions = <String>{
  'png',
  'jpg',
  'jpeg',
  'bmp',
  'gif',
  'tiff',
  'webp',
};

const videoMediaExtensions = <String>{
  'mp4',
  'avi',
  'mov',
  'mkv',
  'wmv',
  'flv',
  'webm',
  'm4v',
  'ts',
};

final previewVideoMediaExtensions = videoMediaExtensions
    .where((extension) => extension != 'm4v' && extension != 'ts')
    .toSet();

const supportedMediaExtensions = <String>{
  ...imageMediaExtensions,
  ...videoMediaExtensions,
};

String _normalizedFileType(String value) {
  final normalized = value.trim().toLowerCase();
  return normalized.startsWith('.') ? normalized.substring(1) : normalized;
}

bool isImageFileType(String value) {
  return imageMediaExtensions.contains(_normalizedFileType(value));
}

bool isVideoFileType(
  String value, {
  Set<String> extensions = videoMediaExtensions,
}) {
  return extensions.contains(_normalizedFileType(value));
}

bool isMediaFileType(String value) {
  return supportedMediaExtensions.contains(_normalizedFileType(value));
}

bool isSupportedMediaPath(String path) {
  final normalizedPath = path.trim().toLowerCase();
  final fileName = normalizedPath.split(RegExp(r'[/\\]')).last;
  final separator = fileName.lastIndexOf('.');
  if (separator < 0 || separator == fileName.length - 1) return false;
  return isMediaFileType(fileName.substring(separator + 1));
}

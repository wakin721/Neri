"""Shared Microsoft transfer endpoints for the desktop and the two services."""
from urllib.parse import urlsplit


def _allowed(url: str, *, upload: bool) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != 'https' or parsed.username is not None
                or parsed.password is not None or parsed.port not in (None, 443)):
            return False
        host = (parsed.hostname or '').lower()
    except ValueError:
        return False
    if host.endswith(('.1drv.com', '.sharepoint.com')):
        return True
    # The upload broker only issues sessions on the personal "my" endpoint.
    if upload:
        return host == 'my.microsoftpersonalcontent.com'
    return host.endswith('.microsoftpersonalcontent.com')


def valid_download_url(url: str) -> bool:
    return _allowed(url, upload=False)


def valid_upload_url(url: str) -> bool:
    return _allowed(url, upload=True)

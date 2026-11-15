"""Keeps credentials out of logs.

`requests` puts the full request URL (query string included) in its exception messages,
so logging `str(exc)` for an FMP call writes the API key to the log. Anything that logs
an exception raised by an HTTP call goes through `redact_secrets` first.
"""

import re

_SECRET = re.compile(r"(?i)\b(apikey|api_key|api-key|access_token|token)=([^&\s'\"]+)")


def redact_secrets(text) -> str:
    return _SECRET.sub(lambda m: f"{m.group(1)}=***", str(text))

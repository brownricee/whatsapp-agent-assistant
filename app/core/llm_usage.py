"""What one Messages API call cost in input tokens, as ``agent_runs`` records it.

The API's ``input_tokens`` leaves out what was read from or written to the prompt cache. The
stored ``input_tokens`` is the total the model read (uncached + cache read + cache write), so
"tokens per message" means the same with and without caching; the cache share is stored beside
it, which is what tells cost.
"""

from dataclasses import dataclass

from anthropic.types import Usage


@dataclass(frozen=True)
class InputUsage:
    total: int  # every input token the model read
    cache_read: int  # of those, read from the cache (a small fraction of the input price)
    cache_write: int  # of those, written to the cache (1.25x the input price)


def input_usage(usage: Usage) -> InputUsage:
    """From a response's ``usage``; the cache fields are None when the API leaves them out."""
    read = usage.cache_read_input_tokens or 0
    write = usage.cache_creation_input_tokens or 0
    return InputUsage(total=usage.input_tokens + read + write, cache_read=read, cache_write=write)

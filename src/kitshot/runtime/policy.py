"""Shared connection and retry bounds for the running application."""

BUSY_TIMEOUT_MS = 60_000
SKIP_TIMEOUT = 5.0
"""Seconds to check the current drawing, deliver Skip and confirm the matching claim."""

FM_POLL_SECONDS = 30.0
"""Worker checks while FM27 runs, and retry delay after a service-loop error."""

IDLE_UNLOAD_SECONDS = 300.0
"""Release resident drawing and cutout models after five minutes without use."""

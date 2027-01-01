"""Native WebView2 profiling requires explicit user opt-in."""

import os
import sys

import pytest
from support.web_profile import Workload, native_windows


@pytest.mark.windows_only
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("KITSHOT_TEST_WEB_PROFILE") != "1",
    reason="explicit native Windows WebView2 profile opt-in required",
)
def test_native_webview_profile(tmp_path):
    result = native_windows(tmp_path, Workload(25), repeats=1, dwell=3)
    assert result["engine"] == "WebView2"
    assert not result["failures"]
    assert result["episode_count"] == result["expected_episode_count"]
    assert result["server"]["active_requests"] == 0

import pytest
from support.hub import run_with_fresh_hub


def test_fresh_hub_blocks_the_http_client_at_the_socket(tmp_path):
    pytest.importorskip("httpx2")
    run_with_fresh_hub(
        tmp_path,
        """
        import httpx2
        import pytest

        with httpx2.Client(trust_env=False) as client:
            with pytest.raises(AssertionError, match="^unexpected network access$"):
                client.get("http://127.0.0.1:1/")
        """,
        allow_blocked=True,
    )


def test_fresh_hub_fails_when_the_client_swallows_a_blocked_attempt(tmp_path):
    pytest.importorskip("httpx2")
    with pytest.raises(AssertionError, match="unexpected network access"):
        run_with_fresh_hub(
            tmp_path,
            """
            import httpx2

            with httpx2.Client(trust_env=False) as client:
                try:
                    client.get("http://127.0.0.1:1/")
                except BaseException:
                    pass
            """,
        )

import pytest
from unittest.mock import MagicMock, patch

from slowapi.util import get_remote_address

from app.limiter import limiter
from app.main import cloud_explain, local_personalize

pytestmark = pytest.mark.unit


# -----------------------------------------------------------------------------
# LIMITER UNIT TESTS
# -----------------------------------------------------------------------------

def test_limiter_configuration():
    """
    Verify that the limiter is configured with the correct key function.
    SlowAPI stores this internally as _key_func.
    """
    assert limiter._key_func == get_remote_address


# -----------------------------------------------------------------------------
# CLOUD (GEMINI) UNIT TESTS
# -----------------------------------------------------------------------------

def test_cloud_explain_success():
    """
    cloud_explain should return the explanation text
    when Gemini API responds successfully.
    """

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content="Mock Gemini explanation"))
    ]

    with patch("app.main.cloud_client.chat.completions.create") as mock_create:
        mock_create.return_value = mock_response

        result = cloud_explain("Agentic AI")

        assert isinstance(result, str)
        assert "Mock Gemini explanation" in result
        mock_create.assert_called_once()


def test_cloud_explain_api_failure():
    """
    cloud_explain should raise an exception
    if the Gemini client fails.
    """

    with patch(
        "app.main.cloud_client.chat.completions.create",
        side_effect=Exception("Gemini API error")
    ):
        with pytest.raises(Exception):
            cloud_explain("Agentic AI")


# -----------------------------------------------------------------------------
# LOCAL (OLLAMA) UNIT TESTS
# -----------------------------------------------------------------------------

def test_local_personalize_when_local_not_ready():
    """
    local_personalize should raise HTTPException
    when LOCAL_READY is False.
    """

    with patch("app.main.LOCAL_READY", False):
        with pytest.raises(Exception):
            local_personalize("Some explanation")


def test_local_personalize_success():
    """
    local_personalize should return personalized text
    when Ollama responds successfully.
    """

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content="Personalized explanation"))
    ]

    with patch("app.main.LOCAL_READY", True):
        with patch(
            "app.main.local_client.chat.completions.create"
        ) as mock_create:
            mock_create.return_value = mock_response

            result = local_personalize("Cloud explanation")

            assert isinstance(result, str)
            assert "Personalized explanation" in result
            mock_create.assert_called_once()


def test_local_personalize_ollama_failure():
    """
    local_personalize should propagate errors
    if Ollama client fails.
    """

    with patch("app.main.LOCAL_READY", True):
        with patch(
            "app.main.local_client.chat.completions.create",
            side_effect=Exception("Ollama failure")
        ):
            with pytest.raises(Exception):
                local_personalize("Cloud explanation")

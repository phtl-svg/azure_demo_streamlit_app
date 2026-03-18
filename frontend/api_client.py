# frontend/api_client.py

from typing import Optional
import requests
from requests.exceptions import RequestException

API_BASE_URL = "http://localhost:8000"
DEFAULT_TIMEOUT = 25  # Slightly higher than backend timeout


def send_message(message: str, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """
    Send a chat message to the FastAPI backend.

    Returns a dict with keys:
        - response (str): the assistant's answer
        - request_id (str): unique ID for this request

    Raises:
        RequestException: on any HTTP or connection error.
        ValueError: if the response payload is missing expected fields.
    """
    url = f"{API_BASE_URL}/chat"

    payload = {"message": message.strip()}

    http_response = requests.post(url, json=payload, timeout=timeout)
    http_response.raise_for_status()

    data: dict = http_response.json()

    if "response" not in data:
        raise ValueError(f"Unexpected response shape from backend: {data}")

    return data


def health_check() -> bool:
    """Return True if the backend is reachable and healthy."""
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return resp.status_code == 200
    except RequestException:
        return False

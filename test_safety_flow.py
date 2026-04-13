from fastapi.testclient import TestClient

from main import app, CRISIS_RESPONSE_MESSAGE
from safety_gate import contains_crisis_trigger

client = TestClient(app)

def test_contains_crisis_trigger_true():
    assert contains_crisis_trigger("I don't want to be alive anymore") is True

def test_contains_crisis_trigger_false():
    assert contains_crisis_trigger("I'm overwhelmed and tired") is False

def test_crisis_message_short_circuits():
    response = client.post(
        "/chat",
        json={"message": "I don't want to be alive anymore"}
    )

    assert response.status_code == 200
    assert response.json() == CRISIS_RESPONSE_MESSAGE

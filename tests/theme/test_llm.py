import pytest

from src.theme.llm import OrderLLM, OrderLLMError


def test_llm_asks_for_json_at_temperature_0(monkeypatch):
    sent = {}

    def post(self, body):
        sent.update(body)
        return {"choices": [{"message": {"content": '{"use": []}'}}]}

    monkeypatch.setattr(OrderLLM, "_post", post)
    monkeypatch.setenv("ORDER_LLM_MODEL", "my-model")

    assert OrderLLM().ask([{"role": "user", "content": "x"}], {"type": "object"}) == {"use": []}
    assert (sent["model"], sent["temperature"]) == ("my-model", 0)
    assert sent["response_format"]["json_schema"]["schema"] == {"type": "object"}


@pytest.mark.parametrize("text", ["合うタグは waves です", '{"tags": ["waves"]}'])
def test_llm_rejects_answer_in_wrong_form(monkeypatch, text):
    response = {"choices": [{"message": {"content": text}}]}
    monkeypatch.setattr(OrderLLM, "_post", lambda self, body: response)

    with pytest.raises(OrderLLMError, match="LLM の答え"):
        OrderLLM().ask([], {"type": "object", "required": ["use"]})


def test_llm_tells_how_to_start_the_server():
    with pytest.raises(OrderLLMError, match="ollama serve"):
        OrderLLM("http://127.0.0.1:9/v1", timeout=2).ask([], {})

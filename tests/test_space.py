from gradio_client import Client

SPACE_ID = "Majovzco/bert-tripadvisor-rooms"

def get_client():
    return Client(SPACE_ID)

def test_positive_review_is_good():
    client = get_client()
    result = client.predict(
        "The room was spotless, spacious and quiet, with a very comfortable bed and a great view. I slept perfectly and would definitely stay again.",
        api_name="/predict",
    )
    text_output = str(result)
    assert "GOOD" in text_output, f"Se esperaba GOOD, se obtuvo: {text_output}"

def test_negative_review_is_bad():
    client = get_client()
    result = client.predict(
        "The room was dirty, tiny and noisy, the bed was uncomfortable and the bathroom smelled bad. I would not stay here again.",
        api_name="/predict",
    )
    text_output = str(result)
    assert "BAD" in text_output, f"Se esperaba BAD, se obtuvo: {text_output}"

def test_long_review_runs_without_error():
    client = get_client()
    long_text = (
        "We stayed at this hotel for five nights during a busy conference week. "
        "Check-in was fast and the lobby looks modern, but the room had carpet stains, "
        "curtains that did not close, flat pillows, small bathroom, fluctuating shower temperature, "
        "and hallway noise early in the morning. "
    ) * 3
    result = client.predict(long_text, api_name="/predict")
    assert result is not None and len(str(result)) > 0

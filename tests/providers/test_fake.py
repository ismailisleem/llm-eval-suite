from llm_eval_suite.providers.fake import FakeProvider


def test_fake_provider_initialization():
    provider = FakeProvider()
    assert provider.name == "fake"
    assert provider.responses == []
    assert provider.embedding_dim == 8
    assert provider.calls == []


def test_fake_provider_with_custom_responses():
    responses = ["response1", "response2"]
    provider = FakeProvider(responses=responses)
    assert provider.responses == responses


def test_fake_provider_generate_cycles():
    responses = ["response1", "response2", "response3"]
    provider = FakeProvider(responses=responses)

    # Generate 5 times to ensure cycling
    result1 = provider.generate("prompt1")
    result2 = provider.generate("prompt2")
    result3 = provider.generate("prompt3")
    result4 = provider.generate("prompt4")
    result5 = provider.generate("prompt5")

    assert result1.text == "response1"
    assert result2.text == "response2"
    assert result3.text == "response3"
    assert result4.text == "response1"  # Cycling back
    assert result5.text == "response2"  # Next in cycle


def test_fake_provider_generate_default():
    provider = FakeProvider()

    result = provider.generate("prompt1")

    assert result.text == "fake response"
    assert result.raw["prompt"] == "prompt1"
    assert result.raw["system"] is None
    assert result.raw["params"] == {}


def test_fake_provider_calls_recorded():
    provider = FakeProvider()

    provider.generate("prompt1")
    provider.generate("prompt2")

    assert provider.calls == ["prompt1", "prompt2"]


def test_fake_provider_deterministic_embeddings():
    provider = FakeProvider(embedding_dim=4)

    texts = ["hello", "world", "hello"]  # Note: "hello" appears twice
    vectors = provider.embed(texts)

    assert len(vectors) == 3
    assert len(vectors[0]) == 4
    assert len(vectors[1]) == 4
    assert len(vectors[2]) == 4

    # Same text should produce same vector
    assert vectors[0] == vectors[2]

    # Different texts should produce different vectors
    assert vectors[0] != vectors[1]

"""Tests for the Cohere embedding request built by the gateway.

Cohere Embed v3 on Bedrock rejects any text over 2048 characters, so the gateway trims each text to
that length instead of letting one long input fail the whole request.
"""

from unittest import mock

import pytest

# api.models.bedrock creates boto3 clients, lists models and loads the tiktoken
# encoding when imported. Stub those so the import makes no network calls.
with mock.patch("boto3.client"), mock.patch("tiktoken.get_encoding"):
    from api.models.bedrock import COHERE_V3_MAX_CHARS, CohereEmbeddingsModel

from api.schema import EmbeddingsRequest

ENGLISH_V3 = "cohere.embed-english-v3"
MULTILINGUAL_V3 = "cohere.embed-multilingual-v3"


def texts(model, value) -> list[str]:
    return CohereEmbeddingsModel()._parse_args(EmbeddingsRequest(model=model, input=value))["texts"]


@pytest.mark.parametrize("model", [ENGLISH_V3, MULTILINGUAL_V3])
def test_v3_trims_a_long_string_to_the_limit(model):
    long_text = "a" * 4000
    assert texts(model, long_text) == [long_text[:COHERE_V3_MAX_CHARS]]


def test_v3_trims_each_text_in_a_list_and_leaves_short_ones_alone():
    result = texts(ENGLISH_V3, ["short", "b" * 2048, "c" * 2049])
    assert result == ["short", "b" * 2048, "c" * 2048]


def test_v3_keeps_the_start_of_the_text():
    assert texts(ENGLISH_V3, "start" + "x" * 5000)[0].startswith("start")


def test_other_cohere_models_are_not_trimmed():
    long_text = "d" * 4000
    assert texts("cohere.embed-v4:0", long_text) == [long_text]

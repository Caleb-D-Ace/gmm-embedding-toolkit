import pytest

from gmm_toolkit import OutOfVocabularyError, Vocab, WordFrequency
from conftest import TOY_VOCAB


@pytest.fixture
def vocab(toy_vocab_path):
    return Vocab.load(toy_vocab_path)


def test_load_round_trips_ids(vocab):
    assert len(vocab) == len(TOY_VOCAB)
    for word, (word_id, _count) in TOY_VOCAB.items():
        assert vocab.id(word) == word_id
        assert vocab.word(word_id) == word


def test_iterates_in_id_order(vocab):
    assert list(vocab) == list(TOY_VOCAB)


def test_lookup_is_case_and_whitespace_insensitive(vocab):
    assert vocab.id("BANK") == 0
    assert vocab.id("  River\n") == 1
    assert "Money" in vocab


def test_contains_rejects_missing_and_non_strings(vocab):
    assert "oak" not in vocab
    assert 0 not in vocab


def test_frequency(vocab):
    total = sum(count for _id, count in TOY_VOCAB.values())
    assert vocab.frequency("river") == WordFrequency(rank=1, count=30, share=30 / total)


def test_counts_is_read_only(vocab):
    assert list(vocab.counts) == [count for _id, count in TOY_VOCAB.values()]
    with pytest.raises(ValueError):
        vocab.counts[0] = 1

def test_returns_most_common_words(vocab):
    common_list = vocab.most_common(2)
    assert len(common_list) == 2
    assert vocab.frequency(common_list[0]).count > vocab.frequency(common_list[1]).count

def test_zero_most_common_words(vocab):
    assert len(vocab.most_common(0)) == 0

def test_negative_most_common_words(vocab):
    with pytest.raises(ValueError, match="0 or greater"):
        vocab.most_common(-1)
 
def test_oov_is_a_key_error_with_details(vocab):
    with pytest.raises(KeyError) as exc_info:
        vocab.id("Oak")
    err = exc_info.value
    assert isinstance(err, OutOfVocabularyError)
    assert err.word == "Oak"
    assert err.normalized == "oak"
    assert "stopword" in str(err)


@pytest.mark.parametrize("word", ["ice cream", "loch-ness", "don't"])
def test_oov_explains_multi_token_input(vocab, word):
    with pytest.raises(OutOfVocabularyError, match="splits it into"):
        vocab.id(word)


def test_oov_explains_no_word_characters(vocab):
    with pytest.raises(OutOfVocabularyError, match="no word characters"):
        vocab.id("!!!")


@pytest.mark.parametrize("bad_vocab, message", [
    ({"a": [0, 5], "b": [0, 3]}, "assigned to both"),
    ({"a": [0, 5], "b": [2, 3]}, "outside the expected range"),
])
def test_rejects_malformed_ids(bad_vocab, message):
    with pytest.raises(ValueError, match=message):
        Vocab(bad_vocab)

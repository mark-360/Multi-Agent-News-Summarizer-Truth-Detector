"""Unit tests for the LangGraph propaganda classifier tool."""

import pytest

from src.classifier.inference import PropagandaClassifier


@pytest.fixture(scope="module")
def clf():
    return PropagandaClassifier("models/bert_base_p2")


def test_output_schema_and_ranking(clf):
    neutral_article = (
        "City Council Approves Annual Transit Budget\n\n"
        "The city council voted 7 to 2 on Tuesday to approve next year's transit budget. "
        "Officials said the funds will cover bus maintenance and regular station repairs. "
        "Service schedules will remain unchanged through the winter quarter."
    )
    prop_article = (
        "Corrupt Elites Plot to Destroy Our Nation\n\n"
        "The radical, lying establishment is pushing a catastrophic hoax on hardworking citizens! "
        "Every patriotic family knows this shameful betrayal will ruin our future forever. "
        "Stand up now before these crooked traitors silence everyone who loves freedom."
    )

    neutral_res = clf.predict(neutral_article)
    prop_res = clf.predict(prop_article)

    expected_keys = {
        "article_propaganda_ratio",
        "max_sentence_score",
        "mean_sentence_score",
        "flagged_sentence_count",
        "total_sentence_count",
        "threshold_used",
        "top_flagged_sentences",
        "latency_ms",
    }
    for res in (neutral_res, prop_res):
        assert set(res.keys()) == expected_keys
        assert 0.0 <= res["article_propaganda_ratio"] <= 1.0
        assert 0.0 <= res["max_sentence_score"] <= 1.0
        assert 0.0 <= res["mean_sentence_score"] <= 1.0
        assert len(res["top_flagged_sentences"]) <= 5
        top_scores = [item["score"] for item in res["top_flagged_sentences"]]
        assert top_scores == sorted(top_scores, reverse=True)
        assert all(s >= res["threshold_used"] for s in top_scores)

    assert prop_res["mean_sentence_score"] > neutral_res["mean_sentence_score"]
    assert prop_res["flagged_sentence_count"] >= 1


def test_empty_and_whitespace_article(clf):
    for text in ("", "   \n\t  "):
        res = clf.predict(text)
        assert res["total_sentence_count"] == 0
        assert res["flagged_sentence_count"] == 0
        assert res["article_propaganda_ratio"] == 0.0
        assert res["max_sentence_score"] == 0.0
        assert res["top_flagged_sentences"] == []


def test_long_article_and_runon_sentence(clf):
    long_article = " ".join(["Officials released a routine economic bulletin on Tuesday."] * 60)
    res_long = clf.predict(long_article)
    assert res_long["total_sentence_count"] == 60
    budget_ms = 2000 if clf.use_cuda else 5000
    assert res_long["latency_ms"] < budget_ms

    runon = " ".join(["word"] * 400) + "."
    res_runon = clf.predict(runon)
    assert res_runon["total_sentence_count"] == 1


def test_determinism(clf):
    text = "The senator made a shocking, reckless claim during yesterday's debate. Voters responded quickly."
    res1 = clf.predict(text)
    res2 = clf.predict(text)
    assert res1["max_sentence_score"] == res2["max_sentence_score"]
    assert res1["mean_sentence_score"] == res2["mean_sentence_score"]
    assert res1["top_flagged_sentences"] == res2["top_flagged_sentences"]

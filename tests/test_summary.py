"""The number check, and what happens to a text that fails it."""
import pytest

from retention import llm, summary

FACTS = {"date": "2011-12-10", "customers": "50", "chance": "73%", "spend": "GBP 62,137", "all": "5,839"}


@pytest.mark.parametrize("text", [
    "Call 50 customers. The estimate is GBP 62,137, with a 73% chance.",
    "On 2011-12-10 there were 5839 customers.",
    "اتصلوا بـ ٥٠ عميل، والاحتمال ٧٣٪ والتقدير ٦٢٬١٣٧.",
    "Start from the top of the list.",
])
def test_supported_numbers_pass(text):
    assert summary.unsupported_numbers(text, FACTS) == set()


@pytest.mark.parametrize(("text", "wrong"), [
    ("Call 51 customers.", "51"),
    ("About GBP 62,000 is at risk.", "62000"),
    ("A 50% chance.", "50%"),                 # 50 customers is not 50 percent
    ("73 customers.", "73"),                  # 73 percent is not 73 customers
    ("Spend of 50k.", "50k"),
    ("Call 12 customers.", "12"),             # 12 is only part of a date
    ("Call them within two weeks.", "two"),
    ("Half of them may leave.", "half"),
    ("اتصلوا بـ ٥١ عميل", "51"),
    ("اتصلوا بعشرين عميل، يعني خمسين مكالمة", "خمسين"),
])
def test_unsupported_numbers_are_found(text, wrong):
    assert wrong in summary.unsupported_numbers(text, FACTS)


@pytest.fixture
def facts():
    return {
        "date": "2011-12-10", "period": "next 90 days", "customers_to_call_this_week": "50",
        "high_risk_customers_to_call": "24", "estimated_spend_at_risk_on_list": "GBP 62,137",
        "segments_on_list": {"Champions": {"customers_to_call": "17"}},
    }


def fake_reply(text):
    return lambda system, prompt: llm.Reply(text, "gemini", "fake-model", 0.1)


def test_good_text_is_used(monkeypatch, facts):
    monkeypatch.setattr(llm, "generate", fake_reply("Call 50 customers."))
    result = summary.write_summary(facts)
    assert (result["source"], result["text"]) == ("model", "Call 50 customers.")
    assert result["model"] == "fake-model"


def test_text_with_an_invented_number_is_replaced_by_the_template(monkeypatch, facts):
    monkeypatch.setattr(llm, "generate", fake_reply("Call 50 customers and earn GBP 99,999."))
    result = summary.write_summary(facts)
    assert result["source"] == "template"
    assert "99999" in result["note"]
    assert "99,999" not in result["text"]


@pytest.mark.parametrize("language", ["en", "ar"])
def test_without_keys_the_template_passes_its_own_check(facts, language):
    result = summary.write_summary(facts, language)
    assert result["source"] == "template"
    assert summary.unsupported_numbers(result["text"], facts) == set()

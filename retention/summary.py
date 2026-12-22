"""Weekly summary for the sales team. Python calculates, the model only writes."""
import json
import re
from datetime import datetime, timezone

import pandas as pd

from retention import llm

LANGUAGES = {"en": "English", "ar": "Egyptian Arabic"}

SYSTEM = """You write a short weekly note for the sales team of an online gift shop.
Rules:
- Write 3 to 5 plain sentences in {language}. No title, no list, no markdown, no emojis.
- Use only the numbers in the data. Copy each one exactly as written, in digits.
- Never calculate, round, add or compare to get a new number. Never write a number in words.
- Copy dates in the same format.
- Say that spend figures are estimates. Do not promise that contacting customers causes sales.
- Say who to call first and why, using the segment names in English."""


def weekly_facts(scored: pd.DataFrame, contacts: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Totals and segment numbers only. No customer rows, no customer IDs."""

    def money(value: float) -> str:
        return f"GBP {value:,.0f}"

    group = scored[scored["priority_group"]]
    share = group["expected_spend"].sum() / scored["expected_spend"].sum()
    segments = {
        name: {
            "customers_to_call": str(len(rows)),
            "average_chance_of_buying": f"{rows['buy_probability'].mean():.0%}",
            "estimated_spend_at_risk": money(rows["spend_at_risk"].sum()),
        }
        for name, rows in sorted(contacts.groupby("segment"), key=lambda item: -len(item[1]))
    }
    return {
        "date": str(as_of.date()),
        "period": "90 days",
        "all_customers": f"{len(scored):,}",
        "priority_group_customers": f"{len(group):,}",
        "priority_group_share_of_estimated_spend": f"{share:.0%}",
        "customers_to_call_this_week": str(len(contacts)),
        "high_risk_customers_to_call": str(int((contacts["risk_level"] == "High").sum())),
        "estimated_spend_at_risk_on_list": money(contacts["spend_at_risk"].sum()),
        "segments_on_list": segments,
    }


# --- Number check -----------------------------------------------------------------------

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٪٫٬", "0123456789%.,")
NUMBER = re.compile(
    r"\d{4}-\d{2}-\d{2}"  # a date counts as one item
    r"|\d+(?:[.,]\d+)*(?:\s?(?:%|percent\b|k\b|m\b|bn\b|thousand\b|million\b|بالمية|في المية|ألف|مليون))?",
    re.IGNORECASE,
)
# shortcut: common number words only, extend the list if a model starts writing others.
NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty"
    r"|sixty|seventy|eighty|ninety|hundreds?|thousands?|millions?|half|third|quarter|double|twice"
    r"|نص|نصف|ربع|تلت|ضعف|اتنين|تلاتة|أربعة|خمسة|ستة|سبعة|تمانية|تسعة|عشرة|عشرين|تلاتين|أربعين"
    r"|خمسين|ستين|سبعين|تمانين|تسعين|مية|ميت|ألف|آلاف|مليون)\b",
    re.IGNORECASE,
)


def numbers_in(text: str) -> set[str]:
    found = NUMBER.findall(text.translate(ARABIC_DIGITS))
    return {
        re.sub(r"\s?(percent|بالمية|في المية)$", "%", n.lower()).replace(",", "").replace(" ", "")
        for n in found
    }


def unsupported_numbers(text: str, facts: dict) -> set[str]:
    """Numbers in the text that are not in the facts. An empty set means the text passes."""
    allowed = numbers_in(json.dumps(facts, ensure_ascii=False))
    without_numbers = NUMBER.sub(" ", text.translate(ARABIC_DIGITS))
    words = {w.lower() for w in NUMBER_WORDS.findall(without_numbers)}
    return (numbers_in(text) - allowed) | words


# --- Writing ----------------------------------------------------------------------------


def template(facts: dict, language: str) -> str:
    segment, numbers = next(iter(facts["segments_on_list"].items()), ("none", None))
    count = numbers["customers_to_call"] if numbers else "0"
    if language == "ar":
        return (
            f"قايمة يوم {facts['date']} فيها {facts['customers_to_call_this_week']} عميل للتواصل، "
            f"منهم {facts['high_risk_customers_to_call']} خطر إنهم ما يشتروش عالي. "
            f"الإنفاق التقديري المعرّض للخطر في القايمة {facts['estimated_spend_at_risk_on_list']}. "
            f"أكبر مجموعة هي {segment} وعددها {count}. "
            f"ابدأوا من أول القايمة، والأرقام دي تقديرات للـ {facts['period'].split()[0]} يوم الجايين."
        )
    return (
        f"The list for {facts['date']} has {facts['customers_to_call_this_week']} customers to call, "
        f"and {facts['high_risk_customers_to_call']} of them have a high risk of not buying. "
        f"The estimated spend at risk on the list is {facts['estimated_spend_at_risk_on_list']}. "
        f"The largest group is {segment}, with {count} customers. "
        f"Start from the top of the list. Spend figures are estimates for the next {facts['period']}."
    )


def write_summary(facts: dict, language: str = "en") -> dict:
    """Ask a model for the text, check it, and use the template if anything is wrong."""
    result = {
        "language": language, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "template", "provider": None, "model": None, "seconds": None,
        "switch_reason": None, "note": None,
    }
    try:
        reply = llm.generate(
            SYSTEM.format(language=LANGUAGES[language]), json.dumps(facts, ensure_ascii=False, indent=1)
        )
    except (llm.NoProviderAvailable, llm.RequestRejected) as error:
        return result | {"text": template(facts, language), "note": str(error)}

    result |= {"provider": reply.provider, "model": reply.model, "seconds": reply.seconds,
               "switch_reason": reply.switch_reason}
    wrong = unsupported_numbers(reply.text, facts)
    if wrong:
        note = f"Model text rejected: numbers not in the data: {sorted(wrong)}"
        return result | {"text": template(facts, language), "note": note}
    return result | {"text": reply.text, "source": "model"}

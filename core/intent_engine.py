import re
from enum import Enum
from typing import Tuple


class QueryIntent(Enum):
    AGGREGATION = "aggregation"
    FILTER = "filter"
    RANKING = "ranking"
    TREND = "trend"
    DISTRIBUTION = "distribution"
    COMPARISON = "comparison"
    CORRELATION = "correlation"
    SUMMARY = "summary"
    GENERAL = "general"


INTENT_PATTERNS = {
    QueryIntent.AGGREGATION: [
        r"\b(sum|total|average|avg|mean|count|how many|how much|median|mode|std|variance)\b",
    ],
    QueryIntent.FILTER: [
        r"\b(where|filter|find|show|list|rows? (where|with|that|having))\b",
        r"\b(greater than|less than|equal to|between|above|below|over|under)\b",
    ],
    QueryIntent.RANKING: [
        r"\b(top|bottom|highest|lowest|best|worst|most|least|ranked|ranking)\b",
        r"\b(first|last)\s+\d+\b",
    ],
    QueryIntent.TREND: [
        r"\b(trend|over time|by (month|year|day|week|quarter)|growth|change|increase|decrease)\b",
    ],
    QueryIntent.DISTRIBUTION: [
        r"\b(distribution|spread|histogram|range|quartile|percentile|bucket)\b",
    ],
    QueryIntent.COMPARISON: [
        r"\b(compare|comparison|vs\.?|versus|difference between|contrast)\b",
    ],
    QueryIntent.CORRELATION: [
        r"\b(correlat|relationship|associate|depend|impact of|effect of|influence)\b",
    ],
    QueryIntent.SUMMARY: [
        r"\b(summarize|summary|describe|overview|tell me about|what (is|are) the|explain)\b",
    ],
}

CHART_INTENT_MAP = {
    QueryIntent.AGGREGATION: "bar",
    QueryIntent.FILTER: "table",
    QueryIntent.RANKING: "bar",
    QueryIntent.TREND: "line",
    QueryIntent.DISTRIBUTION: "histogram",
    QueryIntent.COMPARISON: "bar",
    QueryIntent.CORRELATION: "scatter",
    QueryIntent.SUMMARY: "table",
    QueryIntent.GENERAL: "table",
}


def detect_intent(query: str) -> Tuple[QueryIntent, float]:
    query_lower = query.lower()
    scores = {intent: 0 for intent in QueryIntent}

    for intent, patterns in INTENT_PATTERNS.items():
        for pattern in patterns:
            matches = re.findall(pattern, query_lower)
            scores[intent] += len(matches)

    best_intent = max(scores, key=scores.get)
    best_score = scores[best_intent]

    if best_score == 0:
        return QueryIntent.GENERAL, 0.0

    confidence = min(best_score / 3.0, 1.0)
    return best_intent, confidence


def get_suggested_chart(intent: QueryIntent) -> str:
    return CHART_INTENT_MAP.get(intent, "table")


def intent_to_instruction(intent: QueryIntent) -> str:
    instructions = {
        QueryIntent.AGGREGATION: "Compute aggregate statistics (sum, mean, count etc.) grouped appropriately.",
        QueryIntent.FILTER: "Filter rows based on conditions. Return the filtered DataFrame.",
        QueryIntent.RANKING: "Sort and return top/bottom N rows.",
        QueryIntent.TREND: "Group data by time/date columns and compute metrics over time.",
        QueryIntent.DISTRIBUTION: "Compute value counts or bin numeric data to show distribution.",
        QueryIntent.COMPARISON: "Group and compare metrics across categories side by side.",
        QueryIntent.CORRELATION: "Compute correlation or grouped comparisons between numeric columns.",
        QueryIntent.SUMMARY: "Produce a descriptive summary including key stats and notable patterns.",
        QueryIntent.GENERAL: "Answer the question as accurately as possible using the available data.",
    }
    return instructions.get(intent, "")
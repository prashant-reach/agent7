"""Lightweight named entity recognition for Agent 7.

Uses regex patterns and heuristics instead of spaCy to keep
the deployment footprint small. Extracts:
- PERSON: Title-case names (Alice, Bob Smith)
- JIRA_TICKET: JIRA ticket IDs (ENG-123, DATA-456)
- EMAIL: Email addresses
- DATE: Date references (tomorrow, next Monday, March 5th)
- URL: URLs
- PHONE: Phone numbers
- PROJECT: Multi-word title-case phrases (Project Phoenix)
- TECHNICAL: Known technical terms
"""

from __future__ import annotations

import re

# --- Regex patterns ---

JIRA_TICKET_RE = re.compile(r"\b[A-Z]{2,10}-\d{1,6}\b")
EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
URL_RE = re.compile(r"https?://[^\s<>\"']+")
PHONE_RE = re.compile(r"\+?\d[\d\s\-().]{7,}\d")

# Date-like references
DATE_KEYWORDS = {
    "today", "tomorrow", "yesterday", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "next week", "last week",
    "this week", "next month", "last month", "end of day", "eod", "eow",
}
DATE_PATTERN_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?\b",
    re.IGNORECASE,
)

# Title-case words that are likely names (2+ consecutive title-case words)
PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")

# Single title-case word (potential person name, but needs filtering)
SINGLE_PROPER_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")

# Common sentence-start words and false positives to filter out
FALSE_POSITIVE_NAMES = {
    "The", "This", "That", "These", "Those", "What", "When", "Where",
    "Which", "Who", "How", "Why", "Yes", "No", "Please", "Thanks",
    "Hello", "Hey", "Can", "Could", "Would", "Should", "Will", "Are",
    "Have", "Has", "Let", "Also", "But", "And", "Just", "Sure", "Here",
    "There", "Still", "Already", "Actually", "Maybe", "However", "Instead",
    "Actually", "Currently", "Basically", "Note", "Update", "Status",
    "Done", "Todo", "Summary", "Check", "Find", "Get", "Set", "Run",
    "New", "Old", "Good", "Bad", "Need", "Want", "Send", "Read",
    "Agent", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "January", "February", "March", "April",
    "May", "June", "July", "August", "September", "October",
    "November", "December",
}


def extract_entities(text: str) -> list:
    """Extract named entities from text using pattern matching and heuristics.

    Returns a list of dicts with keys: type, value, start, end.
    """
    entities = []
    seen_values = set()

    def _add(entity_type: str, value: str, start: int, end: int) -> None:
        key = (entity_type, value.lower())
        if key not in seen_values:
            seen_values.add(key)
            entities.append({
                "type": entity_type,
                "value": value,
                "start": start,
                "end": end,
            })

    # JIRA tickets
    for m in JIRA_TICKET_RE.finditer(text):
        _add("JIRA_TICKET", m.group(), m.start(), m.end())

    # Email addresses
    for m in EMAIL_RE.finditer(text):
        _add("EMAIL", m.group(), m.start(), m.end())

    # URLs
    for m in URL_RE.finditer(text):
        _add("URL", m.group(), m.start(), m.end())

    # Phone numbers
    for m in PHONE_RE.finditer(text):
        _add("PHONE", m.group().strip(), m.start(), m.end())

    # Date patterns (March 5th, Jan 12, etc.)
    for m in DATE_PATTERN_RE.finditer(text):
        _add("DATE", m.group(), m.start(), m.end())

    # Date keywords
    text_lower = text.lower()
    for keyword in DATE_KEYWORDS:
        idx = text_lower.find(keyword)
        if idx >= 0:
            _add("DATE", keyword, idx, idx + len(keyword))

    # Multi-word proper nouns (likely person or project names)
    for m in PROPER_NOUN_RE.finditer(text):
        value = m.group()
        words = value.split()
        # Filter: at least one word must not be a false positive
        if any(w not in FALSE_POSITIVE_NAMES for w in words):
            # Determine type heuristic: "Project X" -> PROJECT, else PERSON
            if words[0].lower() in ("project", "team", "product", "service"):
                _add("PROJECT", value, m.start(), m.end())
            else:
                _add("PERSON", value, m.start(), m.end())

    # Single proper nouns at non-sentence-start positions (likely names)
    for m in SINGLE_PROPER_RE.finditer(text):
        value = m.group()
        if value in FALSE_POSITIVE_NAMES:
            continue
        # Skip if at very start of text or after a period (sentence start)
        pos = m.start()
        if pos == 0:
            continue
        preceding = text[max(0, pos - 2):pos].strip()
        if preceding.endswith(".") or preceding.endswith("!") or preceding.endswith("?"):
            continue
        _add("PERSON", value, m.start(), m.end())

    return entities


def extract_topics(text: str, max_topics: int = 5) -> list:
    """Extract topic keywords from text.

    Combines entity-based topics with keyword extraction.
    """
    entities = extract_entities(text)
    topics = []

    # Entity-derived topics
    for ent in entities:
        if ent["type"] in ("PERSON", "PROJECT", "JIRA_TICKET"):
            topics.append(ent["value"])

    # Keyword extraction for remaining slots
    words = text.lower().split()
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "what", "how", "can",
        "do", "i", "you", "my", "me", "for", "to", "on", "in", "of", "and",
        "or", "this", "that", "it", "please", "help", "with", "about", "from",
        "have", "has", "been", "being", "will", "would", "could", "should",
        "not", "but", "just", "also", "more", "some", "any", "all", "very",
        "so", "if", "then", "than", "when", "where", "who", "which", "there",
        "here", "they", "them", "their", "our", "we", "us", "its", "get",
        "got", "did", "does", "done", "make", "made", "need", "want", "know",
        "like", "look", "tell", "take", "come", "give", "most", "only",
        "over", "such", "into", "back", "well", "even", "each", "much",
    }
    keywords = [w for w in words if len(w) > 3 and w not in stopwords]

    existing = {str(t).lower() for t in topics}
    for kw in keywords:
        if kw not in existing:
            topics.append(kw)
            existing.add(kw)

    return topics[:max_topics]

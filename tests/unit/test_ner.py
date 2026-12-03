"""Unit tests for the lightweight NER module."""

from __future__ import annotations

from agent7.utils.ner import extract_entities, extract_topics


class TestExtractEntities:
    """Tests for entity extraction from text."""

    def test_jira_ticket(self):
        entities = extract_entities("Check ENG-123 and DATA-456 please")
        jira = [e for e in entities if e["type"] == "JIRA_TICKET"]
        assert len(jira) == 2
        values = {e["value"] for e in jira}
        assert "ENG-123" in values
        assert "DATA-456" in values

    def test_email(self):
        entities = extract_entities("Send it to alice@company.com")
        emails = [e for e in entities if e["type"] == "EMAIL"]
        assert len(emails) == 1
        assert emails[0]["value"] == "alice@company.com"

    def test_url(self):
        entities = extract_entities("Check https://example.com/deploy for status")
        urls = [e for e in entities if e["type"] == "URL"]
        assert len(urls) == 1
        assert "example.com" in urls[0]["value"]

    def test_date_keyword(self):
        entities = extract_entities("I need this by tomorrow")
        dates = [e for e in entities if e["type"] == "DATE"]
        assert any(d["value"] == "tomorrow" for d in dates)

    def test_date_pattern(self):
        entities = extract_entities("The meeting is on March 5th")
        dates = [e for e in entities if e["type"] == "DATE"]
        assert any("march" in d["value"].lower() for d in dates)

    def test_person_multi_word(self):
        entities = extract_entities("I spoke with Alice Smith about the project")
        persons = [e for e in entities if e["type"] == "PERSON"]
        assert any("Alice Smith" in p["value"] for p in persons)

    def test_project_name(self):
        entities = extract_entities("We need to update Project Phoenix soon")
        projects = [e for e in entities if e["type"] == "PROJECT"]
        assert any("Project Phoenix" in p["value"] for p in projects)

    def test_no_false_positives_sentence_start(self):
        """Words at sentence start should not be detected as names."""
        entities = extract_entities("Please check the status. Thanks for helping.")
        persons = [e for e in entities if e["type"] == "PERSON"]
        assert not any(p["value"] in ("Please", "Thanks") for p in persons)

    def test_mixed_entities(self):
        text = "Alice asked about ENG-42 and sent an email to bob@co.com yesterday"
        entities = extract_entities(text)
        types = {e["type"] for e in entities}
        assert "JIRA_TICKET" in types
        assert "EMAIL" in types
        assert "DATE" in types

    def test_empty_text(self):
        entities = extract_entities("")
        assert entities == []

    def test_no_entities(self):
        entities = extract_entities("just a plain message with no special things")
        # Should have no JIRA, EMAIL, URL, PHONE
        structured = [e for e in entities if e["type"] in ("JIRA_TICKET", "EMAIL", "URL", "PHONE")]
        assert len(structured) == 0

    def test_deduplication(self):
        """Same entity appearing twice should only be returned once."""
        entities = extract_entities("Check ENG-123 and then look at ENG-123 again")
        jira = [e for e in entities if e["type"] == "JIRA_TICKET"]
        assert len(jira) == 1


class TestExtractTopics:
    """Tests for topic extraction."""

    def test_basic_topics(self):
        topics = extract_topics("What is the deploy status for the staging environment?")
        assert len(topics) > 0
        assert len(topics) <= 5

    def test_entity_derived_topics(self):
        topics = extract_topics("Alice needs ENG-123 fixed for Project Phoenix")
        # Should include entity-derived topics
        topic_lower = [t.lower() for t in topics]
        assert any("eng-123" in t for t in topic_lower)

    def test_max_topics(self):
        long_text = "deploy kubernetes terraform docker ansible jenkins pipeline monitoring alerting scaling"
        topics = extract_topics(long_text, max_topics=3)
        assert len(topics) <= 3

    def test_empty_text(self):
        topics = extract_topics("")
        assert topics == []

    def test_stopwords_filtered(self):
        topics = extract_topics("I would like to have some help with this")
        assert "would" not in topics
        assert "like" not in topics
        assert "have" not in topics

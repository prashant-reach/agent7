"""Unit tests for all Pydantic data models — 7 memory layers + supporting models."""

from __future__ import annotations

from datetime import datetime

from agent7.channels.models import AgentResponse, UnifiedMessage
from agent7.models.episodic import EmotionalValence, EpisodicMemory
from agent7.models.feedback import ContradictionRecord, FeedbackRecord, FeedbackType
from agent7.models.meta import MetaMemoryEntry, MetaMemoryType
from agent7.models.predictive import PredictivePattern, TemporalPattern
from agent7.models.procedural import ProceduralMemory, ProcedureStep
from agent7.models.retrieval import RetrievedMemory
from agent7.models.semantic import SemanticFact
from agent7.models.sensory import ChannelType, SensoryFrame
from agent7.models.user import CommunicationStyle, UserProfile
from agent7.models.working import AttentionSlot, WorkingMemoryState

# ---------------------------------------------------------------------------
# Layer 0: Sensory Buffer
# ---------------------------------------------------------------------------

class TestSensoryFrame:
    def test_create_minimal(self):
        frame = SensoryFrame(
            request_id="req-1",
            session_id="sess-1",
            user_id="user-1",
            channel=ChannelType.SLACK,
            raw_message="Hello",
        )
        assert frame.channel == ChannelType.SLACK
        assert frame.raw_message == "Hello"
        assert frame.sentiment_score == 0.0
        assert frame.detected_language == "en"
        assert frame.frame_id  # auto-generated UUID

    def test_create_full(self):
        frame = SensoryFrame(
            request_id="req-2",
            session_id="sess-2",
            user_id="user-2",
            channel=ChannelType.WHATSAPP,
            raw_message="Help me",
            sentiment_score=0.8,
            extracted_entities=[{"type": "PERSON", "value": "Alice"}],
            tool_calls=[{"name": "gmail_read"}],
            tool_results=[{"result": "ok"}],
            response_text="Sure!",
            latency_ms=150,
        )
        assert frame.sentiment_score == 0.8
        assert len(frame.extracted_entities) == 1
        assert frame.latency_ms == 150

    def test_json_roundtrip(self):
        frame = SensoryFrame(
            request_id="req-3",
            session_id="sess-3",
            user_id="user-3",
            channel=ChannelType.API,
            raw_message="test",
        )
        data = frame.model_dump_json()
        restored = SensoryFrame.model_validate_json(data)
        assert restored.request_id == frame.request_id
        assert restored.channel == frame.channel

    def test_channel_enum_values(self):
        assert ChannelType.SLACK.value == "slack"
        assert ChannelType.WHATSAPP.value == "whatsapp"
        assert ChannelType.API.value == "api"


# ---------------------------------------------------------------------------
# Layer 1: Working Memory
# ---------------------------------------------------------------------------

class TestWorkingMemory:
    def test_attention_slot(self):
        slot = AttentionSlot(
            slot_index=0,
            source_layer="episodic",
            source_id="ep-123",
            content_summary="User asked about deploy status",
            relevance_score=0.85,
        )
        assert slot.slot_index == 0
        assert slot.relevance_score == 0.85

    def test_working_memory_state_defaults(self):
        wm = WorkingMemoryState(session_id="s-1", user_id="u-1")
        assert wm.turn_count == 0
        assert wm.current_goal is None
        assert wm.active_topics == []
        assert wm.attention_slots == []
        assert wm.conversation_summary == ""

    def test_working_memory_with_slots(self):
        slot = AttentionSlot(
            slot_index=0,
            source_layer="semantic",
            source_id="fact-1",
            content_summary="Alice prefers CSV",
            relevance_score=0.9,
        )
        wm = WorkingMemoryState(
            session_id="s-2",
            user_id="u-2",
            turn_count=5,
            current_goal="Find deploy status",
            active_topics=["deployment", "CI/CD"],
            attention_slots=[slot],
        )
        assert len(wm.attention_slots) == 1
        assert wm.attention_slots[0].content_summary == "Alice prefers CSV"

    def test_json_roundtrip(self):
        wm = WorkingMemoryState(
            session_id="s-3",
            user_id="u-3",
            active_topics=["test"],
            recent_turns=[{"role": "user", "text": "hi"}],
        )
        data = wm.model_dump_json()
        restored = WorkingMemoryState.model_validate_json(data)
        assert restored.active_topics == ["test"]
        assert restored.recent_turns[0]["text"] == "hi"


# ---------------------------------------------------------------------------
# Layer 2: Episodic Memory
# ---------------------------------------------------------------------------

class TestEpisodicMemory:
    def test_create_minimal(self):
        ep = EpisodicMemory(
            session_id="s-1",
            user_id="u-1",
            summary="User asked about deploy status and was satisfied",
        )
        assert ep.importance_score == 0.5
        assert ep.confidence == 0.8
        assert ep.emotional_valence == EmotionalValence.NEUTRAL
        assert ep.decay_rate == 0.05

    def test_create_full(self):
        ep = EpisodicMemory(
            session_id="s-2",
            user_id="u-2",
            summary="Alice was frustrated about wrong template",
            participants=["alice", "agent7"],
            topics=["templates", "formatting"],
            entities=[{"type": "PERSON", "value": "Alice"}],
            outcome="Corrected template sent",
            emotional_valence=EmotionalValence.NEGATIVE,
            user_satisfaction=0.3,
            importance_score=0.8,
            access_count=3,
        )
        assert ep.emotional_valence == EmotionalValence.NEGATIVE
        assert len(ep.participants) == 2
        assert ep.outcome == "Corrected template sent"

    def test_emotional_valence_enum(self):
        assert EmotionalValence.VERY_NEGATIVE.value == "very_negative"
        assert EmotionalValence.VERY_POSITIVE.value == "very_positive"

    def test_json_roundtrip(self):
        ep = EpisodicMemory(
            session_id="s-3",
            user_id="u-3",
            summary="Test episode",
            topics=["testing"],
        )
        data = ep.model_dump_json()
        restored = EpisodicMemory.model_validate_json(data)
        assert restored.summary == "Test episode"
        assert restored.topics == ["testing"]


# ---------------------------------------------------------------------------
# Layer 3: Semantic Memory
# ---------------------------------------------------------------------------

class TestSemanticFact:
    def test_create_basic_triple(self):
        fact = SemanticFact(
            subject="Alice",
            predicate="prefers",
            object="CSV exports",
        )
        assert fact.confidence == 0.5
        assert fact.confirmation_count == 1
        assert fact.contradiction_count == 0
        assert not fact.is_superseded

    def test_create_categorized_fact(self):
        fact = SemanticFact(
            subject="staging-env",
            predicate="runs_on",
            object="Kubernetes 1.28",
            category="technical_fact",
            confidence=0.9,
            confirmation_count=5,
            tags=["infrastructure", "kubernetes"],
        )
        assert fact.category == "technical_fact"
        assert fact.confidence == 0.9
        assert "kubernetes" in fact.tags

    def test_supersession(self):
        old_fact = SemanticFact(
            subject="Alice", predicate="prefers", object="CSV",
            is_superseded=True, superseded_by="fact-new-123",
        )
        assert old_fact.is_superseded
        assert old_fact.superseded_by == "fact-new-123"

    def test_json_roundtrip(self):
        fact = SemanticFact(
            subject="Bob", predicate="reports_to", object="Carol",
            source_episode_ids=["ep-1", "ep-2"],
        )
        data = fact.model_dump_json()
        restored = SemanticFact.model_validate_json(data)
        assert restored.subject == "Bob"
        assert len(restored.source_episode_ids) == 2


# ---------------------------------------------------------------------------
# Layer 4: Procedural Memory
# ---------------------------------------------------------------------------

class TestProceduralMemory:
    def test_create_procedure(self):
        steps = [
            ProcedureStep(
                step_number=1,
                action="query_api",
                description="Check CI/CD API for deploy status",
            ),
            ProcedureStep(
                step_number=2,
                action="check_slack",
                description="Read deploy channel for context",
                condition="if deploy_env == 'production'",
            ),
            ProcedureStep(
                step_number=3,
                action="summarize",
                description="Summarize findings for user",
                fallback="Report raw API data if summarization fails",
            ),
        ]
        proc = ProceduralMemory(
            name="check_deploy_status",
            description="Check deploy status across systems",
            trigger_pattern="deploy status",
            steps=steps,
        )
        assert len(proc.steps) == 3
        assert proc.steps[1].condition == "if deploy_env == 'production'"
        assert proc.success_rate == 0.0

    def test_success_tracking(self):
        proc = ProceduralMemory(
            name="test_proc",
            description="Test procedure",
            trigger_pattern="test",
            steps=[ProcedureStep(step_number=1, action="test", description="test step")],
            success_count=8,
            failure_count=2,
            success_rate=0.8,
        )
        assert proc.success_rate == 0.8
        assert proc.success_count + proc.failure_count == 10

    def test_json_roundtrip(self):
        proc = ProceduralMemory(
            name="test",
            description="desc",
            trigger_pattern="trig",
            steps=[ProcedureStep(step_number=1, action="a", description="d")],
        )
        data = proc.model_dump_json()
        restored = ProceduralMemory.model_validate_json(data)
        assert restored.name == "test"
        assert len(restored.steps) == 1


# ---------------------------------------------------------------------------
# Layer 5: Meta-Memory
# ---------------------------------------------------------------------------

class TestMetaMemory:
    def test_known_unknown(self):
        entry = MetaMemoryEntry(
            meta_type=MetaMemoryType.KNOWN_UNKNOWN,
            domain="infrastructure",
            description="Don't know the on-call rotation for data team",
        )
        assert entry.meta_type == MetaMemoryType.KNOWN_UNKNOWN
        assert entry.severity == 0.5
        assert not entry.is_resolved

    def test_failure_pattern(self):
        entry = MetaMemoryEntry(
            meta_type=MetaMemoryType.FAILURE_PATTERN,
            domain="devops",
            description="Failed Terraform questions 3/5 times",
            occurrence_count=5,
            severity=0.8,
            resolution_strategy="check_confluence",
        )
        assert entry.occurrence_count == 5
        assert entry.resolution_strategy == "check_confluence"

    def test_resolve_entry(self):
        entry = MetaMemoryEntry(
            meta_type=MetaMemoryType.STALE_KNOWLEDGE,
            domain="hr",
            description="PTO policy info might be stale",
            is_resolved=True,
            resolved_at=datetime.utcnow(),
        )
        assert entry.is_resolved
        assert entry.resolved_at is not None

    def test_meta_type_enum_values(self):
        assert MetaMemoryType.KNOWN_UNKNOWN.value == "known_unknown"
        assert MetaMemoryType.UNCERTAINTY_ZONE.value == "uncertainty_zone"
        assert MetaMemoryType.KNOWLEDGE_GAP.value == "knowledge_gap"

    def test_json_roundtrip(self):
        entry = MetaMemoryEntry(
            meta_type=MetaMemoryType.UNCERTAINTY_ZONE,
            domain="finance",
            description="Budget allocation unclear",
        )
        data = entry.model_dump_json()
        restored = MetaMemoryEntry.model_validate_json(data)
        assert restored.meta_type == MetaMemoryType.UNCERTAINTY_ZONE


# ---------------------------------------------------------------------------
# Layer 6: Predictive Memory
# ---------------------------------------------------------------------------

class TestPredictivePattern:
    def test_weekly_pattern(self):
        pattern = PredictivePattern(
            user_id="alice",
            description="Monday morning incident summary",
            trigger_type=TemporalPattern.WEEKLY,
            trigger_details={"day_of_week": 0, "hour_range": [8, 10]},
            predicted_action="summarize weekend incidents",
            confidence=0.75,
            observation_count=5,
            correct_prediction_count=3,
        )
        assert pattern.trigger_type == TemporalPattern.WEEKLY
        assert pattern.confidence == 0.75
        assert pattern.is_active

    def test_daily_pattern(self):
        pattern = PredictivePattern(
            description="Daily standup check",
            trigger_type=TemporalPattern.DAILY,
            trigger_details={"hour_range": [9, 9]},
            predicted_action="check standup notes",
        )
        assert pattern.user_id is None  # org-wide
        assert pattern.trigger_type == TemporalPattern.DAILY

    def test_deactivation(self):
        pattern = PredictivePattern(
            description="Old pattern",
            trigger_type=TemporalPattern.MONTHLY,
            predicted_action="run report",
            is_active=False,
        )
        assert not pattern.is_active

    def test_temporal_pattern_enum(self):
        assert TemporalPattern.DAILY.value == "daily"
        assert TemporalPattern.EVENT_TRIGGERED.value == "event_triggered"

    def test_json_roundtrip(self):
        pattern = PredictivePattern(
            description="Test pattern",
            trigger_type=TemporalPattern.QUARTERLY,
            predicted_action="test",
        )
        data = pattern.model_dump_json()
        restored = PredictivePattern.model_validate_json(data)
        assert restored.trigger_type == TemporalPattern.QUARTERLY


# ---------------------------------------------------------------------------
# Feedback & Contradictions
# ---------------------------------------------------------------------------

class TestFeedbackModels:
    def test_explicit_positive_feedback(self):
        fb = FeedbackRecord(
            session_id="s-1",
            user_id="u-1",
            turn_index=3,
            feedback_type=FeedbackType.EXPLICIT_POSITIVE,
            raw_signal="Thanks, that's perfect!",
            interpreted_sentiment=0.9,
        )
        assert fb.feedback_type == FeedbackType.EXPLICIT_POSITIVE
        assert not fb.processed

    def test_correction_feedback(self):
        fb = FeedbackRecord(
            session_id="s-2",
            user_id="u-2",
            turn_index=5,
            feedback_type=FeedbackType.EXPLICIT_CORRECTION,
            raw_signal="Actually, Alice prefers PDF not CSV",
            correction_content="Alice prefers PDF",
            affected_memory_ids=["fact-123"],
        )
        assert fb.correction_content == "Alice prefers PDF"
        assert len(fb.affected_memory_ids) == 1

    def test_contradiction_record(self):
        cr = ContradictionRecord(
            existing_fact_id="fact-old",
            new_assertion="Alice prefers PDF",
            new_source_session_id="s-5",
            new_source_user_id="bob",
        )
        assert cr.resolution is None
        assert cr.resolver == "auto"

    def test_contradiction_resolved(self):
        cr = ContradictionRecord(
            existing_fact_id="fact-old",
            new_assertion="New info",
            new_source_session_id="s-6",
            new_source_user_id="carol",
            resolution="superseded",
            resolution_reasoning="User correction accepted",
            resolved_at=datetime.utcnow(),
        )
        assert cr.resolution == "superseded"

    def test_feedback_type_enum(self):
        assert FeedbackType.APPROVAL_GRANTED.value == "approval_granted"
        assert FeedbackType.IMPLICIT_REJECTION.value == "implicit_rejection"

    def test_json_roundtrip(self):
        fb = FeedbackRecord(
            session_id="s-3",
            user_id="u-3",
            turn_index=1,
            feedback_type=FeedbackType.IMPLICIT_ACCEPTANCE,
            raw_signal="(continued conversation)",
        )
        data = fb.model_dump_json()
        restored = FeedbackRecord.model_validate_json(data)
        assert restored.feedback_type == FeedbackType.IMPLICIT_ACCEPTANCE


# ---------------------------------------------------------------------------
# User Profile
# ---------------------------------------------------------------------------

class TestUserProfile:
    def test_create_minimal(self):
        profile = UserProfile(user_id="alice", name="Alice")
        assert profile.communication_style == CommunicationStyle.NEUTRAL
        assert profile.preferred_output_format == "markdown"
        assert profile.total_sessions == 0

    def test_create_full_profile(self):
        profile = UserProfile(
            user_id="bob",
            name="Bob Smith",
            email="bob@company.com",
            role="Senior Engineer",
            department="Platform",
            timezone="America/New_York",
            communication_style=CommunicationStyle.TECHNICAL,
            preferred_detail_level=0.8,
            avg_session_duration_minutes=15.5,
            peak_activity_hours=[9, 10, 14, 15],
            peak_activity_days=[0, 1, 2, 3, 4],
            overall_satisfaction_score=0.85,
            satisfaction_trend="improving",
            total_sessions=42,
            expertise_areas=[{"topic": "kubernetes", "score": 0.9}],
        )
        assert profile.role == "Senior Engineer"
        assert profile.communication_style == CommunicationStyle.TECHNICAL
        assert len(profile.peak_activity_hours) == 4
        assert profile.satisfaction_trend == "improving"

    def test_communication_style_enum(self):
        assert CommunicationStyle.CONCISE.value == "concise"
        assert CommunicationStyle.FORMAL.value == "formal"

    def test_json_roundtrip(self):
        profile = UserProfile(user_id="carol", name="Carol")
        data = profile.model_dump_json()
        restored = UserProfile.model_validate_json(data)
        assert restored.user_id == "carol"


# ---------------------------------------------------------------------------
# Retrieved Memory
# ---------------------------------------------------------------------------

class TestRetrievedMemory:
    def test_create(self):
        mem = RetrievedMemory(
            memory_id="mem-1",
            memory_type="episodic",
            content="User discussed deploy status on March 5",
            score=0.85,
            strategy="vector",
        )
        assert mem.score == 0.85
        assert mem.strategy == "vector"

    def test_with_metadata(self):
        mem = RetrievedMemory(
            memory_id="mem-2",
            memory_type="semantic",
            content="Alice prefers CSV",
            score=0.9,
            strategy="graph",
            metadata={"fact_id": "f-123", "confidence": 0.95},
        )
        assert mem.metadata["confidence"] == 0.95


# ---------------------------------------------------------------------------
# Channel Models
# ---------------------------------------------------------------------------

class TestChannelModels:
    def test_unified_message(self):
        msg = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C123456",
            user_id="U789",
            text="What's on my calendar?",
        )
        assert msg.channel == ChannelType.SLACK
        assert msg.text == "What's on my calendar?"
        assert msg.message_id  # auto-generated

    def test_unified_message_with_thread(self):
        msg = UnifiedMessage(
            channel=ChannelType.SLACK,
            channel_id="C123456",
            user_id="U789",
            text="Follow up",
            thread_id="1234567890.123456",
            attachments=[{"type": "file", "url": "https://example.com/doc.pdf"}],
            metadata={"is_mention": True},
        )
        assert msg.thread_id == "1234567890.123456"
        assert len(msg.attachments) == 1

    def test_agent_response(self):
        resp = AgentResponse(
            text="Here's your calendar for today:",
            memories_used=["ep-1", "fact-5"],
        )
        assert len(resp.memories_used) == 2
        assert resp.blocks is None

    def test_agent_response_with_blocks(self):
        resp = AgentResponse(
            text="Choose an option:",
            blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": "Option A"}}],
            proactive_suggestions=[{"type": "temporal", "message": "Check standup?"}],
        )
        assert len(resp.blocks) == 1
        assert len(resp.proactive_suggestions) == 1

    def test_json_roundtrip(self):
        msg = UnifiedMessage(
            channel=ChannelType.WHATSAPP,
            channel_id="+15551234567",
            user_id="wa-user-1",
            text="Hello",
        )
        data = msg.model_dump_json()
        restored = UnifiedMessage.model_validate_json(data)
        assert restored.channel == ChannelType.WHATSAPP
        assert restored.text == "Hello"

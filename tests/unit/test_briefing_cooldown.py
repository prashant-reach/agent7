"""Guard the morning-briefing cooldown against racing its own 24h cadence.

Incident 2026-07-09: a 24h (86400s) cooldown stamped at 04:01 UTC was still
active when the next day's run fired at 04:00 UTC, so 6 of 7 users were
skipped. The cooldown must be safely shorter than the 24h run interval.
"""

from agent7.consolidation.jobs.morning_briefing import _BRIEF_COOLDOWN_SECONDS


def test_cooldown_is_safely_under_24h():
    # Must leave real margin below 24h so a same-time daily run never races it.
    assert _BRIEF_COOLDOWN_SECONDS < 86400
    assert _BRIEF_COOLDOWN_SECONDS <= 22 * 3600
    # But long enough to prevent a same-morning double-send.
    assert _BRIEF_COOLDOWN_SECONDS >= 12 * 3600


def test_calendar_notifications_are_filtered_from_inbox():
    """Real junk brief 2026-07-09: the Inbox was five Google Calendar
    RSVP/invite-update emails. Those subjects must be recognized as noise."""
    from agent7.consolidation.jobs.morning_briefing import _CAL_NOTICE_RE
    noise = [
        "Updated invitation: Weekly Retro @ Fri 4:30pm",
        "Accepted: Atlas App Integration",
        "Declined: Standup",
        "Invitation: Acme <> Northwind Check-In",
        "Canceled event: Sync",
    ]
    real = [
        "Q3 budget numbers - need your sign-off",
        "Re: Atlas launch plan",
        "Invoice from AWS",
    ]
    assert all(_CAL_NOTICE_RE.search(s) for s in noise)
    assert not any(_CAL_NOTICE_RE.search(s) for s in real)

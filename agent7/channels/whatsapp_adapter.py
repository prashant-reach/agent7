"""WhatsApp adapter — Twilio webhook integration."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from twilio.request_validator import RequestValidator
from twilio.rest import Client as TwilioClient

from agent7.channels.models import UnifiedMessage
from agent7.models.sensory import ChannelType

if TYPE_CHECKING:
    from agent7.channels.message_bus import MessageBus

logger = logging.getLogger(__name__)


class WhatsAppAdapter:
    """WhatsApp integration via Twilio Business API."""

    def __init__(
        self,
        account_sid: str,
        auth_token: str,
        phone_number: str,
        message_bus: MessageBus,
    ):
        self.twilio = TwilioClient(account_sid, auth_token)
        self.validator = RequestValidator(auth_token)
        self.phone_number = phone_number
        self.bus = message_bus
        self.router = APIRouter(prefix="/webhooks/whatsapp", tags=["whatsapp"])
        self._register_routes()

    def _register_routes(self):
        @self.router.post("/incoming")
        async def incoming_message(request: Request):
            # Validate Twilio signature
            form = await request.form()
            url = str(request.url)
            signature = request.headers.get("X-Twilio-Signature", "")
            if not self.validator.validate(url, dict(form), signature):
                raise HTTPException(status_code=403, detail="Invalid Twilio signature")

            msg = UnifiedMessage(
                channel=ChannelType.WHATSAPP,
                channel_id=str(form.get("From", "")),
                user_id=str(form.get("From", "")),
                thread_id=str(form.get("OriginalRepliedMessageSid", "")),
                text=str(form.get("Body", "")),
                timestamp=datetime.utcnow(),
                raw_event=dict(form),
            )

            response = await self.bus.process(msg)

            # Suppressed (duplicate redelivery) or empty responses send nothing.
            if (response.metadata or {}).get("suppress_reply") or not (response.text or "").strip():
                return {"status": "ok"}

            # Send response via Twilio
            self.twilio.messages.create(
                body=response.text,
                from_=f"whatsapp:{self.phone_number}",
                to=str(form["From"]),
            )

            return {"status": "ok"}

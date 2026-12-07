"""JSON control message schemas for /ws/call."""

from typing import Literal

from pydantic import BaseModel


class ClientControlEvent(BaseModel):
    """Inbound JSON control message from the client."""

    type: Literal["barge_in", "turn_end"]

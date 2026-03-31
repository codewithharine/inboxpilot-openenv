from typing import Optional, List, Dict, Any
from pydantic import BaseModel


class Email(BaseModel):
    email_id: str
    sender: str
    subject: str
    body: str
    category: str
    expected_action: Dict[str, Any]
    status: str = "pending"


class Observation(BaseModel):
    current_email_id: Optional[str] = None
    sender: Optional[str] = None
    subject: Optional[str] = None
    body: Optional[str] = None
    labels_available: List[str] = ["urgent", "meeting", "spam", "finance", "support"]
    inbox_remaining: int = 0
    last_action_result: str = ""


class Action(BaseModel):
    action_type: str
    email_id: str
    label: Optional[str] = None
    reply_text: Optional[str] = None
    to_team: Optional[str] = None


class StepResult(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any]
from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class AgentEvent:
    agent: str
    event_type: str  # start | progress | result | error
    message: str
    data: Any = None
    ts: float = field(default_factory=time.time)


class BaseAgent:
    """
    All agents inherit from this. Each agent is a generator that yields
    AgentEvents as it works, so the pipeline can stream progress to the UI.
    """

    name: str = "base"

    def run(self, **kwargs):
        raise NotImplementedError

    def emit(self, event_type: str, message: str, data=None) -> AgentEvent:
        return AgentEvent(
            agent=self.name,
            event_type=event_type,
            message=message,
            data=data,
        )

"""
GenZ-A0: Intent Packet Schema
==============================
Defines the Intent Packet API that GenZ-B (planning layer) sends to GenZ-A (motor layer).
For the MVP, Intent Packets are created manually.
"""
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal


VALID_TASKS   = {"reach", "hold", "track", "pick"}
VALID_STYLES  = {"soft", "firm", "precise"}
VALID_PRIORITY = {"safety", "speed", "precision"}


@dataclass
class GoalSpec:
    pos: List[float]                         # [x, y, z] target position
    vel: Optional[List[float]] = None        # [vx, vy, vz] (only for track)


@dataclass
class Constraints:
    v_max: float           = 2.0   # max Cartesian velocity (m/s)
    tau_sat_max: float     = 0.8   # fraction of torque limit allowed to saturate
    overshoot_max: float   = 0.05  # allowed overshoot as fraction of distance
    contact_force_max: float = 50.0 # N (future: contact-rich tasks)


@dataclass
class AbortRules:
    max_rebounds: int   = 5
    max_sat_frames: int = 200
    timeout_s: float    = 10.0


@dataclass
class IntentPacket:
    task: str
    goal: GoalSpec
    style: str
    priority: str                            = "safety"
    constraints: Constraints                 = field(default_factory=Constraints)
    abort_rules: AbortRules                  = field(default_factory=AbortRules)

    def validate(self):
        assert self.task in VALID_TASKS,     f"Invalid task: {self.task!r}"
        assert self.style in VALID_STYLES,   f"Invalid style: {self.style!r}"
        assert self.priority in VALID_PRIORITY, f"Invalid priority: {self.priority!r}"
        assert len(self.goal.pos) == 3,      "goal.pos must be [x, y, z]"
        if self.task == "track":
            assert self.goal.vel is not None and len(self.goal.vel) == 3, \
                "track task requires goal.vel=[vx,vy,vz]"
        return self

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "goal": {
                "pos": self.goal.pos,
                "vel": self.goal.vel
            },
            "style": self.style,
            "priority": self.priority,
            "constraints": asdict(self.constraints),
            "abort_rules": asdict(self.abort_rules)
        }

    @staticmethod
    def from_dict(d: dict) -> "IntentPacket":
        g = d["goal"]
        return IntentPacket(
            task=d["task"],
            goal=GoalSpec(pos=g["pos"], vel=g.get("vel")),
            style=d["style"],
            priority=d.get("priority", "safety"),
            constraints=Constraints(**d.get("constraints", {})),
            abort_rules=AbortRules(**d.get("abort_rules", {}))
        )

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict())

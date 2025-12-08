"""
Standardized data structures for tutoring datasets.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any


class ActionType(Enum):
    """Pedagogical action types."""
    TEACH_CONCEPT = 0
    PRACTICE_PROBLEM = 1
    GIVE_HINT = 2
    ADVANCED_QUESTION = 3
    SKIP_REINFORCE = 4


@dataclass
class Interaction:
    """Single student-tutor interaction."""
    timestamp: datetime
    problem_id: str
    skill_id: str
    action_type: ActionType
    correctness: bool
    response_time_ms: float
    hint_count: int
    attempt_count: int
    metadata: Dict[str, Any]


@dataclass
class StudentTrajectory:
    """Complete trajectory for a single student."""
    student_id: str
    interactions: List[Interaction]
    metadata: Dict[str, Any]
    
    def __len__(self):
        return len(self.interactions)
    
    def sort_by_time(self):
        """Sort interactions by timestamp."""
        self.interactions.sort(key=lambda x: x.timestamp)

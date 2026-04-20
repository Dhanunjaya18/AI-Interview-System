"""
QuestionLoader — loads and caches system design questions from a JSON file.
Provides random selection, ID lookup, and difficulty filtering.
"""

import json
import logging
import random
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from app.models.schemas import DifficultyLevel, Question

logger = logging.getLogger(__name__)


class QuestionLoader:
    """
    Reads questions.json once and provides in-memory query methods.
    Thread-safe (read-only after init).
    """

    def __init__(self, filepath: str):
        self._filepath = Path(filepath)
        self._questions: List[Question] = self._load()
        self._by_id = {q.id: q for q in self._questions}
        logger.info(f"Loaded {len(self._questions)} questions from {filepath}")

    def _load(self) -> List[Question]:
        if not self._filepath.exists():
            logger.error(f"Questions file not found: {self._filepath}")
            return []
        raw = json.loads(self._filepath.read_text(encoding="utf-8"))
        return [Question(**item) for item in raw]

    def get_all(self) -> List[Question]:
        return list(self._questions)

    def get_by_id(self, question_id: str) -> Optional[Question]:
        return self._by_id.get(question_id)

    def get_random(self) -> Question:
        if not self._questions:
            raise ValueError("Question bank is empty.")
        return random.choice(self._questions)

    def get_by_difficulty(self, difficulty: str) -> List[Question]:
        try:
            lvl = DifficultyLevel(difficulty.lower())
        except ValueError:
            return self._questions
        return [q for q in self._questions if q.difficulty == lvl]

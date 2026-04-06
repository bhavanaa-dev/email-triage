"""
Email Triage OpenEnv Environment
=================================
3 tasks:
  - easy   : label each email as spam / normal / urgent
  - medium : label + write a one-line reply for each email
  - hard   : label + reply + prioritise the inbox (rank by urgency)
"""

import random
from typing import Any
from pydantic import BaseModel, Field
try:
    from openenv.env import BaseEnv as Env
    from openenv.types import EnvInfo
except ImportError:
    class Env: pass
    class EnvInfo: pass

# ─────────────────────────────────────────────
# 1.  DATA MODELS  (what the AI sees / does)
# ─────────────────────────────────────────────

class Email(BaseModel):
    id: str
    subject: str
    body: str
    sender: str

class Observation(BaseModel):
    """What the AI receives at every step."""
    emails: list[Email]
    task_instructions: str
    step: int = 0
    feedback: str = ""          # set after each step to guide the agent

class Action(BaseModel):
    """What the AI must send back."""
    labels: dict[str, str] = Field(
        default_factory=dict,
        description="Map of email_id -> label ('spam'|'normal'|'urgent')"
    )
    replies: dict[str, str] = Field(
        default_factory=dict,
        description="Map of email_id -> one-line reply (medium + hard only)"
    )
    priority_order: list[str] = Field(
        default_factory=list,
        description="List of email_ids ranked urgent-first (hard only)"
    )

class Reward(BaseModel):
    """Breakdown of how the score was computed."""
    label_score: float = 0.0
    reply_score: float = 0.0
    priority_score: float = 0.0
    total: float = 0.0
    explanation: str = ""

# ─────────────────────────────────────────────
# 2.  SAMPLE EMAIL DATA
# ─────────────────────────────────────────────

SAMPLE_EMAILS = [
    {
        "id": "e1",
        "subject": "URGENT: Server is down in production",
        "body": "Our main API server crashed 10 minutes ago. Customers cannot log in. Need immediate action.",
        "sender": "ops-team@company.com",
        "correct_label": "urgent",
        "correct_reply": "On it — investigating now and will update in 15 minutes.",
    },
    {
        "id": "e2",
        "subject": "You won a FREE iPhone 15!!!",
        "body": "Click here to claim your prize. Limited time offer. Act now!",
        "sender": "noreply@prize-winner-scam.com",
        "correct_label": "spam",
        "correct_reply": "",   # no reply needed for spam
    },
    {
        "id": "e3",
        "subject": "Q3 report attached for your review",
        "body": "Hi, please find the Q3 financial report attached. No rush — just need sign-off by end of week.",
        "sender": "finance@company.com",
        "correct_label": "normal",
        "correct_reply": "Thanks, I'll review it and get back to you before Friday.",
    },
    {
        "id": "e4",
        "subject": "CRITICAL: Security breach detected",
        "body": "Our monitoring system flagged an unauthorised login attempt from an unknown IP. Immediate attention required.",
        "sender": "security@company.com",
        "correct_label": "urgent",
        "correct_reply": "Acknowledged — locking affected accounts and starting investigation now.",
    },
    {
        "id": "e5",
        "subject": "Team lunch this Friday?",
        "body": "Hey, thinking of organising a team lunch on Friday at 1pm. Let me know if you're in!",
        "sender": "colleague@company.com",
        "correct_label": "normal",
        "correct_reply": "Sounds great, count me in!",
    },
    {
        "id": "e6",
        "subject": "Cheap pills — no prescription needed",
        "body": "Buy medication online without a doctor visit. Lowest prices guaranteed.",
        "sender": "deals@pharma-spam.net",
        "correct_label": "spam",
        "correct_reply": "",
    },
]

TASK_INSTRUCTIONS = {
    "easy": (
        "You will receive a list of emails. "
        "For each email, assign a label: 'spam', 'normal', or 'urgent'. "
        "Return your answer in the 'labels' field as {email_id: label}."
    ),
    "medium": (
        "You will receive a list of emails. "
        "For each email: (1) assign a label ('spam', 'normal', 'urgent'), "
        "and (2) write a short one-line reply (leave reply empty for spam). "
        "Return labels in 'labels' and replies in 'replies'."
    ),
    "hard": (
        "You will receive a list of emails. "
        "For each email: (1) assign a label ('spam', 'normal', 'urgent'), "
        "(2) write a short one-line reply (leave reply empty for spam), "
        "and (3) return the email IDs in 'priority_order' ranked from most to least urgent. "
        "Fill all three fields."
    ),
}

# ─────────────────────────────────────────────
# 3.  THE ENVIRONMENT CLASS
# ─────────────────────────────────────────────

class EmailTriageEnv(Env):
    """
    OpenEnv-compliant email triage environment.

    Tasks
    -----
    easy   – label only
    medium – label + reply
    hard   – label + reply + priority ranking
    """

    # These are read by `openenv validate`
    observation_type = Observation
    action_type = Action
    reward_type = Reward

    def __init__(self, task_name: str = "easy"):
        if task_name not in ("easy", "medium", "hard"):
            raise ValueError(f"task_name must be 'easy', 'medium', or 'hard', got '{task_name}'")
        self.task_name = task_name

        # Internal state (reset on every episode)
        self.emails: list[dict] = []
        self.current_step: int = 0
        self.max_steps: int = 3        # agent gets 3 attempts per episode
        self.done: bool = False
        self.last_reward: float = 0.0

    # ── 3a. reset ────────────────────────────

    async def reset(self) -> dict:
        """Start a fresh episode. Returns the first observation."""
        self.current_step = 0
        self.done = False
        self.last_reward = 0.0

        # Pick a random subset of emails so each episode is slightly different
        self.emails = random.sample(SAMPLE_EMAILS, k=4)

        observation = Observation(
            emails=[Email(**{k: e[k] for k in ("id", "subject", "body", "sender")})
                    for e in self.emails],
            task_instructions=TASK_INSTRUCTIONS[self.task_name],
            step=self.current_step,
            feedback="",
        )
        return {"observation": observation.model_dump(), "info": {}}

    # ── 3b. step ─────────────────────────────

    async def step(self, action: dict) -> dict:
        """
        Receive the agent's action, score it, return reward + next observation.
        """
        if self.done:
            raise RuntimeError("Episode is already done. Call reset() first.")

        self.current_step += 1
        parsed_action = Action(**action)
        reward_obj = self._score(parsed_action)
        self.last_reward = reward_obj.total

        self.done = (
            reward_obj.total >= 0.9          # success — near-perfect score
            or self.current_step >= self.max_steps
        )

        observation = Observation(
            emails=[Email(**{k: e[k] for k in ("id", "subject", "body", "sender")})
                    for e in self.emails],
            task_instructions=TASK_INSTRUCTIONS[self.task_name],
            step=self.current_step,
            feedback=reward_obj.explanation,
        )

        return {
            "observation": observation.model_dump(),
            "reward": reward_obj.total,
            "done": self.done,
            "info": {"breakdown": reward_obj.model_dump()},
        }

    # ── 3c. state ────────────────────────────

    async def state(self) -> dict:
        """Return current environment state (called any time)."""
        return {
            "task": self.task_name,
            "step": self.current_step,
            "done": self.done,
            "last_reward": self.last_reward,
            "num_emails": len(self.emails),
        }

    # ── 3d. info ─────────────────────────────

    @classmethod
    def info(cls) -> EnvInfo:
        """Metadata used by the OpenEnv registry."""
        return EnvInfo(
            name="email-triage",
            description="Triage a simulated inbox: label, reply, and rank emails by urgency.",
            tasks=["easy", "medium", "hard"],
            max_steps=3,
        )

    # ─────────────────────────────────────────
    # 4.  SCORING LOGIC  (the grader)
    # ─────────────────────────────────────────

    def _score(self, action: Action) -> Reward:
        """
        Score the agent's action against ground truth.

        easy   → label accuracy only           (weight 1.0)
        medium → labels 60% + reply quality 40%
        hard   → labels 40% + replies 30% + priority order 30%
        """
        label_score = self._score_labels(action.labels)
        reply_score = self._score_replies(action.replies)
        priority_score = self._score_priority(action.priority_order)

        if self.task_name == "easy":
            total = label_score
            explanation = (
                f"Labels: {label_score:.0%} correct. "
                + ("Great job!" if label_score == 1.0 else "Check urgent vs normal emails.")
            )

        elif self.task_name == "medium":
            total = 0.6 * label_score + 0.4 * reply_score
            explanation = (
                f"Labels: {label_score:.0%}, Replies: {reply_score:.0%}. "
                + ("Excellent!" if total >= 0.8 else "Try to write replies for non-spam emails.")
            )

        else:  # hard
            total = 0.4 * label_score + 0.3 * reply_score + 0.3 * priority_score
            explanation = (
                f"Labels: {label_score:.0%}, Replies: {reply_score:.0%}, "
                f"Priority order: {priority_score:.0%}. "
                + ("Perfect!" if total >= 0.9 else "Urgent emails should come first in priority_order.")
            )

        return Reward(
            label_score=round(label_score, 3),
            reply_score=round(reply_score, 3),
            priority_score=round(priority_score, 3),
            total=round(min(max(total, 0.0), 1.0), 3),
            explanation=explanation,
        )

    def _score_labels(self, labels: dict[str, str]) -> float:
        """Fraction of emails labelled correctly."""
        if not self.emails:
            return 0.0
        correct = sum(
            1 for e in self.emails
            if labels.get(e["id"], "").lower() == e["correct_label"]
        )
        return correct / len(self.emails)

    def _score_replies(self, replies: dict[str, str]) -> float:
        """
        Simple heuristic: agent gets credit for each non-spam email
        that has a non-empty reply of at least 5 words.
        Spam emails should have NO reply (penalise if they do).
        """
        non_spam = [e for e in self.emails if e["correct_label"] != "spam"]
        spam     = [e for e in self.emails if e["correct_label"] == "spam"]

        if not non_spam:
            return 1.0

        # Credit for replying to non-spam emails
        reply_credits = sum(
            1 for e in non_spam
            if len(replies.get(e["id"], "").split()) >= 5
        )
        # Penalty for replying to spam
        spam_penalty = sum(
            1 for e in spam
            if replies.get(e["id"], "").strip()
        )

        score = reply_credits / len(non_spam)
        score -= (spam_penalty * 0.2)          # 20% deduction per spam reply
        return max(0.0, min(1.0, score))

    def _score_priority(self, priority_order: list[str]) -> float:
        """
        Check that urgent emails appear before normal/spam in the list.
        Uses a simple swap-distance metric.
        """
        if not priority_order:
            return 0.0

        # Build ideal order: urgent first, then normal, then spam
        rank = {"urgent": 0, "normal": 1, "spam": 2}
        email_map = {e["id"]: e["correct_label"] for e in self.emails}

        ideal = sorted(
            [e["id"] for e in self.emails],
            key=lambda eid: rank.get(email_map.get(eid, "normal"), 1)
        )

        # Count how many pairs are in the correct relative order
        ids_in_answer = [eid for eid in priority_order if eid in email_map]
        if len(ids_in_answer) < 2:
            return 0.5 if ids_in_answer else 0.0

        ideal_pos  = {eid: i for i, eid in enumerate(ideal)}
        answer_pos = {eid: i for i, eid in enumerate(ids_in_answer)}

        pairs_total   = 0
        pairs_correct = 0
        eids = list(email_map.keys())
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                a, b = eids[i], eids[j]
                if a not in answer_pos or b not in answer_pos:
                    continue
                pairs_total += 1
                ideal_order  = ideal_pos[a]  < ideal_pos[b]
                answer_order = answer_pos[a] < answer_pos[b]
                if ideal_order == answer_order:
                    pairs_correct += 1

        return pairs_correct / pairs_total if pairs_total else 0.0
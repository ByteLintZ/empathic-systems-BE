import logging
import os
import time
from collections import deque
from datetime import datetime
from typing import Dict


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


PROMPT_LIMIT_ENABLED = _parse_bool_env("PROMPT_LIMIT_ENABLED", False)


class UserPromptLimiter:
    """
    Service to limit the number of prompts per user to prevent excessive API usage.
    Tracks prompts per user and enforces rolling window limits when enabled.
    """

    def __init__(
        self,
        max_prompts_per_user: int | None = None,
        window_minutes: int | None = None,
        enabled: bool | None = None,
    ):
        self.enabled = PROMPT_LIMIT_ENABLED if enabled is None else enabled
        self.max_prompts_per_user = (
            max_prompts_per_user
            if max_prompts_per_user is not None
            else _parse_int_env("RATE_LIMIT_REQUESTS_PER_DAY", 3)
        )
        self.window_minutes = (
            window_minutes
            if window_minutes is not None
            else _parse_int_env("RATE_LIMIT_WINDOW_MINUTES", 1440)
        )
        self.reset_hours = self.window_minutes / 60

        self.user_prompts: Dict[str, deque] = {}

        state = "enabled" if self.enabled else "disabled"
        logging.info(
            f"UserPromptLimiter initialized ({state}): "
            f"{self.max_prompts_per_user} prompts per user per {self.window_minutes} minutes"
        )

    def get_user_id_from_request(self, request) -> str:
        """Extract user identifier from Authorization header (Bearer token or raw token)."""
        auth_header = getattr(request, "headers", {}).get("authorization")
        if auth_header:
            if auth_header.lower().startswith("bearer "):
                token = auth_header[7:].strip()
            else:
                token = auth_header.strip()
            if token:
                return token
        return "unknown_user"

    def _cleanup_old_prompts(self, user_id: str):
        """Remove prompts outside the rolling window and drop empty entries."""
        prompts = self.user_prompts.get(user_id)
        if not prompts:
            return
        cutoff_time = time.time() - (self.window_minutes * 60)
        while prompts and prompts[0] < cutoff_time:
            prompts.popleft()
        if not prompts:
            self.user_prompts.pop(user_id, None)

    def can_user_make_prompt(self, user_id: str) -> tuple[bool, int, int]:
        """
        Check if user can make another prompt.
        Returns: (can_make_prompt, prompts_used, prompts_remaining)
        """
        if not self.enabled:
            return True, 0, self.max_prompts_per_user

        self._cleanup_old_prompts(user_id)
        prompts_used = len(self.user_prompts.get(user_id, ()))
        prompts_remaining = max(0, self.max_prompts_per_user - prompts_used)
        can_make_prompt = prompts_used < self.max_prompts_per_user
        return can_make_prompt, prompts_used, prompts_remaining

    def record_prompt(self, user_id: str) -> bool:
        """
        Record a prompt for the user when rate limiting is enabled.
        Returns True if recorded (or if limiting is disabled), False if limit exceeded.
        """
        if not self.enabled:
            return True

        can_prompt, used, _ = self.can_user_make_prompt(user_id)
        if not can_prompt:
            logging.warning(f"User {user_id[:8]} exceeded prompt limit ({used}/{self.max_prompts_per_user})")
            return False

        self.user_prompts.setdefault(user_id, deque()).append(time.time())
        logging.info(f"User {user_id[:8]} made prompt {used + 1}/{self.max_prompts_per_user}")
        return True

    def get_user_stats(self, user_id: str) -> dict:
        """Get current stats for a user"""
        self._cleanup_old_prompts(user_id)
        can_prompt, used, remaining = self.can_user_make_prompt(user_id)

        next_reset = None
        prompts = self.user_prompts.get(user_id)
        if not can_prompt and prompts:
            next_reset_time = prompts[0] + (self.window_minutes * 60)
            next_reset = datetime.fromtimestamp(next_reset_time).isoformat()

        return {
            "enabled": self.enabled,
            "user_id": user_id,
            "prompts_used": used,
            "prompts_remaining": remaining,
            "max_prompts": self.max_prompts_per_user,
            "can_make_prompt": can_prompt,
            "next_reset": next_reset,
            "reset_hours": self.reset_hours,
        }

    def get_all_stats(self) -> dict:
        """Get stats for all active users"""
        for user_id in list(self.user_prompts.keys()):
            self._cleanup_old_prompts(user_id)

        total_users = len(self.user_prompts)
        total_prompts = sum(len(prompts) for prompts in self.user_prompts.values())
        users_at_limit = sum(
            1 for user_id in self.user_prompts if not self.can_user_make_prompt(user_id)[0]
        )

        return {
            "enabled": self.enabled,
            "total_active_users": total_users,
            "total_prompts_today": total_prompts,
            "users_at_limit": users_at_limit,
            "max_prompts_per_user": self.max_prompts_per_user,
            "reset_hours": self.reset_hours,
            "timestamp": datetime.now().isoformat(),
        }


# Global limiter instance
user_limiter = UserPromptLimiter()

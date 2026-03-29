from __future__ import annotations

import logging
from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str
    chat_id: str
    message_thread_id: str = ""
    timeout_seconds: int = 15


class TelegramNotifier:
    def __init__(self, config: TelegramConfig, logger: logging.Logger) -> None:
        self._config = config
        self._logger = logger

    @property
    def enabled(self) -> bool:
        return bool(self._config.bot_token and self._config.chat_id)

    def send(self, message: str) -> bool:
        if not self.enabled:
            return False

        url = f"https://api.telegram.org/bot{self._config.bot_token}/sendMessage"
        payload: dict[str, object] = {
            "chat_id": self._config.chat_id,
            "text": message[:4000],
            "disable_web_page_preview": True,
        }

        if self._config.message_thread_id:
            payload["message_thread_id"] = self._config.message_thread_id

        try:
            resp = requests.post(url, json=payload, timeout=self._config.timeout_seconds)
            resp.raise_for_status()
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("Telegram notification failed: %s", exc)
            return False

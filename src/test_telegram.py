from __future__ import annotations

import argparse
import logging
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.notifications import TelegramConfig, TelegramNotifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Send a one-off Telegram test notification")
    parser.add_argument("--message", default=None, help="Custom message text")
    parser.add_argument("--bot-token", default=None, help="Override TELEGRAM_BOT_TOKEN")
    parser.add_argument("--chat-id", default=None, help="Override TELEGRAM_CHAT_ID")
    parser.add_argument("--thread-id", default=None, help="Override TELEGRAM_MESSAGE_THREAD_ID")
    parser.add_argument("--timeout-seconds", type=int, default=15)
    return parser


def main() -> int:
    args = build_parser().parse_args()

    bot_token = (args.bot_token or settings.telegram_bot_token or "").strip()
    chat_id = (args.chat_id or settings.telegram_chat_id or "").strip()
    thread_id = (args.thread_id if args.thread_id is not None else settings.telegram_message_thread_id).strip()

    if not bot_token:
        print("Missing TELEGRAM_BOT_TOKEN (set in .env or pass --bot-token)")
        return 1
    if not chat_id:
        print("Missing TELEGRAM_CHAT_ID (set in .env or pass --chat-id)")
        return 1

    logger = logging.getLogger("telegram_test")
    logger.setLevel(logging.INFO)
    logger.handlers = [logging.StreamHandler(sys.stdout)]

    notifier = TelegramNotifier(
        TelegramConfig(
            bot_token=bot_token,
            chat_id=chat_id,
            message_thread_id=thread_id,
            timeout_seconds=max(1, int(args.timeout_seconds)),
        ),
        logger,
    )

    default_message = (
        "Moneyball Telegram test OK\n"
        f"Host: {socket.gethostname()}\n"
        f"Time (UTC): {datetime.now(timezone.utc).isoformat()}"
    )
    message = args.message if args.message is not None else default_message

    sent = notifier.send(message)
    if not sent:
        print("Telegram test failed. Check token/chat id/thread id and bot permissions.")
        return 2

    print("Telegram test sent successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

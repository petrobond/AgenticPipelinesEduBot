from __future__ import annotations

import asyncio

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand, LinkPreviewOptions

from app.config import get_settings
from app.logging import configure_logging
from bot.commands import client, router


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file or None)
    if not settings.telegram_bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")
    bot = Bot(
        settings.telegram_bot_token,
        default=DefaultBotProperties(
            parse_mode=ParseMode.HTML,
            link_preview=LinkPreviewOptions(is_disabled=True),
        ),
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    await bot.set_my_commands(
        [
            BotCommand(command="ask", description="вопрос по статьям"),
            BotCommand(command="search", description="поиск фрагментов"),
            BotCommand(command="papers", description="список источников"),
            BotCommand(command="paper", description="ссылка на PDF"),
            BotCommand(command="sources", description="источники ответа"),
            BotCommand(command="export", description="экспорт в markdown"),
            BotCommand(command="stats", description="статистика"),
            BotCommand(command="help", description="справка"),
        ]
    )
    try:
        await dispatcher.start_polling(bot, allowed_updates=dispatcher.resolve_used_update_types())
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())

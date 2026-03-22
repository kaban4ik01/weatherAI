import asyncio
import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup
from dotenv import load_dotenv
from groq import AsyncGroq

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# У вас в конфиге есть локальный HTTP-прокси:
# 127.0.0.1:10809
TELEGRAM_PROXY_URL = os.getenv("TELEGRAM_PROXY_URL", "http://127.0.0.1:10809")
HTTP_PROXY_URL = os.getenv("HTTP_PROXY_URL", "http://127.0.0.1:10809")

DEFAULT_CITY = os.getenv("DEFAULT_CITY", "Москва")

DATA_FILE = Path("data.json")
FILE_LOCK = asyncio.Lock()

groq_http_client: httpx.AsyncClient | None = None
weather_http_client: httpx.AsyncClient | None = None
groq_client: AsyncGroq | None = None


class Form(StatesGroup):
    waiting_for_city = State()


def get_main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="Изменить город по умолчанию")]],
        resize_keyboard=True
    )


def load_data() -> dict:
    if not DATA_FILE.exists():
        return {}

    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return {}
            return json.loads(content)
    except (json.JSONDecodeError, OSError):
        return {}


def save_data(data: dict) -> None:
    temp_file = DATA_FILE.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    temp_file.replace(DATA_FILE)


def ensure_user(data: dict, user_id: int) -> str:
    uid = str(user_id)
    if uid not in data:
        data[uid] = {
            "default_city": DEFAULT_CITY,
            "requests": []
        }
    return uid


async def get_user_city(user_id: int) -> str:
    async with FILE_LOCK:
        data = load_data()
        uid = ensure_user(data, user_id)
        save_data(data)
        return data[uid].get("default_city", DEFAULT_CITY)


async def set_user_city(user_id: int, city: str) -> None:
    async with FILE_LOCK:
        data = load_data()
        uid = ensure_user(data, user_id)
        data[uid]["default_city"] = city
        save_data(data)


async def save_user_request(user_id: int, text: str, parsed: dict, weather: dict | None) -> None:
    async with FILE_LOCK:
        data = load_data()
        uid = ensure_user(data, user_id)

        data[uid]["requests"].append({
            "text": text,
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "default_city_at_request": data[uid]["default_city"],
            "parsed_by_llm": parsed,
            "weather_result": weather,
        })

        save_data(data)


def extract_json_from_text(text: str) -> dict:
    text = text.strip()

    # если модель зачем-то завернула в ```json
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    data = json.loads(text)

    raw_time = str(data.get("time_of_day", "")).strip().lower()
    time_map = {
        "утро": "morning",
        "утром": "morning",
        "morning": "morning",

        "день": "day",
        "днем": "day",
        "днём": "day",
        "day": "day",

        "вечер": "evening",
        "вечером": "evening",
        "evening": "evening",

        "ночь": "night",
        "ночью": "night",
        "night": "night",
        "": "",
    }

    normalized = {
        "city": str(data.get("city", "")).strip(),
        "date": str(data.get("date", "")).strip(),
        "time_of_day": time_map.get(raw_time, raw_time),
    }

    return normalized


def validate_parsed_result(parsed: dict, default_city: str) -> dict:
    city = parsed.get("city", "").strip() or default_city
    date_str = parsed.get("date", "").strip()
    time_of_day = parsed.get("time_of_day", "").strip()

    if time_of_day not in {"", "morning", "day", "evening", "night"}:
        time_of_day = ""

    if not date_str:
        date_str = date.today().isoformat()

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str):
        raise ValueError("LLM вернула дату не в формате YYYY-MM-DD")

    # проверка что дата вообще существует
    datetime.strptime(date_str, "%Y-%m-%d")

    return {
        "city": city,
        "date": date_str,
        "time_of_day": time_of_day,
    }


async def parse_user_query_with_groq(user_text: str, default_city: str) -> dict:
    global groq_client

    if groq_client is None:
        raise RuntimeError("Groq client не инициализирован")

    today = date.today().isoformat()

    system_prompt = (
        "Ты — парсер пользовательских запросов о погоде.\n"
        "Верни ТОЛЬКО JSON без пояснений и без markdown.\n\n"

        f"Сегодняшняя дата: {today}.\n\n"

        "Верни ровно такой объект:\n"
        "{\n"
        '  "city": "...",\n'
        '  "date": "YYYY-MM-DD",\n'
        '  "time_of_day": "morning | day | evening | night | пустая строка"\n'
        "}\n\n"

        "Правила:\n"
        f'1. Если город не указан, используй город по умолчанию: "{default_city}".\n'
        "2. Поле date всегда возвращай в формате YYYY-MM-DD.\n"
        '3. Если пользователь пишет "сегодня", верни сегодняшнюю дату.\n'
        '4. Если пользователь пишет "завтра", верни следующий день.\n'
        '5. Если пользователь пишет "послезавтра", верни дату через два дня.\n'
        '6. Если пользователь пишет день недели, например "в пятницу", '
        "верни ближайшую соответствующую дату начиная с сегодняшнего дня.\n"
        '7. Если пользователь пишет дату без года, например "20 марта", используй текущий год. '
        "Если такая дата уже прошла, используй следующий год.\n"
        f'8. Если дата вообще не указана, верни "{today}".\n'
        '9. Если время суток указано как "утром", "днем", "днём", "вечером", "ночью", '
        'преобразуй в morning/day/evening/night.\n'
        '10. Если время суток не указано, верни пустую строку.\n'
        "11. Никакого текста кроме JSON."
    )

    response = await groq_client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    )

    content = response.choices[0].message.content
    parsed = extract_json_from_text(content)
    return validate_parsed_result(parsed, default_city)


async def geocode_city(city: str) -> dict:
    global weather_http_client

    if weather_http_client is None:
        raise RuntimeError("Weather HTTP client не инициализирован")

    response = await weather_http_client.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={
            "name": city,
            "count": 1,
            "language": "ru",
            "format": "json",
        },
    )
    response.raise_for_status()
    data = response.json()

    results = data.get("results") or []
    if not results:
        raise ValueError(f'Город "{city}" не найден')

    best = results[0]

    return {
        "name": best.get("name", city),
        "country": best.get("country", ""),
        "admin1": best.get("admin1", ""),
        "latitude": best["latitude"],
        "longitude": best["longitude"],
        "timezone": best.get("timezone", "auto"),
    }


def wmo_code_to_text(code: int) -> str:
    mapping = {
        0: "ясно",
        1: "преимущественно ясно",
        2: "переменная облачность",
        3: "пасмурно",
        45: "туман",
        48: "изморозевый туман",
        51: "слабая морось",
        53: "морось",
        55: "сильная морось",
        56: "слабая ледяная морось",
        57: "сильная ледяная морось",
        61: "слабый дождь",
        63: "дождь",
        65: "сильный дождь",
        66: "слабый ледяной дождь",
        67: "сильный ледяной дождь",
        71: "слабый снег",
        73: "снег",
        75: "сильный снег",
        77: "снежная крупа",
        80: "слабые ливни",
        81: "ливни",
        82: "сильные ливни",
        85: "слабый снегопад",
        86: "сильный снегопад",
        95: "гроза",
        96: "гроза с небольшим градом",
        99: "гроза с сильным градом",
    }
    return mapping.get(code, f"код погоды {code}")


def russian_time_of_day(value: str) -> str:
    return {
        "morning": "утро",
        "day": "день",
        "evening": "вечер",
        "night": "ночь",
        "": "не указано",
    }.get(value, value)


def target_hour_for_time_of_day(time_of_day: str) -> int:
    return {
        "morning": 9,
        "day": 14,
        "evening": 19,
        "night": 2,
        "": 12,
    }.get(time_of_day, 12)


async def get_weather(location: dict, query_date: str, time_of_day: str) -> dict:
    global weather_http_client

    if weather_http_client is None:
        raise RuntimeError("Weather HTTP client не инициализирован")

    response = await weather_http_client.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "timezone": "auto",
            "forecast_days": 16,
            "hourly": ",".join([
                "temperature_2m",
                "apparent_temperature",
                "precipitation_probability",
                "weather_code",
                "wind_speed_10m",
            ]),
            "daily": ",".join([
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_probability_max",
                "wind_speed_10m_max",
            ]),
        },
    )
    response.raise_for_status()
    data = response.json()

    if time_of_day:
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        temperatures = hourly.get("temperature_2m", [])
        apparent = hourly.get("apparent_temperature", [])
        precip = hourly.get("precipitation_probability", [])
        weather_codes = hourly.get("weather_code", [])
        wind = hourly.get("wind_speed_10m", [])

        slots = []
        for i, t in enumerate(times):
            if t.startswith(query_date):
                slots.append({
                    "time": t,
                    "temperature_2m": temperatures[i],
                    "apparent_temperature": apparent[i],
                    "precipitation_probability": precip[i],
                    "weather_code": weather_codes[i],
                    "wind_speed_10m": wind[i],
                })

        if not slots:
            raise ValueError("Прогноз на эту дату не найден")

        target_hour = target_hour_for_time_of_day(time_of_day)

        def slot_key(slot: dict):
            hour = int(slot["time"][11:13])
            return abs(hour - target_hour), hour

        chosen = min(slots, key=slot_key)

        return {
            "mode": "hourly",
            "location": location,
            "query_date": query_date,
            "time_of_day": time_of_day,
            "resolved_time": chosen["time"],
            "weather_text": wmo_code_to_text(int(chosen["weather_code"])),
            "temperature_2m": chosen["temperature_2m"],
            "apparent_temperature": chosen["apparent_temperature"],
            "precipitation_probability": chosen["precipitation_probability"],
            "wind_speed_10m": chosen["wind_speed_10m"],
            "weather_code": chosen["weather_code"],
        }

    daily = data.get("daily", {})
    dates = daily.get("time", [])
    weather_codes = daily.get("weather_code", [])
    temp_max = daily.get("temperature_2m_max", [])
    temp_min = daily.get("temperature_2m_min", [])
    precip_max = daily.get("precipitation_probability_max", [])
    wind_max = daily.get("wind_speed_10m_max", [])

    found_index = None
    for i, d in enumerate(dates):
        if d == query_date:
            found_index = i
            break

    if found_index is None:
        raise ValueError("Прогноз на эту дату не найден")

    return {
        "mode": "daily",
        "location": location,
        "query_date": query_date,
        "time_of_day": "",
        "resolved_time": query_date,
        "weather_text": wmo_code_to_text(int(weather_codes[found_index])),
        "temperature_2m_max": temp_max[found_index],
        "temperature_2m_min": temp_min[found_index],
        "precipitation_probability_max": precip_max[found_index],
        "wind_speed_10m_max": wind_max[found_index],
        "weather_code": weather_codes[found_index],
    }


def format_location(location: dict) -> str:
    parts = [location.get("name", "")]
    if location.get("admin1"):
        parts.append(location["admin1"])
    if location.get("country"):
        parts.append(location["country"])
    return ", ".join(part for part in parts if part)


def build_weather_answer(parsed: dict, weather: dict) -> str:
    location_text = format_location(weather["location"])
    time_ru = russian_time_of_day(parsed["time_of_day"])

    header = (
        f'Город - "{parsed["city"]}"\n'
        f'Дата - "{parsed["date"]}"\n'
        f'Время дня - "{time_ru}"\n\n'
        f"Локация: {location_text}\n"
    )

    if weather["mode"] == "hourly":
        return (
            header
            + f'Время прогноза: {weather["resolved_time"].replace("T", " ")}\n'
            + f'Погода: {weather["weather_text"]}\n'
            + f'Температура: {weather["temperature_2m"]}°C\n'
            + f'Ощущается как: {weather["apparent_temperature"]}°C\n'
            + f'Вероятность осадков: {weather["precipitation_probability"]}%\n'
            + f'Ветер: {weather["wind_speed_10m"]} км/ч'
        )

    return (
        header
        + f'Погода за день: {weather["weather_text"]}\n'
        + f'Температура: от {weather["temperature_2m_min"]}°C до {weather["temperature_2m_max"]}°C\n'
        + f'Макс. вероятность осадков: {weather["precipitation_probability_max"]}%\n'
        + f'Макс. ветер: {weather["wind_speed_10m_max"]} км/ч'
    )


async def start_handler(message: Message) -> None:
    city = await get_user_city(message.from_user.id)
    await message.answer(
        "Привет!\n"
        f"Город по умолчанию: {city}\n\n"
        "Примеры запросов:\n"
        "• Какая погода в Томске завтра вечером?\n"
        "• Что по погоде в Москве в пятницу?\n"
        "• Какая погода послезавтра утром?\n\n"
        "Если город не указан, я использую город по умолчанию.",
        reply_markup=get_main_keyboard(),
    )


async def change_city_button(message: Message, state: FSMContext) -> None:
    await state.set_state(Form.waiting_for_city)
    await message.answer("Введите новый город по умолчанию:")


async def city_input(message: Message, state: FSMContext) -> None:
    new_city = message.text.strip()
    await set_user_city(message.from_user.id, new_city)
    await state.clear()

    await message.answer(
        f"Город по умолчанию изменён на: {new_city}",
        reply_markup=get_main_keyboard(),
    )


async def any_text_handler(message: Message) -> None:
    user_text = message.text.strip()
    default_city = await get_user_city(message.from_user.id)

    try:
        parsed = await parse_user_query_with_groq(user_text, default_city)

        query_date = datetime.strptime(parsed["date"], "%Y-%m-%d").date()
        today = date.today()

        if query_date < today:
            await message.answer(
                "Пока поддерживаю только сегодня и будущие даты.",
                reply_markup=get_main_keyboard(),
            )
            return

        if query_date > today + timedelta(days=15):
            await message.answer(
                "Open-Meteo даёт прогноз только примерно на 16 дней вперёд. "
                "Укажите дату ближе.",
                reply_markup=get_main_keyboard(),
            )
            return

        location = await geocode_city(parsed["city"])
        weather = await get_weather(location, parsed["date"], parsed["time_of_day"])

        await save_user_request(message.from_user.id, user_text, parsed, weather)

        await message.answer(
            build_weather_answer(parsed, weather),
            reply_markup=get_main_keyboard(),
        )

    except json.JSONDecodeError:
        await message.answer(
            "Модель вернула битый JSON. Попробуйте ещё раз.",
            reply_markup=get_main_keyboard(),
        )
    except httpx.HTTPError as e:
        await message.answer(
            f"Сетевая ошибка при обращении к API:\n{e}",
            reply_markup=get_main_keyboard(),
        )
    except ValueError as e:
        await message.answer(
            str(e),
            reply_markup=get_main_keyboard(),
        )
    except Exception as e:
        await message.answer(
            f"Неожиданная ошибка:\n{e}",
            reply_markup=get_main_keyboard(),
        )


async def main() -> None:
    global groq_http_client, weather_http_client, groq_client

    if not BOT_TOKEN:
        raise ValueError("Не найдена переменная BOT_TOKEN в .env")

    if not GROQ_API_KEY:
        raise ValueError("Не найдена переменная GROQ_API_KEY в .env")

    # Клиент для Groq
    groq_http_client = httpx.AsyncClient(
        proxy=HTTP_PROXY_URL,
        timeout=60.0,
        trust_env=False,
    )
    groq_client = AsyncGroq(
        api_key=GROQ_API_KEY,
        http_client=groq_http_client,
    )

    # Клиент для Open-Meteo
    weather_http_client = httpx.AsyncClient(
        proxy=HTTP_PROXY_URL,
        timeout=30.0,
        trust_env=False,
    )

    # Сессия Telegram через локальный HTTP proxy
    telegram_session = AiohttpSession(proxy=TELEGRAM_PROXY_URL)

    bot = Bot(token=BOT_TOKEN, session=telegram_session)
    dp = Dispatcher(storage=MemoryStorage())

    dp.message.register(start_handler, CommandStart())
    dp.message.register(change_city_button, F.text == "Изменить город по умолчанию")
    dp.message.register(city_input, Form.waiting_for_city)
    dp.message.register(any_text_handler, F.text)

    print("Бот запущен")

    try:
        await dp.start_polling(bot)
    finally:
        if weather_http_client is not None:
            await weather_http_client.aclose()
        if groq_http_client is not None:
            await groq_http_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
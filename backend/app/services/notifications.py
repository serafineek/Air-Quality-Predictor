"""Codzienny e-mail z prognozą jakości powietrza dla ulubionego miasta użytkownika."""

from __future__ import annotations

import asyncio
import logging
import smtplib
import ssl
from datetime import datetime, timedelta
from email.message import EmailMessage
from html import escape
from zoneinfo import ZoneInfo

from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.database import SessionLocal
from app.models.user import User
from app.services.air_quality import CLASS_LABELS, classify_pm25
from app.services.gios import fetch_daily_history, fetch_recent_pm25
from app.services.forecast import build_forecast_days, cams_daily_means, weather_frame
from app.services.forecast_daily import load_daily_bundle, nearest_city, predict_daily
from app.services.model_store import best_run, latest_runs, load_bundle
from app.services.mail_settings import load as mail_state
from app.services.openmeteo import OpenMeteoError, fetch_forecast, fetch_past_weather

logger = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 300

ADVICE = {
    0: [
        "Powietrze jest czyste, możesz spokojnie wychodzić na dwór.",
        "To dobry dzień na spacer, bieganie i wietrzenie mieszkania.",
    ],
    1: [
        "Osoby wrażliwe (alergicy, astmatycy, dzieci, seniorzy) niech ograniczą długi wysiłek na zewnątrz.",
        "Wietrz mieszkanie krótko, najlepiej w ciągu dnia i z dala od ruchliwych ulic.",
        "Trening na zewnątrz zaplanuj lżejszy albo przenieś do środka.",
    ],
    2: [
        "Przewidywane stężenie PM2.5 przekracza 35 µg/m³ (próg dobowy US EPA).",
        "Ogranicz dłuższy lub intensywny wysiłek na zewnątrz - zwłaszcza dzieci, seniorzy, astmatycy i osoby z chorobami serca.",
        "Wietrz krótko poza godzinami szczytu grzewczego; jeśli masz oczyszczacz powietrza, włącz go.",
        "Przy silnym zadymieniu lub dłuższym pobycie na zewnątrz rozważ maseczkę z filtrem FFP2.",
    ],
}

SUBJECT_LABELS = {
    0: "dobre",
    1: "umiarkowane",
    2: "złe (wysokie PM2.5)",
}


def _target_day(period: str, now_local: datetime) -> tuple[str, str]:
    """Morning mail is about today, evening mail about tomorrow."""
    if period == "morning":
        return now_local.date().isoformat(), "dzisiaj"
    return (now_local.date() + timedelta(days=1)).isoformat(), "jutro"


def _level_index(day: dict) -> tuple[int | None, str]:
    model = day.get("model")
    if model:
        return CLASS_LABELS.index(model["predicted_class"]), "model"
    return classify_pm25(day.get("cams_pm2_5")), "CAMS"


def extra_tips(day: dict, level: int | None) -> list[str]:
    tips = []
    wind = day.get("wind_speed")
    temp = day.get("temperature")
    if level is not None and level >= 1 and wind is not None and wind < 8:
        tips.append("Wiatr będzie słaby, więc zanieczyszczenia mogą się utrzymywać przy ziemi.")
    if level is not None and level >= 1 and temp is not None and temp < 3:
        tips.append("Niska temperatura to intensywne ogrzewanie domów, częsta przyczyna smogu.")
    if level is not None and level >= 1 and (day.get("precipitation") or 0) >= 2:
        tips.append("Opady powinny częściowo oczyścić powietrze.")
    return tips


async def build_digest(user: User, db) -> dict:
    """Prepare the content of the e-mail (without sending it)."""
    if user.city_latitude is None or user.city_longitude is None:
        raise ValueError("Najpierw ustaw ulubione miasto w profilu.")

    raw = await fetch_forecast(user.city_latitude, user.city_longitude)
    city_tz_name = (raw.get("weather") or {}).get("timezone") or settings.NOTIFY_TIMEZONE
    try:
        tz = ZoneInfo(city_tz_name)
    except Exception:  # noqa: BLE001
        tz = ZoneInfo(settings.NOTIFY_TIMEZONE)
    now_local = datetime.now(tz)
    target, word = _target_day(user.notify_period, now_local)
    daily_bundle = load_daily_bundle()
    bundle = None
    if daily_bundle is None:
        runs = latest_runs(db)
        if runs:
            try:
                bundle = load_bundle(best_run(runs))
            except OSError:
                bundle = None

    bundle_for_days = bundle
    recent = (
        await fetch_recent_pm25(user.city_latitude, user.city_longitude)
        if bundle_for_days is not None
        else None
    )

    def compose() -> list[dict]:
        return build_forecast_days(
            weather_frame(raw["weather"]),
            cams_daily_means(raw["air"]),
            bundle_for_days,
            (user.city_latitude, user.city_longitude),
            recent["frame"] if recent else None,
        )

    days = await run_in_threadpool(compose)

    if daily_bundle is not None:
        city_key = nearest_city(daily_bundle, user.city_latitude, user.city_longitude)
        history, past_raw = await asyncio.gather(
            fetch_daily_history(user.city_latitude, user.city_longitude),
            fetch_past_weather(user.city_latitude, user.city_longitude),
            return_exceptions=True,
        )
        if not isinstance(history, Exception) and history is not None and city_key is not None:
            try:
                import pandas as pd

                def daily_preds() -> dict:
                    past_frame = (
                        weather_frame(past_raw)
                        if not isinstance(past_raw, Exception) and past_raw is not None
                        else pd.DataFrame()
                    )
                    return predict_daily(
                        daily_bundle,
                        city_key,
                        user.city_latitude,
                        user.city_longitude,
                        weather_frame(raw["weather"]),
                        raw["air"],
                        history,
                        past_frame,
                        None,
                    )

                preds = await run_in_threadpool(daily_preds)
                for d in days:
                    pred = preds.get(d["date"])
                    if pred is not None:
                        d["model"] = pred["model"]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Daily model fallback in digest: %s", exc)
    day = next((d for d in days if d["date"] == target), None)
    if day is None:
        raise OpenMeteoError("Brak prognozy na wybrany dzień.")

    level, source = _level_index(day)
    if level is None:
        raise OpenMeteoError("Brak danych o jakości powietrza na wybrany dzień.")
    city = user.city or "Twoja lokalizacja"
    label = CLASS_LABELS[level]
    advice = ADVICE.get(level, [])
    advice = advice + extra_tips(day, level)

    subject = f"AirQ, {city}: {word} powietrze {SUBJECT_LABELS[level]}"
    lines = [f"Cześć {user.username},", "", f"prognoza jakości powietrza dla miasta {city} na {word} ({target}):", ""]
    lines.append(f"Ocena: {label} (źródło: {source}, skala dobowa WHO ≤15 / US EPA >35 µg/m³)")
    if day.get("cams_pm2_5") is not None:
        lines.append(f"PM2.5 według prognozy CAMS: {day['cams_pm2_5']:.0f} µg/m³")
    if day.get("model"):
        probability = day["model"]["probabilities"][day["model"]["predicted_class"]]
        lines.append(f"Pewność modelu: {min(probability * 100, 99):.0f}%")
    weather_parts = []
    if day.get("temperature") is not None:
        weather_parts.append(f"{day['temperature']:.0f}°C")
    if day.get("wind_speed") is not None:
        weather_parts.append(f"wiatr {day['wind_speed']:.0f} km/h")
    if day.get("pressure") is not None:
        weather_parts.append(f"ciśnienie {day['pressure']:.0f} hPa")
    if weather_parts:
        lines.append("Pogoda: " + ", ".join(weather_parts))
    lines += ["", "Co robić:"] + [f"- {tip}" for tip in advice]
    lines += ["", f"Szczegóły: {settings.APP_URL}", "", "Wyłączysz to powiadomienie w profilu."]
    text = "\n".join(lines)

    palette = {
        0: ("#2f7d4f", "#e8f5ee", "Dobry"),
        1: ("#b7791f", "#fef6e8", "Umiarkowany"),
        2: ("#c4281c", "#fdecea", "Niebezpieczny"),
    }
    accent, badge_bg, badge = palette.get(level, ("#555", "#f4f4f4", label))
    items = "".join(f"<li style='margin:6px 0;line-height:1.45'>{escape(t)}</li>" for t in advice)
    model_line = ""
    if day.get("model"):
        model_line = (
            f"<p style='margin:8px 0 0;font-size:14px;color:#444'>"
            f"Prognoza modelu: <b>{escape(day['model']['predicted_class'])}</b></p>"
        )
    cams_line = ""
    if day.get("cams_pm2_5") is not None:
        cams_line = (
            f"<p style='margin:4px 0;font-size:13px;color:#666'>"
            f"PM2.5 (prognoza CAMS, nie pomiar): {day['cams_pm2_5']:.0f} µg/m³</p>"
        )
    weather_line = ""
    if day.get("temperature") is not None and day.get("wind_speed") is not None:
        weather_line = (
            f"<p style='margin:4px 0;font-size:14px;color:#444'>"
            f"Pogoda: {day['temperature']:.0f}°C, wiatr {day['wind_speed']:.0f} km/h</p>"
        )
    html = (
        "<div style='font-family:Segoe UI,Arial,sans-serif;max-width:560px;margin:0 auto;"
        "background:#fafafa;padding:24px;border-radius:12px;color:#1c1c1c'>"
        "<div style='background:#fff;border-radius:10px;padding:20px;"
        "box-shadow:0 1px 4px rgba(0,0,0,.08)'>"
        f"<p style='margin:0 0 12px'>Cześć <b>{escape(user.username)}</b>,</p>"
        f"<p style='margin:0 0 16px;color:#444'>Alert jakości powietrza - "
        f"<b>{escape(city)}</b>, {word} ({target})</p>"
        f"<div style='display:inline-block;padding:8px 14px;border-radius:999px;"
        f"background:{badge_bg};color:{accent};font-weight:700;font-size:15px'>{escape(badge)}</div>"
        f"{model_line}{cams_line}{weather_line}"
        f"<p style='margin:20px 0 8px;font-weight:600'>Co robić</p>"
        f"<ul style='margin:0;padding-left:18px'>{items}</ul>"
        f"<p style='margin:24px 0 0'>"
        f"<a href='{escape(settings.APP_URL)}' style='display:inline-block;padding:10px 18px;"
        f"background:{accent};color:#fff;text-decoration:none;border-radius:8px;"
        f"font-weight:600'>Otwórz AirQ</a></p>"
        "</div>"
        "<p style='margin:16px 0 0;font-size:12px;color:#888;text-align:center'>"
        "Wyłączysz alerty w profilu aplikacji.</p></div>"
    )
    return {
        "subject": subject,
        "text": text,
        "html": html,
        "level": level,
        "label": label,
        "target_date": target,
        "advice": advice,
    }


def _send_via_acs(to: str, digest: dict) -> None:
    """Send email via Azure Communication Services (ACS_CONNECTION_STRING + ACS_SENDER)."""
    from azure.communication.email import EmailClient

    client = EmailClient.from_connection_string(settings.ACS_CONNECTION_STRING)
    message = {
        "senderAddress": settings.ACS_SENDER,
        "recipients": {"to": [{"address": to}]},
        "content": {
            "subject": digest["subject"],
            "plainText": digest["text"],
            "html": digest["html"],
        },
    }
    poller = client.begin_send(message)
    result = poller.result(timeout=30)
    status = result.get("status") if isinstance(result, dict) else getattr(result, "status", None)
    if status and str(status).lower() not in ("succeeded", "queued", "running"):
        raise OSError(f"Azure Communication Services zwróciło status: {status}")


def send_email(to: str, digest: dict) -> None:
    if settings.acs_configured:
        _send_via_acs(to, digest)
        return
    if not settings.smtp_direct_configured:
        raise RuntimeError("Wysyłka e-mail nie jest skonfigurowana (brak ACS_* lub SMTP_HOST).")
    message = EmailMessage()
    message["Subject"] = digest["subject"]
    message["From"] = settings.SMTP_FROM
    message["To"] = to
    message.set_content(digest["text"])
    message.add_alternative(digest["html"], subtype="html")

    context = ssl.create_default_context()
    if settings.SMTP_SECURITY == "ssl":
        server = smtplib.SMTP_SSL(settings.SMTP_HOST, settings.SMTP_PORT, context=context, timeout=20)
    else:
        server = smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=20)
    with server:
        if settings.SMTP_SECURITY == "starttls":
            server.starttls(context=context)
        if settings.SMTP_USER:
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        server.send_message(message)


async def send_digest(user: User, db) -> dict:
    digest = await build_digest(user, db)
    await run_in_threadpool(send_email, user.email, digest)
    return digest


async def send_verification_email(user: User, token: str) -> None:
    """Send an email confirmation link so only verified mailboxes receive alerts."""
    base = settings.APP_URL.rstrip("/")
    url = f"{base}/verify-email?token={token}"
    subject = "AirQ - potwierdź swój adres e-mail"
    text = (
        f"Cześć {user.username},\n\n"
        f"potwierdź swój adres e-mail, aby włączyć powiadomienia o jakości powietrza w AirQ:\n"
        f"{url}\n\n"
        f"Link wygasa po 24 godzinach. Jeśli nie zakładałeś konta, zignoruj tę wiadomość."
    )
    html = (
        "<div style='font-family:Segoe UI,Arial,sans-serif;max-width:540px;margin:0 auto;"
        "background:#fafafa;padding:24px;border-radius:12px;color:#1c1c1c'>"
        "<div style='background:#fff;border-radius:10px;padding:20px;"
        "box-shadow:0 1px 4px rgba(0,0,0,.08)'>"
        f"<p style='margin:0 0 12px'>Cześć <b>{escape(user.username)}</b>,</p>"
        "<p style='margin:0 0 18px;color:#444'>Kliknij przycisk poniżej, aby potwierdzić adres "
        "e-mail i móc otrzymywać codzienne alerty jakości powietrza w AirQ:</p>"
        f"<p style='margin:0 0 18px'><a href='{escape(url)}' style='display:inline-block;"
        "padding:10px 18px;background:#1f2428;color:#fff;text-decoration:none;"
        "border-radius:6px;font-weight:600'>Potwierdź adres e-mail</a></p>"
        "<p style='margin:0;font-size:12px;color:#666'>Link jest ważny 24 godziny. "
        "Jeśli to nie Ty, po prostu zignoruj tę wiadomość.</p></div></div>"
    )
    await run_in_threadpool(send_email, user.email, {"subject": subject, "text": text, "html": html})


def _due(user: User, now_local: datetime) -> bool:
    hour = (
        settings.NOTIFY_MORNING_HOUR if user.notify_period == "morning" else settings.NOTIFY_EVENING_HOUR
    )
    stamp = f"{now_local.date().isoformat()}-{user.notify_period}"
    # okno 3 godzin: jeśli aplikacja wstała chwilę po czasie wysyłki, mail nadal wyjdzie
    return hour <= now_local.hour < hour + 3 and user.notify_last_sent != stamp


async def notification_loop() -> None:
    """Every few minutes send the e-mails that are due (once per day and period)."""
    while True:
        try:
            await asyncio.sleep(CHECK_INTERVAL_SECONDS)
            if not mail_state()["sending_active"]:
                continue
            now_local = datetime.now(ZoneInfo(settings.NOTIFY_TIMEZONE))
            db = SessionLocal()
            try:
                users = (
                    db.query(User)
                    .filter(
                        User.notify_enabled.is_(True),
                        User.city_latitude.isnot(None),
                        User.city_longitude.isnot(None),
                        (User.email_verified.is_(True) | User.is_admin.is_(True)),
                    )
                    .all()
                )
                for user in users:
                    if not _due(user, now_local):
                        continue
                    try:
                        await send_digest(user, db)
                        user.notify_last_sent = f"{now_local.date().isoformat()}-{user.notify_period}"
                        db.commit()
                    except Exception:  # noqa: BLE001 - jeden błąd nie zatrzymuje reszty
                        logger.exception("Nie udało się wysłać powiadomienia do %s", user.email)
            finally:
                db.close()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Błąd pętli powiadomień")

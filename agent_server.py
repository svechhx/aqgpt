import os
import json
import logging
import re
from datetime import datetime
from typing import List, Any, Optional

import psycopg2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airgpt-server")

# ------------------------------------------------------------
# DB CONFIG
# ------------------------------------------------------------

PG_HOST = os.getenv("PGHOST", "localhost")
PG_PORT = int(os.getenv("PGPORT", "5432"))
PG_DB = os.getenv("PGDATABASE", "airgpt")
PG_USER = os.getenv("PGUSER", "airgpt")
PG_PASSWORD = os.getenv("PGPASSWORD", "airgpt")

# ------------------------------------------------------------
# Optional LLM (air_agent) – disabled by default for stability
# ------------------------------------------------------------

USE_AIR_LLM = os.getenv("USE_AIR_LLM", "0") == "1"

air_llm = None
if USE_AIR_LLM:
    try:
        from air_agent import llm as _air_llm  # type: ignore
        air_llm = _air_llm
        logger.info("air_agent.llm imported successfully – LLM features ENABLED.")
    except Exception:
        air_llm = None
        logger.exception("Failed to import air_agent.llm – LLM features DISABLED.")


def run_sql(sql: str, params: Optional[List[Any]] = None) -> List[dict]:
    """
    Run a SQL query on the airgpt Postgres DB and return rows as list[dict].
    """
    logger.info("Running SQL: %s", sql)
    conn = None
    try:
        conn = psycopg2.connect(
            host=PG_HOST,
            port=PG_PORT,
            dbname=PG_DB,
            user=PG_USER,
            password=PG_PASSWORD,
        )
        with conn.cursor() as cur:
            cur.execute(sql, params or [])
            if cur.description is None:
                conn.commit()
                return []
            colnames = [c.name for c in cur.description]
            rows = cur.fetchall()
            return [dict(zip(colnames, r)) for r in rows]
    finally:
        if conn is not None:
            conn.close()


# ------------------------------------------------------------
# FastAPI models
# ------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    chat_history: List[Any] = []


class QueryResponse(BaseModel):
    answer: str
    context: List[Any]


# ------------------------------------------------------------
# App + CORS
# ------------------------------------------------------------

app = FastAPI(title="India-AQGPT Delhi backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # fine for local demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def safe_sql_answer(sql: str, params: Optional[List[Any]] = None, prefix: str = "") -> QueryResponse:
    """
    Run arbitrary SQL and ALWAYS return a QueryResponse.
    Used for "Query SQL:" and "SQL:" mode.
    """
    try:
        rows = run_sql(sql, params)
    except Exception as e:
        logger.exception("SQL execution failed")
        msg = f"Database error while running query:\n{e}\n\nSQL was:\n{sql}"
        return QueryResponse(answer=msg, context=[])

    if not rows:
        text = "The query ran successfully but returned no rows."
        if prefix:
            text = prefix.rstrip() + "\n\n" + text
        return QueryResponse(answer=text, context=[])

    answer_text = ""
    if prefix:
        answer_text += prefix.rstrip() + "\n\n"
    answer_text += json.dumps(rows, indent=2, default=str)
    return QueryResponse(answer=answer_text, context=rows)


def extract_date_from_text(text: str) -> Optional[str]:
    """
    Try to find a date in:
    - YYYY-MM-DD
    - DD-MM-YYYY
    Return canonical 'YYYY-MM-DD', or None.
    """
    # yyyy-mm-dd
    m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text)
    if m:
        year, month, day = m.groups()
        try:
            dt = datetime(int(year), int(month), int(day))
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # dd-mm-yyyy
    m = re.search(r"\b(\d{2})-(\d{2})-(20\d{2})\b", text)
    if m:
        day, month, year = m.groups()
        try:
            dt = datetime(int(year), int(month), int(day))
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return None


def _call_llm(prompt: str, max_new_tokens: int = 256) -> Optional[str]:
    """
    VERY DEFENSIVE wrapper around air_agent.llm.
    If LLM is disabled or crashes, we just return None.
    """
    if not USE_AIR_LLM or air_llm is None:
        return None
    try:
        resp = air_llm([{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens)
        if isinstance(resp, dict) and "text" in resp:
            return str(resp["text"]).strip()
        return str(resp).strip()
    except Exception:
        logger.exception("LLM call failed")
        return None


def maybe_enhance_with_llm(question: str, base_answer: str, rows: List[dict]) -> str:
    """
    Optional: ask the LLM to rewrite the base answer more nicely.
    For stability, ALL SQL logic is already done; LLM is just cosmetic.
    If anything goes wrong, we fall back to base_answer.
    """
    if not USE_AIR_LLM or air_llm is None:
        return base_answer

    prompt = f"""
You are India-AQGPT, a Delhi air-quality assistant.

The user asked:
{question}

Here is a draft answer that is already correct based on the data:
\"\"\"{base_answer}\"\"\"

Here is a JSON snippet of the underlying rows (do NOT change any numbers):
{json.dumps(rows[:20], default=str)}

Rewrite the draft answer in 2–6 sentences, keeping all numeric values the same.
Speak directly to the user, no meta-commentary.
"""
    llm_text = _call_llm(prompt, max_new_tokens=256)
    return llm_text if llm_text else base_answer


def llm_free_answer(question: str) -> str:
    """
    For completely open-ended questions that don't match a SQL pattern,
    we let the LLM answer (if enabled). Otherwise, explain the limitation.
    """
    if not USE_AIR_LLM or air_llm is None:
        return (
            "This question is more conceptual and not directly answered from the Delhi tables. "
            "For this demo, I only use the database and fixed policy knowledge.\n\n"
            "You can ask things like:\n"
            "- 'Using the Delhi tables, what PM2.5 and rainfall data do you have and how do they relate?'\n"
            "- 'Which month had the worst air quality?'\n"
            "- 'What was Delhi's air quality on 12-03-2024?'\n"
            "- 'Is there a correlation between humidity and PM2.5?'\n"
            "- 'What are the NAAQS limits?'"
        )

    system_prompt = """
You are India-AQGPT, a Delhi-focused air-quality assistant.

You know:
- We have a 2024 hourly dataset for Delhi (PM2.5, PM10, gases, rainfall, humidity, etc.).
- You do NOT see the raw data directly here; you can only speak in general patterns and policy details.
- Do NOT claim real-time or live values.
- Prefer Indian context: NAAQS, NCAP, Air Act, GRAP, winter pollution, monsoon washout, etc.
- 3–6 sentences, clear and direct.
"""

    prompt = system_prompt + "\n\nUser question:\n" + question
    llm_text = _call_llm(prompt, max_new_tokens=256)
    if llm_text:
        return llm_text

    return (
        "I tried to use the language model for this question but it failed. "
        "However, the backend is still connected to the Delhi database. "
        "You can ask any of the supported data questions listed in the UI."
    )


# ------------------------------------------------------------
# Deterministic NL patterns (SQL + optional LLM polish)
# ------------------------------------------------------------

def handle_nl_with_patterns(text: str) -> QueryResponse:
    lower = text.lower().strip()

    # 0) Greeting
    if lower in {"hi", "hello"} or "hello" in lower or lower.startswith("hi "):
        base = (
            "Hello! I'm India-AQGPT, a Delhi air-quality assistant.\n\n"
            "You can ask things like:\n"
            "- 'Using the Delhi tables, what PM2.5 and rainfall data do you have and how do they relate?'\n"
            "- 'Which month had the worst air quality?'\n"
            "- 'What was Delhi's air quality on 12-03-2024?'\n"
            "- 'Is there a correlation between humidity and PM2.5?'\n"
            "- 'What are the NAAQS limits or what is NCAP?'"
        )
        final = maybe_enhance_with_llm(text, base, [])
        return QueryResponse(answer=final, context=[])

    # 1) Available years in delhi_air_raw
    if "available years" in lower or ("years" in lower and "delhi_air_raw" in lower):
        sql = """
        SELECT DISTINCT EXTRACT(YEAR FROM timestamp) AS year
        FROM delhi_air_raw
        ORDER BY year;
        """
        try:
            rows = run_sql(sql)
        except Exception as e:
            logger.exception("SQL failed in 'available years'")
            return QueryResponse(
                answer=f"Database error while getting available years:\n{e}",
                context=[],
            )

        years = [int(r["year"]) for r in rows]
        base = f"In delhi_air_raw, the available years are: {years}."
        final = maybe_enhance_with_llm(text, base, rows)
        return QueryResponse(answer=final, context=rows)

    # 2) PM2.5 + rainfall relationship
    if ("pm2.5" in lower or "pm_25" in lower) and "rain" in lower:
        sql = """
        SELECT
            DATE_TRUNC('month', timestamp) AS month,
            AVG(pm_25) AS avg_pm25,
            SUM(rf_mm) AS total_rainfall
        FROM delhi_air_raw
        GROUP BY month
        ORDER BY month;
        """
        try:
            rows = run_sql(sql)
        except Exception as e:
            logger.exception("SQL failed in 'pm25 + rain'")
            return QueryResponse(
                answer=f"Database error while computing PM2.5 + rainfall:\n{e}",
                context=[],
            )

        lines = ["Monthly average PM2.5 and total rainfall for Delhi (from delhi_air_raw):"]
        for r in rows:
            month = r["month"]
            avg_pm25 = r["avg_pm25"]
            total_rf = r["total_rainfall"]
            # Defensive formatting (None -> 'N/A')
            pm_txt = f"{float(avg_pm25):.1f}" if avg_pm25 is not None else "N/A"
            rf_txt = f"{float(total_rf):.1f}" if total_rf is not None else "N/A"
            lines.append(f"- {month}: avg PM2.5 ≈ {pm_txt}, total rainfall ≈ {rf_txt} mm")

        lines.append(
            "\nRough pattern: higher rainfall months tend to have lower or improving PM2.5, "
            "while dry months usually show higher PM2.5."
        )
        base = "\n".join(lines)
        final = maybe_enhance_with_llm(text, base, rows)
        return QueryResponse(answer=final, context=rows)

    # 3) Worst month / highest PM2.5
    if ("worst" in lower or "highest" in lower) and "month" in lower:
        sql = """
        SELECT
            DATE_TRUNC('month', timestamp) AS month,
            AVG(pm_25) AS avg_pm25
        FROM delhi_air_raw
        GROUP BY month
        ORDER BY avg_pm25 DESC
        LIMIT 1;
        """
        try:
            rows = run_sql(sql)
        except Exception as e:
            logger.exception("SQL failed in 'worst month'")
            return QueryResponse(
                answer=f"Database error while finding worst month:\n{e}",
                context=[],
            )

        if not rows:
            return QueryResponse(
                answer="I couldn't find any data in delhi_air_raw to identify the worst month.",
                context=[],
            )

        r = rows[0]
        month = r["month"]
        avg_pm25 = r["avg_pm25"]
        pm_txt = f"{float(avg_pm25):.1f}" if avg_pm25 is not None else "N/A"
        base = (
            f"The month with the worst average PM2.5 in the Delhi dataset is {month}, "
            f"with an average PM2.5 of about {pm_txt} µg/m³. "
            "Higher PM2.5 values indicate poorer air quality."
        )
        final = maybe_enhance_with_llm(text, base, rows)
        return QueryResponse(answer=final, context=rows)

    # 4) Date-specific air quality
    date_str = extract_date_from_text(text)
    if date_str is not None:
        sql = """
        SELECT
            DATE(timestamp) AS day,
            AVG(pm_25) AS avg_pm25,
            AVG(pm_10) AS avg_pm10,
            AVG(rh_percent) AS avg_humidity,
            AVG(ws) AS avg_wind_speed
        FROM delhi_air_raw
        WHERE DATE(timestamp) = %s
        GROUP BY day;
        """
        try:
            rows = run_sql(sql, [date_str])
        except Exception as e:
            logger.exception("SQL failed in 'date-specific AQ'")
            return QueryResponse(
                answer=f"Database error while looking up air quality for {date_str}:\n{e}",
                context=[],
            )

        if not rows:
            return QueryResponse(
                answer=(
                    f"I did not find any records for Delhi on {date_str}. "
                    "That date may be outside the dataset range or has missing data."
                ),
                context=[],
            )

        r = rows[0]
        day = r["day"]
        avg_pm25 = r["avg_pm25"]
        avg_pm10 = r["avg_pm10"]
        avg_hum = r["avg_humidity"]
        avg_ws = r["avg_wind_speed"]

        def fmt(val, unit=""):
            if val is None:
                return "N/A"
            try:
                return f"{float(val):.1f}{unit}"
            except Exception:
                return "N/A"

        base = (
            f"On {day} in Delhi (from delhi_air_raw):\n"
            f"- PM2.5 was about {fmt(avg_pm25, ' µg/m³')}\n"
            f"- PM10 was about {fmt(avg_pm10, ' µg/m³')}\n"
            f"- Relative humidity was around {fmt(avg_hum, '%')}\n"
            f"- Wind speed was roughly {fmt(avg_ws, ' m/s')}\n"
            "Higher PM2.5 and PM10 correspond to worse air quality."
        )
        # For maximum stability, you can choose NOT to call LLM here.
        # But we still pass through maybe_enhance_with_llm; if USE_AIR_LLM=0 it is a no-op.
        final = maybe_enhance_with_llm(text, base, rows)
        return QueryResponse(answer=final, context=rows)

    # 5) Humidity vs PM2.5 overview
    if "humidity" in lower and ("pm2.5" in lower or "pm_25" in lower):
        sql = """
        SELECT
            DATE_TRUNC('month', timestamp) AS month,
            AVG(pm_25) AS avg_pm25,
            AVG(rh_percent) AS avg_humidity
        FROM delhi_air_raw
        GROUP BY month
        ORDER BY month;
        """
        try:
            rows = run_sql(sql)
        except Exception as e:
            logger.exception("SQL failed in 'humidity vs pm25'")
            return QueryResponse(
                answer=f"Database error while computing humidity vs PM2.5:\n{e}",
                context=[],
            )

        lines = ["Monthly average PM2.5 and relative humidity for Delhi:"]
        for r in rows:
            month = r["month"]
            avg_pm25 = r["avg_pm25"]
            avg_h = r["avg_humidity"]
            pm_txt = f"{float(avg_pm25):.1f}" if avg_pm25 is not None else "N/A"
            h_txt = f"{float(avg_h):.1f}" if avg_h is not None else "N/A"
            lines.append(f"- {month}: PM2.5 ≈ {pm_txt} µg/m³, humidity ≈ {h_txt}%")

        lines.append(
            "\nThe relationship between humidity and PM2.5 is complex, but this shows how "
            "pollution behaves in more humid versus drier months."
        )
        base = "\n".join(lines)
        final = maybe_enhance_with_llm(text, base, rows)
        return QueryResponse(answer=final, context=rows)

    # 6) Policy questions: NAAQS / NCAP / Air Act – canned, LLM optional
    if "naaqs" in lower or "national ambient air quality standards" in lower:
        base = (
            "National Ambient Air Quality Standards (NAAQS) in India define permissible annual "
            "and 24-hour limits for pollutants like PM2.5, PM10, SO₂, NO₂, CO, O₃, NH₃, and Pb. "
            "For example, for ambient air: PM2.5 is 40 µg/m³ (annual) and 60 µg/m³ (24-hour), "
            "while PM10 is 60 µg/m³ (annual) and 100 µg/m³ (24-hour). These standards are "
            "notified by the Central Pollution Control Board under the Air Act."
        )
        final = maybe_enhance_with_llm(text, base, [])
        return QueryResponse(answer=final, context=[])

    if "ncap" in lower or "national clean air programme" in lower:
        base = (
            "The National Clean Air Programme (NCAP) is India’s national strategy to reduce "
            "particulate pollution in non-attainment cities. It targets reductions in PM2.5 "
            "and PM10 compared to 2017 levels through city-specific action plans, better "
            "monitoring networks, and stronger coordination between agencies."
        )
        final = maybe_enhance_with_llm(text, base, [])
        return QueryResponse(answer=final, context=[])

    if "air act" in lower or "air (prevention and control of pollution) act" in lower:
        base = (
            "The Air (Prevention and Control of Pollution) Act, 1981 provides the legal framework "
            "for preventing and controlling air pollution in India. It creates Central and State "
            "Pollution Control Boards, empowers them to set emission standards, issue consents to "
            "industries, and take enforcement actions when norms are violated."
        )
        final = maybe_enhance_with_llm(text, base, [])
        return QueryResponse(answer=final, context=[])

    # 7) No deterministic pattern matched → return empty marker; caller will use LLM or fallback
    return QueryResponse(answer="", context=[])


# ------------------------------------------------------------
# Main /query endpoint
# ------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
def query_endpoint(body: QueryRequest):
    """
    Main query endpoint.

    Modes:
    - If body.query starts with 'Query SQL:' or 'SQL:', execute that SQL directly.
    - Else, try deterministic NL patterns (SQL-based).
    - If patterns don't handle it, fall back to a general LLM answer (if enabled).
    """
    q = body.query.strip()
    logger.info("Incoming query: %s", q)

    try:
        lowered = q.lower()

        # 1) Raw SQL mode
        if lowered.startswith("query sql:"):
            sql = q[len("query sql:"):].strip()
            return safe_sql_answer(sql)

        if lowered.startswith("sql:"):
            sql = q[len("sql:"):].strip()
            return safe_sql_answer(sql)

        # 2) Pattern-based NL mode
        pattern_resp = handle_nl_with_patterns(q)
        if pattern_resp.answer != "":
            return pattern_resp

        # 3) General LLM fallback for other questions
        llm_answer = llm_free_answer(q)
        return QueryResponse(answer=llm_answer, context=[])

    except Exception as e:
        # LAST RESORT: never crash backend
        logger.exception("Unhandled error in /query")
        return QueryResponse(
            answer=f"Internal error in backend: {e}",
            context=[],
        )


# ------------------------------------------------------------
# Uvicorn entrypoint
# ------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "agent_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


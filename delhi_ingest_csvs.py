#!/usr/bin/env python3
"""
Ingest Delhi monthly rainfall from table delhi_weather_raw
into the unified `weather` table.

Source table schema (already loaded from .sql):

    CREATE TABLE IF NOT EXISTS delhi_weather_raw (
        Year  INT,
        Jan   DECIMAL(10, 2),
        Feb   DECIMAL(10, 2),
        Mar   DECIMAL(10, 2),
        April DECIMAL(10, 2),
        May   DECIMAL(10, 2),
        June  DECIMAL(10, 2),
        July  DECIMAL(10, 2),
        Aug   DECIMAL(10, 2),
        Sept  DECIMAL(10, 2),
        Oct   DECIMAL(10, 2),
        Nov   DECIMAL(10, 2),
        Dec   DECIMAL(10, 2),
        Total DECIMAL(10, 2)
    );

Target table (as in db_init.py):

    weather(
        id SERIAL PRIMARY KEY,
        city TEXT NOT NULL,
        ts   TIMESTAMPTZ NOT NULL,
        temp REAL,
        humidity REAL,
        wind_speed REAL,
        wind_dir REAL,
        rainfall REAL,
        pressure REAL
    )
"""

import os
from datetime import datetime

import psycopg2


def get_conn():
    """
    Connect to Postgres using env vars if present, otherwise:
        POSTGRES_DB=airgpt
        POSTGRES_USER=airgpt
        POSTGRES_PASSWORD=airgpt
        POSTGRES_HOST=localhost
        POSTGRES_PORT=5432
    """
    dbname = os.getenv("POSTGRES_DB", "airgpt")
    user = os.getenv("POSTGRES_USER", "airgpt")
    password = os.getenv("POSTGRES_PASSWORD", "airgpt")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5432"))

    return psycopg2.connect(
        dbname=dbname,
        user=user,
        password=password,
        host=host,
        port=port,
    )


# Map SQL column name -> (month_number)
MONTH_COLS = [
    ("Jan", 1),
    ("Feb", 2),
    ("Mar", 3),
    ("April", 4),
    ("May", 5),
    ("June", 6),
    ("July", 7),
    ("Aug", 8),
    ("Sept", 9),
    ("Oct", 10),
    ("Nov", 11),
    ("Dec", 12),
]


def ingest_from_delhi_weather_raw():
    conn = get_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                # make sure source table exists
                cur.execute("""
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_name = 'delhi_weather_raw'
                    LIMIT 1;
                """)
                if cur.fetchone() is None:
                    print("Table delhi_weather_raw does not exist. Did you import the .sql file?")
                    return

                print("Fetching rows from delhi_weather_raw ...")
                cur.execute("""
                    SELECT
                        Year,
                        Jan, Feb, Mar, April, May, June,
                        July, Aug, Sept, Oct, Nov, Dec
                    FROM delhi_weather_raw
                    ORDER BY Year;
                """)

                rows = cur.fetchall()
                if not rows:
                    print("No rows found in delhi_weather_raw.")
                    return

                inserted = 0

                for row in rows:
                    year = int(row[0])
                    # row[1]..row[12] are monthly rainfall values
                    for idx, (col_name, month_num) in enumerate(MONTH_COLS, start=1):
                        val = row[idx]  # this is already numeric/None from Postgres
                        if val is None:
                            continue

                        # create a timestamp at the first day of that month
                        ts = datetime(year, month_num, 1)

                        # Insert into weather table; other fields left NULL
                        cur.execute(
                            """
                            INSERT INTO weather
                                (city, ts, temp, humidity, wind_speed, wind_dir, rainfall, pressure)
                            VALUES
                                (%s,   %s,  NULL, NULL,     NULL,       NULL,     %s,       NULL)
                            """,
                            (
                                "Delhi",
                                ts,
                                float(val),  # rainfall in mm
                            ),
                        )
                        inserted += 1

                print(f"Inserted {inserted} monthly Delhi rainfall rows into weather.")
    finally:
        conn.close()


def main():
    ingest_from_delhi_weather_raw()
    print("Delhi weather_raw ingest complete.")


if __name__ == "__main__":
    main()

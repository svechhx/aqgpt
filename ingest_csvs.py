# ingest_csvs.py
import os
import csv
import psycopg2
from psycopg2.extras import execute_values

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "airgpt")
DB_USER = os.getenv("DB_USER", "airgpt")
DB_PASS = os.getenv("DB_PASS", "airgpt")

def connect():
    return psycopg2.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=DB_PASS)

def ingest_weather(csv_path="dataset/weather.csv"):
    if not os.path.exists(csv_path):
        print(f"{csv_path} not found - skipping weather ingest.")
        return
    conn = connect()
    cur = conn.cursor()
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            # adapt fields if your CSV differs
            city = r.get("city") or r.get("City") or r.get("location") or ""
            date = r.get("date") or r.get("Date") or ""
            temperature = r.get("temperature") or r.get("temp") or None
            humidity = r.get("humidity") or None
            wind_speed = r.get("wind_speed") or r.get("wind") or None
            condition = r.get("condition") or r.get("weather") or ""
            rows.append((city, date or None, temperature or None, humidity or None, wind_speed or None, condition))
    if rows:
        execute_values(cur,
            "INSERT INTO weather (city, date, temperature, humidity, wind_speed, condition) VALUES %s",
            rows)
        conn.commit()
        print(f"Inserted {len(rows)} weather rows.")
    cur.close()
    conn.close()

def ingest_air_quality(csv_path="dataset/air_quality.csv"):
    if not os.path.exists(csv_path):
        print(f"{csv_path} not found - skipping air_quality ingest.")
        return
    conn = connect()
    cur = conn.cursor()
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            city = r.get("city") or r.get("City") or r.get("location") or ""
            date = r.get("date") or r.get("Date") or ""
            pm25 = r.get("pm25") or r.get("PM2.5") or None
            pm10 = r.get("pm10") or r.get("PM10") or None
            no2 = r.get("no2") or None
            so2 = r.get("so2") or None
            rows.append((city, date or None, pm25 or None, pm10 or None, no2 or None, so2 or None))
    if rows:
        execute_values(cur,
            "INSERT INTO air_quality (city, date, pm25, pm10, no2, so2) VALUES %s",
            rows)
        conn.commit()
        print(f"Inserted {len(rows)} air_quality rows.")
    cur.close()
    conn.close()

if __name__ == "__main__":
    ingest_weather()
    ingest_air_quality()
    print("Ingest complete.")

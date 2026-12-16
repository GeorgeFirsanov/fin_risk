"""Измеряет задержку и пропускную способность точки входа на синтетических срезах."""

import argparse
import csv
import math
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen


def send_request(url: str, payload: bytes) -> float | None:
    """Возвращает длительность успешного HTTP-запроса в мс или пропуск при ошибке."""
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    started_at = perf_counter()
    try:
        with urlopen(request, timeout=5) as response:
            response.read()
            return (perf_counter() - started_at) * 1_000
    except (OSError, HTTPException):
        return None


def run_scenario(url: str, payload: bytes, concurrency: int, requests: int) -> dict:
    """Выполняет заданное число запросов и возвращает строку измерений."""
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        started_at = perf_counter()
        futures = [executor.submit(send_request, url, payload) for _ in range(requests)]
        durations = [future.result() for future in futures]
        elapsed = perf_counter() - started_at
    successful = sorted(duration for duration in durations if duration is not None)
    results = {
        "concurrency": concurrency,
        "requests": requests,
        "errors": requests - len(successful),
        "rps": round(len(successful) / elapsed, 2),
    }
    for percentile in (50, 95, 99):
        rank = math.ceil(percentile / 100 * len(successful))
        results[f"p{percentile}_ms"] = round(successful[rank - 1], 2) if rank else None
    return results


def main() -> None:
    """Читает демонстрационный запрос и сохраняет результаты сценариев в CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/predict", help="Адрес API.")
    parser.add_argument(
        "--request",
        type=Path,
        default=Path(__file__).with_name("request.json"),
        help="Файл с примером запроса для выбранной модели.",
    )
    parser.add_argument("--requests", type=int, default=600, help="Запросов на сценарий.")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 16])
    parser.add_argument("--output", type=Path, required=True, help="Путь к CSV с результатами.")
    args = parser.parse_args()
    if min(args.concurrency) < 1 or args.requests < max(args.concurrency):
        parser.error("Число запросов должно быть не меньше положительного числа клиентов.")
    payload = args.request.read_bytes()
    for _ in range(20):
        if send_request(args.url, payload) is None:
            parser.exit(1, "Не удалось выполнить запрос при прогреве сервиса.\n")
    results = [
        run_scenario(args.url, payload, concurrency, args.requests)
        for concurrency in args.concurrency
    ]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()

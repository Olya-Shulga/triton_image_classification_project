"""
Простой нагрузочный тест API.
Запуск:
    python load_test.py examples/test.jpg
"""
import sys
import time
import requests

API_URL = "http://localhost:8080/predict"
N_REQUESTS = 10

def main():
    if len(sys.argv) < 2:
        print("Укажите путь к изображению:")
        print("python load_test.py examples/test.jpg")
        return

    image_path = sys.argv[1]
    times = []

    for i in range(N_REQUESTS):
        start = time.time()
        with open(image_path, "rb") as f:
            files = {"file": (image_path, f, "image/jpeg")}
            response = requests.post(API_URL, files=files)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"{i+1}/{N_REQUESTS}: status={response.status_code}, time={elapsed:.3f}s")

    print(f"\nСреднее время ответа: {sum(times) / len(times):.3f}s")

if __name__ == "__main__":
    main()

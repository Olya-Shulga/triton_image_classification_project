"""
Тестовый клиент для FastAPI-сервиса.

Запуск:
    python test_client.py examples/test.jpg
"""
import sys
import requests

API_URL = "http://localhost:8080/predict"

def main():
    if len(sys.argv) < 2:
        print("Укажите путь к изображению:")
        print("python test_client.py examples/test.jpg")
        return

    image_path = sys.argv[1]

    with open(image_path, "rb") as f:
        files = {"file": (image_path, f, "image/jpeg")}
        response = requests.post(API_URL, files=files)

    print("Status:", response.status_code)
    print(response.json())

if __name__ == "__main__":
    main()

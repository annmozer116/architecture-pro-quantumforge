FROM python:3.11-slim

WORKDIR /app

# Копируем requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код
COPY . .

# Создаем пользователя
# RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
# USER appuser

# Точка входа
CMD ["python", "scripts/run_scheduler.py"]
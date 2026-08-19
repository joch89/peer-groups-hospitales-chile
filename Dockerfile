FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/

# Reproduce el modelo, verifica contra los resultados publicados y dibuja las figuras.
CMD ["sh", "-c", "python src/peer_groups.py && python src/validar.py && python src/figuras.py"]

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATABASE_PATH=/data/pay_in_4.db
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ml ./ml
# Train inside the image so the model always matches the installed scikit-learn.
RUN python -m ml.train && mkdir -p /data && useradd --create-home appuser && chown appuser /data

USER appuser
ENV PORT=8000
EXPOSE 8000
# Hosts such as Render, Railway and Fly.io set $PORT; locally it defaults to 8000.
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]

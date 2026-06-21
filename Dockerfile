# 1. Start with a lean, stable Python 3.10 OS
FROM python:3.11-slim

# 2. Set our working directory inside the container
WORKDIR /app

# 3. Install hidden C++ system dependencies required by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy your requirements and install strictly without caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your code and the AI model into the container
COPY . .

# 6. Start the FastAPI server dynamically on whatever port the cloud provides
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
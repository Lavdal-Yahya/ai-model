# MayanConnect AI Service

Document analysis service using local LLM (Llama 3.2) for automatic summarization and key information extraction.

---

## 🚀 Quick Start

### Prerequisites
- Docker and Docker Compose installed
- Ollama running at `10.17.10.255:11434` with model `llama3.2:3b`

### Start the Service

```bash
# Build and start
docker-compose up -d ai-service

# View logs
docker-compose logs -f ai-service
```

### Test the Service

```bash
# Health check
curl http://localhost:8000/health

# Analyze a document
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Votre texte de document ici...",
    "language": "fr"
  }'
```

---

## 📡 API Endpoints

### Health Check
```
GET http://localhost:8000/health
```

### Analyze Document
```
POST http://localhost:8000/api/analyze

Request:
{
  "text": "document content here",
  "language": "fr"  // or "en"
}

Response:
{
  "summary": "Document summary...",
  "keywords": ["keyword1", "keyword2", ...],
  "key_points": ["point 1", "point 2", ...],
  "processing_time": 3.2,
  "model_used": "llama3.2:3b"
}
```

### API Documentation
Interactive docs available at: `http://localhost:8000/docs`

---

## 🔗 Integration from Other Services

### From Docker Containers
```javascript
// Use service name, not localhost
const response = await fetch('http://ai-service:8000/api/analyze', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ text: documentText, language: 'fr' })
});
```

### From Host Machine
```javascript
// Use localhost
const response = await fetch('http://localhost:8000/api/analyze', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ text: documentText, language: 'fr' })
});
```

---

## 🛠️ Configuration

Service is configured via environment variables in `docker-compose.yml`:

```yaml
environment:
  - OLLAMA_HOST=10.17.10.255:11434  # Ollama server
  - MODEL_NAME=llama3.2:3b           # AI model
  - MAX_TOKENS=500                   # Response length
```

---

## 📊 Performance

- **Response Time:** 2-5 seconds per document
- **Max Document Size:** 15,000 characters
- **Languages Supported:** French (fr), English (en)
- **Concurrent Requests:** 5-10 depending on hardware

---

## 🐛 Troubleshooting

### Service won't start
```bash
# Check logs
docker-compose logs ai-service

# Common issue: Ollama not reachable
curl http://10.17.10.255:11434/api/tags
```

### Slow responses
```bash
# Use smaller model or reduce tokens
# Edit docker-compose.yml:
MODEL_NAME=llama3.2:1b
MAX_TOKENS=300
```

### Connection refused
```bash
# Verify service is running
docker-compose ps

# Check if port 8000 is accessible
curl http://localhost:8000/health
```

---

## 📝 Files Structure

```
AI SERVICE/
├── main.py              # FastAPI application
├── Dockerfile           # Container definition
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

---

## ✅ System Requirements

- **RAM:** 2GB minimum for AI service
- **Disk:** 100MB for service (models stored on Ollama server)
- **Network:** Access to 10.17.10.255:11434

---

## 🎯 Features

✅ Automatic document summarization  
✅ Keyword extraction (5-10 keywords)  
✅ Key points identification (3-5 points)  
✅ Privacy-first (all processing local)  
✅ Support for OCR text  
✅ French and English languages  

---

## 📞 Support

- **API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **View Logs:** `docker-compose logs -f ai-service`

---

**Port:** 8000 | **Network:** mayan-network | **Status:** Production Ready 🚀

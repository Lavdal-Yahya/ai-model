from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import httpx
import os
import re
from datetime import datetime

app = FastAPI(title="MayanConnect AI Service", version="1.0.0")

# Enable CORS for client communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "500"))

# Request/Response Models
class DocumentAnalysisRequest(BaseModel):
    text: str
    document_id: Optional[str] = None
    language: Optional[str] = "fr"  # French by default
    
class DocumentAnalysisResponse(BaseModel):
    summary: str
    keywords: List[str]
    key_points: List[str]
    document_id: Optional[str] = None
    processing_time: float
    model_used: str

class HealthResponse(BaseModel):
    status: str
    model: str
    ollama_host: str
    timestamp: str

# Helper Functions
def clean_ocr_text(text: str) -> str:
    """
    Clean OCR text by removing excessive whitespace and normalizing
    """
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove multiple newlines
    text = re.sub(r'\n+', '\n', text)
    # Strip whitespace
    text = text.strip()
    return text

def truncate_long_text(text: str, max_chars: int = 15000) -> str:
    """
    Truncate very long documents to prevent timeout
    """
    if len(text) > max_chars:
        return text[:max_chars] + "\n[Document tronqué pour l'analyse]"
    return text

def create_analysis_prompt(text: str, language: str) -> str:
    """
    Create the prompt for the LLM based on language
    """
    if language == "fr":
        prompt = f"""Tu es un assistant d'analyse de documents. Analyse le document suivant et fournis:

1. Un résumé concis (2-3 phrases maximum)
2. Les mots-clés principaux (5-10 mots)
3. Les points clés importants (3-5 points)

Document:
{text}

Réponds UNIQUEMENT au format suivant:
RÉSUMÉ: [ton résumé ici]
MOTS-CLÉS: [mot1, mot2, mot3, ...]
POINTS CLÉS:
- [point 1]
- [point 2]
- [point 3]"""
    else:
        prompt = f"""You are a document analysis assistant. Analyze the following document and provide:

1. A concise summary (2-3 sentences maximum)
2. Main keywords (5-10 words)
3. Important key points (3-5 points)

Document:
{text}

Respond ONLY in the following format:
SUMMARY: [your summary here]
KEYWORDS: [word1, word2, word3, ...]
KEY POINTS:
- [point 1]
- [point 2]
- [point 3]"""
    
    return prompt

def parse_llm_response(response: str, language: str) -> dict:
    """
    Parse the LLM response into structured data
    """
    result = {
        "summary": "",
        "keywords": [],
        "key_points": []
    }
    
    try:
        # Extract summary
        if language == "fr":
            summary_match = re.search(r'RÉSUMÉ:\s*(.+?)(?=MOTS-CLÉS:|$)', response, re.DOTALL | re.IGNORECASE)
        else:
            summary_match = re.search(r'SUMMARY:\s*(.+?)(?=KEYWORDS:|$)', response, re.DOTALL | re.IGNORECASE)
        
        if summary_match:
            result["summary"] = summary_match.group(1).strip()
        
        # Extract keywords
        if language == "fr":
            keywords_match = re.search(r'MOTS-CLÉS:\s*(.+?)(?=POINTS CLÉS:|$)', response, re.DOTALL | re.IGNORECASE)
        else:
            keywords_match = re.search(r'KEYWORDS:\s*(.+?)(?=KEY POINTS:|$)', response, re.DOTALL | re.IGNORECASE)
        
        if keywords_match:
            keywords_text = keywords_match.group(1).strip()
            # Split by comma and clean
            keywords = [k.strip() for k in keywords_text.split(',')]
            result["keywords"] = [k for k in keywords if k and len(k) > 2][:10]
        
        # Extract key points
        if language == "fr":
            points_match = re.search(r'POINTS CLÉS:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE)
        else:
            points_match = re.search(r'KEY POINTS:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE)
        
        if points_match:
            points_text = points_match.group(1).strip()
            # Extract bullet points
            points = re.findall(r'[-•]\s*(.+?)(?=\n[-•]|\n\n|$)', points_text, re.DOTALL)
            result["key_points"] = [p.strip() for p in points if p.strip()]
        
    except Exception as e:
        print(f"Error parsing LLM response: {e}")
    
    return result

async def call_ollama(prompt: str) -> str:
    """
    Call the Ollama API to generate analysis
    """
    url = f"http://{OLLAMA_HOST}/api/generate"
    
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,  # Lower for more consistent output
            "top_p": 0.9,
            "max_tokens": MAX_TOKENS
        }
    }
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="AI model timeout - document might be too long")
    except httpx.HTTPError as e:
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI processing error: {str(e)}")

# API Endpoints
@app.get("/", response_model=HealthResponse)
async def root():
    """
    Health check endpoint
    """
    return HealthResponse(
        status="healthy",
        model=MODEL_NAME,
        ollama_host=OLLAMA_HOST,
        timestamp=datetime.now().isoformat()
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Detailed health check
    """
    try:
        # Test Ollama connection
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"http://{OLLAMA_HOST}/api/tags")
            response.raise_for_status()
        
        return HealthResponse(
            status="healthy",
            model=MODEL_NAME,
            ollama_host=OLLAMA_HOST,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {str(e)}")

@app.post("/api/analyze", response_model=DocumentAnalysisResponse)
async def analyze_document(request: DocumentAnalysisRequest):
    """
    Main endpoint: Analyze a document and return summary, keywords, and key points
    
    This is the endpoint that the client application will call with document text.
    """
    start_time = datetime.now()
    
    # Validate input
    if not request.text or len(request.text.strip()) < 50:
        raise HTTPException(
            status_code=400, 
            detail="Document text is too short (minimum 50 characters required)"
        )
    
    # Clean and prepare text
    cleaned_text = clean_ocr_text(request.text)
    processed_text = truncate_long_text(cleaned_text)
    
    # Create prompt
    prompt = create_analysis_prompt(processed_text, request.language)
    
    # Call LLM
    llm_response = await call_ollama(prompt)
    
    # Parse response
    parsed_result = parse_llm_response(llm_response, request.language)
    
    # Calculate processing time
    processing_time = (datetime.now() - start_time).total_seconds()
    
    # Validate results
    if not parsed_result["summary"]:
        parsed_result["summary"] = "Unable to generate summary - check document format"
    if not parsed_result["keywords"]:
        parsed_result["keywords"] = ["document", "analysis", "unavailable"]
    if not parsed_result["key_points"]:
        parsed_result["key_points"] = ["Analysis incomplete - please try again"]
    
    return DocumentAnalysisResponse(
        summary=parsed_result["summary"],
        keywords=parsed_result["keywords"],
        key_points=parsed_result["key_points"],
        document_id=request.document_id,
        processing_time=round(processing_time, 2),
        model_used=MODEL_NAME
    )

@app.post("/api/test")
async def test_analysis():
    """
    Test endpoint with sample data
    """
    sample_text = """
    Contrat de location
    
    Entre les soussignés:
    Le bailleur, Monsieur Jean Dupont, propriétaire
    Et le locataire, Madame Marie Martin
    
    Il est convenu ce qui suit:
    - Durée du bail: 3 ans à compter du 1er janvier 2024
    - Montant du loyer: 800 euros par mois
    - Charges mensuelles: 50 euros
    - Dépôt de garantie: 1600 euros
    
    Le locataire s'engage à maintenir les lieux en bon état.
    Le bailleur s'engage à effectuer les réparations nécessaires.
    """
    
    request = DocumentAnalysisRequest(text=sample_text, language="fr")
    return await analyze_document(request)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
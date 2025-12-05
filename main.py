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
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "10.17.10.255:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:3b")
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
        prompt = f"""Analyse ce document et fournis une réponse structurée.

IMPORTANT: Suis EXACTEMENT ce format:

RÉSUMÉ:
[Écris un résumé de 2-3 phrases du document]

MOTS-CLÉS:
[Liste 5-7 mots-clés séparés par des virgules]

POINTS CLÉS:
- [Premier point important]
- [Deuxième point important]
- [Troisième point important]

Document à analyser:
{text}

Réponds maintenant en suivant le format ci-dessus:"""
    else:
        prompt = f"""Analyze this document and provide a structured response.

IMPORTANT: Follow this EXACT format:

SUMMARY:
[Write a 2-3 sentence summary of the document]

KEYWORDS:
[List 5-7 keywords separated by commas]

KEY POINTS:
- [First important point]
- [Second important point]
- [Third important point]

Document to analyze:
{text}

Now respond following the format above:"""
    
    return prompt

def parse_llm_response(response: str, language: str) -> dict:
    """
    Parse the LLM response into structured data with improved flexibility
    """
    result = {
        "summary": "",
        "keywords": [],
        "key_points": []
    }
    
    try:
        # Log the raw response for debugging
        print(f"Raw LLM Response (first 500 chars): {response[:500]}")
        
        # More flexible patterns that handle various formats
        if language == "fr":
            # Try multiple variations of headers
            summary_patterns = [
                r'RÉSUMÉ:\s*(.+?)(?=MOTS[-\s]CLÉS|KEYWORDS|$)',
                r'Résumé:\s*(.+?)(?=MOTS[-\s]CLÉS|KEYWORDS|$)',
                r'résumé:\s*(.+?)(?=MOTS[-\s]CLÉS|KEYWORDS|$)',
                r'\*\*RÉSUMÉ\*\*:\s*(.+?)(?=\*\*MOTS|MOTS|$)',
            ]
            keywords_patterns = [
                r'MOTS[-\s]CLÉS:\s*(.+?)(?=POINTS[-\s]CLÉS|KEY POINTS|$)',
                r'Mots[-\s]clés:\s*(.+?)(?=POINTS[-\s]CLÉS|KEY POINTS|$)',
                r'KEYWORDS:\s*(.+?)(?=POINTS[-\s]CLÉS|KEY POINTS|$)',
                r'\*\*MOTS[-\s]CLÉS\*\*:\s*(.+?)(?=\*\*POINTS|POINTS|$)',
            ]
            points_patterns = [
                r'POINTS[-\s]CLÉS:\s*(.+)$',
                r'Points[-\s]clés:\s*(.+)$',
                r'KEY POINTS:\s*(.+)$',
                r'\*\*POINTS[-\s]CLÉS\*\*:\s*(.+)$',
            ]
        else:
            summary_patterns = [
                r'SUMMARY:\s*(.+?)(?=KEYWORDS|$)',
                r'Summary:\s*(.+?)(?=KEYWORDS|$)',
                r'\*\*SUMMARY\*\*:\s*(.+?)(?=\*\*KEYWORDS|KEYWORDS|$)',
            ]
            keywords_patterns = [
                r'KEYWORDS:\s*(.+?)(?=KEY POINTS|$)',
                r'Keywords:\s*(.+?)(?=KEY POINTS|$)',
                r'\*\*KEYWORDS\*\*:\s*(.+?)(?=\*\*KEY POINTS|KEY POINTS|$)',
            ]
            points_patterns = [
                r'KEY POINTS:\s*(.+)$',
                r'Key Points:\s*(.+)$',
                r'\*\*KEY POINTS\*\*:\s*(.+)$',
            ]
        
        # Try to extract summary
        for pattern in summary_patterns:
            summary_match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if summary_match:
                summary = summary_match.group(1).strip()
                # Clean up markdown and extra whitespace
                summary = re.sub(r'\*\*', '', summary)
                summary = re.sub(r'\n+', ' ', summary)
                summary = summary.strip()
                if len(summary) > 20:  # Only accept if meaningful
                    result["summary"] = summary
                    break
        
        # Try to extract keywords
        for pattern in keywords_patterns:
            keywords_match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if keywords_match:
                keywords_text = keywords_match.group(1).strip()
                # Clean up markdown
                keywords_text = re.sub(r'\*\*', '', keywords_text)
                # Remove line breaks
                keywords_text = re.sub(r'\n+', ' ', keywords_text)
                # Split by comma or semicolon
                keywords = re.split(r'[,;]\s*', keywords_text)
                # Clean and filter
                keywords = [k.strip() for k in keywords if k.strip()]
                keywords = [k for k in keywords if len(k) > 2 and len(k) < 30][:10]
                if keywords:
                    result["keywords"] = keywords
                    break
        
        # Try to extract key points
        for pattern in points_patterns:
            points_match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if points_match:
                points_text = points_match.group(1).strip()
                # Clean up markdown
                points_text = re.sub(r'\*\*', '', points_text)
                # Try multiple bullet point formats
                points = re.findall(r'(?:^|\n)[\s]*[-•\*\d]+[\.\):\s]+(.+?)(?=\n[\s]*[-•\*\d]+|\n\n|$)', 
                                   points_text, re.MULTILINE)
                if not points:
                    # Try numbered format
                    points = re.findall(r'\d+\.\s*(.+?)(?=\n\d+\.|\n\n|$)', points_text, re.DOTALL)
                
                # Clean points
                points = [p.strip() for p in points if p.strip()]
                points = [p for p in points if len(p) > 10]  # Filter too short
                if points:
                    result["key_points"] = points[:5]  # Max 5 points
                    break
        
        # If nothing was extracted, try a simpler approach
        if not result["summary"] and not result["keywords"] and not result["key_points"]:
            # Split by double newlines and try to extract anything useful
            sections = response.split('\n\n')
            if len(sections) >= 3:
                # First section might be summary
                result["summary"] = sections[0].strip()[:500]
                # Try to extract anything that looks like keywords
                for section in sections[1:]:
                    words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', section)
                    if len(words) > 3:
                        result["keywords"] = words[:10]
                        break
        
    except Exception as e:
        print(f"Error parsing LLM response: {e}")
        import traceback
        traceback.print_exc()
    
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
            "temperature": 0.3,
            "top_p": 0.9,
            "num_predict": MAX_TOKENS  # Ollama uses num_predict, not max_tokens
        }
    }
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # First, verify Ollama is available
            try:
                tags_response = await client.get(f"http://{OLLAMA_HOST}/api/tags", timeout=5.0)
                tags_response.raise_for_status()
            except Exception as e:
                raise HTTPException(
                    status_code=503, 
                    detail=f"Ollama service not available. Please ensure Ollama is running and the model is loaded. Error: {str(e)}"
                )
            
            # Make the generation request
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="AI model timeout - document might be too long")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=503, 
                detail=f"Model '{MODEL_NAME}' not found. Please run: docker exec ollama ollama pull {MODEL_NAME}"
            )
        raise HTTPException(status_code=503, detail=f"AI service error: {str(e)}")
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
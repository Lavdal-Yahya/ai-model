#!/usr/bin/env python3
"""
Test script for the AI Service
Run this after docker-compose up to verify everything works
"""

import requests
import json
import time

AI_SERVICE_URL = "http://localhost:8000"

# Sample documents for testing
SAMPLE_DOCUMENTS = {
    "contract": """
    Contrat de Vente
    
    Entre les soussignés:
    Le vendeur: Société TechCorp, SARL au capital de 50000 euros
    L'acheteur: Monsieur Pierre Dubois, entrepreneur
    
    Article 1 - Objet du contrat
    Le vendeur s'engage à céder à l'acheteur un ensemble de matériel informatique
    comprenant 10 ordinateurs portables et 5 imprimantes professionnelles.
    
    Article 2 - Prix
    Le prix total de la vente s'élève à quinze mille euros (15000 €) TTC.
    Paiement en trois échéances:
    - 5000 € à la signature
    - 5000 € à 30 jours
    - 5000 € à 60 jours
    
    Article 3 - Garantie
    Le matériel est garanti 2 ans pièces et main d'œuvre.
    
    Article 4 - Livraison
    La livraison interviendra dans un délai de 15 jours ouvrés après signature.
    
    Fait à Paris, le 15 novembre 2024
    """,
    
    "report": """
    Rapport d'Activité Annuel 2024
    
    1. Résumé Exécutif
    L'année 2024 a été marquée par une croissance significative de notre entreprise.
    Le chiffre d'affaires a augmenté de 35% par rapport à 2023, atteignant 2.5 millions d'euros.
    
    2. Réalisations Principales
    - Lancement de 3 nouveaux produits innovants
    - Expansion sur le marché européen avec ouverture de 2 bureaux
    - Recrutement de 25 nouveaux collaborateurs qualifiés
    - Certification ISO 9001 obtenue en juin
    
    3. Défis Rencontrés
    - Tensions sur la chaîne d'approvisionnement
    - Concurrence accrue dans le secteur
    - Adaptation aux nouvelles réglementations environnementales
    
    4. Perspectives 2025
    Nous visons une croissance de 40% avec un investissement majeur en R&D.
    Priorités: digitalisation, développement durable, satisfaction client.
    
    5. Indicateurs Financiers
    - CA: 2.5M€ (+35%)
    - Résultat net: 450K€
    - EBITDA: 18%
    - Effectif: 85 personnes
    """
}

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def test_health_check():
    """Test the health endpoint"""
    print_section("Testing Health Check")
    try:
        response = requests.get(f"{AI_SERVICE_URL}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✓ Service is healthy")
            print(f"  Model: {data['model']}")
            print(f"  Ollama Host: {data['ollama_host']}")
            print(f"  Timestamp: {data['timestamp']}")
            return True
        else:
            print(f"✗ Health check failed with status {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error connecting to service: {e}")
        return False

def test_document_analysis(doc_name, doc_text):
    """Test document analysis"""
    print_section(f"Analyzing: {doc_name.upper()}")
    
    payload = {
        "text": doc_text,
        "document_id": f"test_{doc_name}",
        "language": "fr"
    }
    
    try:
        print(f"Sending {len(doc_text)} characters to AI service...")
        start_time = time.time()
        
        response = requests.post(
            f"{AI_SERVICE_URL}/api/analyze",
            json=payload,
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            
            print(f"✓ Analysis completed in {elapsed_time:.2f}s")
            print(f"  (Server processing time: {data['processing_time']}s)")
            print(f"  Model used: {data['model_used']}")
            
            print("\n📝 RÉSUMÉ:")
            print(f"  {data['summary']}")
            
            print("\n🔑 MOTS-CLÉS:")
            for keyword in data['keywords']:
                print(f"  • {keyword}")
            
            print("\n📌 POINTS CLÉS:")
            for i, point in enumerate(data['key_points'], 1):
                print(f"  {i}. {point}")
            
            return True
        else:
            print(f"✗ Analysis failed with status {response.status_code}")
            print(f"  Error: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("✗ Request timed out (document might be too long)")
        return False
    except Exception as e:
        print(f"✗ Error during analysis: {e}")
        return False

def test_error_handling():
    """Test error handling with invalid input"""
    print_section("Testing Error Handling")
    
    # Test with too short text
    print("\nTest 1: Text too short")
    payload = {"text": "Short", "language": "fr"}
    response = requests.post(f"{AI_SERVICE_URL}/api/analyze", json=payload)
    
    if response.status_code == 400:
        print("✓ Correctly rejected short text")
    else:
        print(f"✗ Expected 400, got {response.status_code}")
    
    # Test with empty text
    print("\nTest 2: Empty text")
    payload = {"text": "", "language": "fr"}
    response = requests.post(f"{AI_SERVICE_URL}/api/analyze", json=payload)
    
    if response.status_code == 400:
        print("✓ Correctly rejected empty text")
    else:
        print(f"✗ Expected 400, got {response.status_code}")

def main():
    """Main test function"""
    print("\n" + "="*60)
    print("  MayanConnect AI Service - Test Suite")
    print("="*60)
    print(f"\nTarget: {AI_SERVICE_URL}")
    print("Waiting for service to be ready...")
    
    # Wait for service to be ready
    max_retries = 10
    for i in range(max_retries):
        try:
            response = requests.get(f"{AI_SERVICE_URL}/", timeout=5)
            if response.status_code == 200:
                break
        except:
            pass
        
        if i < max_retries - 1:
            print(f"  Retry {i+1}/{max_retries}...")
            time.sleep(3)
        else:
            print("\n✗ Service is not responding. Make sure docker-compose is running.")
            print("  Run: docker-compose up -d")
            return
    
    # Run tests
    results = []
    
    # Health check
    results.append(("Health Check", test_health_check()))
    
    # Document analysis tests
    for doc_name, doc_text in SAMPLE_DOCUMENTS.items():
        results.append((f"Analysis: {doc_name}", test_document_analysis(doc_name, doc_text)))
    
    # Error handling
    test_error_handling()
    
    # Summary
    print_section("Test Summary")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\nTests passed: {passed}/{total}")
    
    for test_name, result in results:
        status = "✓" if result else "✗"
        print(f"  {status} {test_name}")
    
    if passed == total:
        print("\n🎉 All tests passed! AI service is working correctly.")
    else:
        print("\n⚠️  Some tests failed. Check the logs above.")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
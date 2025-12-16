#!/usr/bin/env python3
"""
API Key Validator for Gemini
Simple script to validate a hardcoded API key by running a test query.
"""

import asyncio
import os
from google import genai
from google.genai import types

# --- CONFIGURATION ---
# Replace this with the API key you want to test
API_KEY = "" 
MODEL_ID = "gemini-2.0-flash-lite"

async def validate_key():
    print(f"🔑 Validating API Key: {API_KEY[:4]}...{API_KEY[-4:]}")
    print(f"🤖 Model: {MODEL_ID}")
    print("-" * 40)

    try:
        client = genai.Client(api_key=API_KEY)
        
        print("📡 Sending test query: 'Hello, are you working?'...")
        
        response = await client.aio.models.generate_content(
            model=MODEL_ID,
            contents="Hello, are you working?"
        )
        
        if response.text:
            print(f"\n✅ SUCCESS! API Key is valid.")
            print(f"📝 Response: {response.text.strip()}")
        else:
            print(f"\n⚠️  WARNING: Request succeeded but returned no text.")
            
    except Exception as e:
        print(f"\n❌ FAILED: {e}")

if __name__ == "__main__":
    if API_KEY == "YOUR_API_KEY_HERE":
        print("❌ Please replace 'YOUR_API_KEY_HERE' with a valid API key in the script.")
    else:
        asyncio.run(validate_key())

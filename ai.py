from google import genai
import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

client = genai.Client(api_key=API_KEY)
app = FastAPI(title="Gemini 2.0 Flash API")


class PromptRequest(BaseModel):
    prompt: str
    debug: bool = False


@app.get("/")
def root():
    return {"message": "Gemini 2.0 Flash API - POST /generate with {prompt: 'your text', debug: false}"}


@app.post("/generate")
def generate_content(request: PromptRequest):
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=request.prompt
        )
        
        text_response = response.text if hasattr(response, 'text') else str(response)
        
        if request.debug:
            return {
                "response": text_response,
                "raw_payload": {
                    "candidates": [{"content": str(candidate)} for candidate in response.candidates] if hasattr(response, 'candidates') else None,
                    "usage_metadata": str(response.usage_metadata) if hasattr(response, 'usage_metadata') else None
                }
            }
        
        return {"response": text_response}
    
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
import os
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

app = FastAPI(title="Sar Load Ya Aung Tutor Relay")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TutorRequest(BaseModel):
    prompt: str
    subject: str = "Mathematics"
    history: Optional[List[Dict[str, str]]] = None
    provider: str = "gemini"


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/tutor")
def tutor_endpoint(req: TutorRequest) -> Dict[str, str]:
    clean_prompt = (req.prompt or "").strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    api_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise HTTPException(
            status_code=500, detail="Server GEMINI_API_KEY is not configured."
        )

    system_instruction = (
        f"You are a friendly, sharp Grade 12 exam tutor inside the 'Sar Load Ya Aung' app. "
        f"Current subject focus: {req.subject}.\n"
        f"Always structure your reply clearly in concise Markdown:\n"
        f"1. **Quick Answer / Concept** (1–2 sentences)\n"
        f"2. **Step-by-Step Explanation or Example** (bullet points or numbered steps)\n"
        f"3. **Exam Tip** (1 short bullet to avoid a common mistake)\n"
        f"Keep the language simple and student-friendly so it reads well in a chat bubble."
    )

    lines = [system_instruction]
    for msg in (req.history or [])[-8:]:
        role = "Student" if msg.get("role") == "user" else "Tutor"
        lines.append(f"{role}: {msg.get('text', '')}")
    lines.append(f"Student: {clean_prompt}")

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="\n".join(lines),
        )
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            raise HTTPException(status_code=502, detail="Empty reply from Gemini.")
        return {"reply": reply}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream Gemini error: {exc}")
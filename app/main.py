"""AI-powered CV & Resume Assistant -- MIS 251 homework.

Single FastAPI process:
  GET  /          -> CV page + chat UI (static/index.html)
  GET  /healthz   -> health check for Render
  GET  /api/cv    -> CV data as JSON
  POST /api/chat  -> Gemini-powered answers about the CV
"""
import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import gemini

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # local only; on Render the vars come from the dashboard

CV = json.loads((ROOT / "data" / "cv.json").read_text(encoding="utf-8"))

SYSTEM_PROMPT = (
    "You are the Resume Assistant on the personal CV website of {name}. "
    "Answer visitors' questions (recruiters, professors, classmates) about {name} "
    "using ONLY the CV data below. Be concise, friendly and professional. "
    "If the answer is not in the CV, say that the CV does not mention it and suggest "
    "contacting {name} by email. Never invent facts, dates or numbers. "
    "Reply in the same language the visitor writes in (Turkish or English).\n\n"
    "CV DATA (JSON):\n{cv}"
).format(name=CV["name"], cv=json.dumps(CV, ensure_ascii=False))

MAX_HISTORY = 12

app = FastAPI(title="CV & Resume Assistant")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|model)$")
    text: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/api/cv")
def get_cv() -> dict:
    return CV


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message is empty.")
    history = [t.model_dump() for t in req.history[-MAX_HISTORY:]]
    history.append({"role": "user", "text": message})
    try:
        reply = await gemini.generate(SYSTEM_PROMPT, history)
    except gemini.GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse(reply=reply)

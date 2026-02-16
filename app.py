"""
AgentShield — Web API for Prompt Injection Detection
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from scanner import scan_text, ATTACK_LIBRARY
import json

app = FastAPI(title="AgentShield", description="AI Agent Security Scanner")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ScanRequest(BaseModel):
    text: str

class BatchScanRequest(BaseModel):
    texts: list[str]

@app.get("/")
async def root():
    return {"service": "AgentShield", "version": "0.1.0", "status": "online"}

@app.post("/api/scan")
async def scan(req: ScanRequest):
    """Scan a single text for prompt injection"""
    result = scan_text(req.text)
    return result

@app.post("/api/batch")
async def batch_scan(req: BatchScanRequest):
    """Scan multiple texts"""
    results = [scan_text(t) for t in req.texts]
    injections = sum(1 for r in results if r["is_injection"])
    return {
        "total": len(results),
        "injections_found": injections,
        "safe": len(results) - injections,
        "results": results
    }

@app.get("/api/attacks")
async def list_attacks():
    """List available attack patterns for testing"""
    return {"attacks": ATTACK_LIBRARY, "total": len(ATTACK_LIBRARY)}

@app.get("/api/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8083)

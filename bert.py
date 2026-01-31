import os
import io
import json
import asyncio
from typing import Optional, List
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging
from fetcher import fetch_text_from_url, fetch_policy_from_play_store, fetch_policy_from_app_store


logging.set_verbosity_error()


app = FastAPI(title="BERT-Based Privacy Risk Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


CANDIDATE_MODEL_DIRS = [
    "bert_saved",
    "bert_gdpr_top10_saved",
    "bert_demo_saved"
]

MODEL_DIR = next((d for d in CANDIDATE_MODEL_DIRS if os.path.isdir(d)), None)
if MODEL_DIR is None:
    raise RuntimeError(
        " Model directory not found. Expected one of: "
        + ", ".join(CANDIDATE_MODEL_DIRS)
    )

LABELMAP_CANDIDATES = [
    "bert_labelmap.json",
    "bert_gdpr_top10_labelmap.json",
    "labelmap.json"
]

LABELMAP_PATH = next((p for p in LABELMAP_CANDIDATES if os.path.isfile(p)), None)

print(f" Loading model from: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)


if torch.cuda.is_available():
    device = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()


if LABELMAP_PATH:
    with open(LABELMAP_PATH, "r") as f:
        labelmap = json.load(f)

    if "id2label" in labelmap:
        id2label = {int(k): v for k, v in labelmap["id2label"].items()}
    elif "label2id" in labelmap:
        id2label = {int(v): k for k, v in labelmap["label2id"].items()}
    else:
        id2label = {int(k): v for k, v in labelmap.items()}
else:
    cfg = getattr(model, "config", None)
    if hasattr(cfg, "id2label"):
        id2label = {int(k): v for k, v in cfg.id2label.items()}
    else:
        id2label = {i: f"label_{i}" for i in range(model.config.num_labels)}

print(f" Labels loaded: {len(id2label)} labels")


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract text from uploaded files (.txt or .pdf)."""
    filename = filename.lower()
    if filename.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            return text
        except Exception as e:
            print("PDF extraction failed:", e)
            return ""
    try:
        return content.decode("utf-8", errors="ignore")
    except:
        return ""


def predict_text_topk(text: str, topk: int = 3):
    """Run model prediction and return top-k labels."""
    if not text.strip():
        return []
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()

    top_indices = np.argsort(probs)[::-1][:topk]
    results = [
        {"label": id2label.get(int(i), f"label_{i}"), "confidence": float(probs[i])}
        for i in top_indices
    ]
    return results


def decision_from_topk(topk_results):
    """Decide if app should be Blocked, Warned, or Allowed."""
    if not topk_results:
        return {"decision": "Allow", "reason": "No meaningful text detected"}

    top = topk_results[0]
    conf = top["confidence"]
    if conf >= 0.80:
        decision = "Block"
    elif conf >= 0.50:
        decision = "Warn"
    else:
        decision = "Allow"

    return {"decision": decision, "top_label": top["label"], "confidence": conf}


class PredictResponse(BaseModel):
    predictions: List[dict]
    decision: dict


class TextRequest(BaseModel):
    text: str


class URLRequest(BaseModel):
    url: str


class AppAnalyzeRequest(BaseModel):
    app_id: Optional[str] = None
    app_url: Optional[str] = None
    platform: Optional[str] = "play"  

@app.get("/")
def root():
    return {"message": " BERT Privacy Risk Detector API is running!"}


@app.post("/predict", response_model=PredictResponse)
async def predict_file(file: Optional[UploadFile] = File(None), text: Optional[str] = Form(None)):
    """Predict risk from uploaded file or text."""
    if file:
        content = await file.read()
        policy_text = extract_text_from_bytes(file.filename, content)
    elif text:
        policy_text = text
    else:
        return {"predictions": [], "decision": {"decision": "Allow", "reason": "No input"}}

    results = await asyncio.get_event_loop().run_in_executor(None, predict_text_topk, policy_text, 3)
    decision = decision_from_topk(results)
    return {"predictions": results, "decision": decision}


@app.post("/predict_text", response_model=PredictResponse)
async def predict_text(req: TextRequest):
    """Predict risk directly from text."""
    results = await asyncio.get_event_loop().run_in_executor(None, predict_text_topk, req.text, 3)
    decision = decision_from_topk(results)
    return {"predictions": results, "decision": decision}


@app.post("/analyze_url")
async def analyze_url(req: URLRequest):
    """Fetch and analyze privacy policy from a URL."""
    try:
        html_text, final_url = await asyncio.get_event_loop().run_in_executor(None, fetch_text_from_url, req.url)
        if not html_text:
            raise HTTPException(status_code=400, detail="No readable text found at the given URL")

        results = await asyncio.get_event_loop().run_in_executor(None, predict_text_topk, html_text, 3)
        decision = decision_from_topk(results)
        return {"url": final_url, "predictions": results, "decision": decision}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze_app")
async def analyze_app(req: AppAnalyzeRequest):
    """Analyze privacy policy automatically from Play Store or App Store."""
    try:
        text, final_url = None, None

        if req.app_url:
            text, final_url = await asyncio.get_event_loop().run_in_executor(None, fetch_text_from_url, req.app_url)
        elif req.app_id:
            if req.platform.lower() == "apple":
                text, final_url = await asyncio.get_event_loop().run_in_executor(None, fetch_policy_from_app_store, req.app_id)
            else:
                text, final_url = await asyncio.get_event_loop().run_in_executor(None, fetch_policy_from_play_store, req.app_id)
        else:
            raise HTTPException(status_code=400, detail="Provide either app_id or app_url")

        if not text:
            raise HTTPException(status_code=404, detail="Privacy policy not found or unreadable")

        results = await asyncio.get_event_loop().run_in_executor(None, predict_text_topk, text, 3)
        decision = decision_from_topk(results)
        return {"app_id": req.app_id, "privacy_url": final_url, "predictions": results, "decision": decision}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/labels")
def get_labels():
    """Return all available model labels."""
    return {"labels": id2label}
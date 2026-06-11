#!/usr/bin/env python3
"""
BillBuddy Server
Free:   Gemini (5/day, no login needed)
Pro:    Llama 3.3 70B via NVIDIA ($9/mo)
Family: Llama 3.3 70B via NVIDIA ($19/mo)
"""

import os, json, re, sqlite3, bcrypt
from datetime import date, datetime, timedelta
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from openai import OpenAI
from google import genai
from jose import JWTError, jwt
from contextlib import asynccontextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "billbuddy.db")
SECRET_KEY = os.environ.get("SECRET_KEY", "billbuddy-super-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = 30

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"]
DAILY_LIMIT = 5

STRIPE_PRO_LINK = "https://buy.stripe.com/test_eVq5kCaz92cSaAwfZSbZe02"
STRIPE_FAMILY_LINK = "https://buy.stripe.com/test_14A6oG22D4l07ok00UbZe03"
STRIPE_SECRET_KEY = ""
STRIPE_WEBHOOK_SECRET = ""

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
nvidia_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            tier TEXT NOT NULL DEFAULT 'free',
            stripe_session_id TEXT,
            subscription_active_until TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS usage_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 0,
            UNIQUE(user_id, date),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
    """)
    conn.commit()
    conn.close()

class AnalyzeRequest(BaseModel):
    text: str

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class UpdateProfileRequest(BaseModel):
    name: str

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

def create_access_token(data: dict):
    to_encode = data.copy()
    to_encode.update({"exp": datetime.utcnow() + timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(status_code=401, detail="Not authenticated")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Invalid auth header")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")
        if not email:
            raise HTTPException(status_code=401, detail="Invalid token")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

def check_subscription(user) -> str:
    tier = user["tier"]
    if tier == "pro" or tier == "family":
        active_until = user["subscription_active_until"]
        if active_until:
            try:
                if datetime.fromisoformat(active_until) > datetime.utcnow():
                    return tier
            except ValueError:
                pass
        return "free"
    return "free"

def load_usage(user_id: int) -> dict:
    today = str(date.today())
    conn = get_db()
    row = conn.execute("SELECT count FROM usage_log WHERE user_id = ? AND date = ?", (user_id, today)).fetchone()
    conn.close()
    count = row["count"] if row else 0
    return {"date": today, "count": count, "limit": DAILY_LIMIT, "remaining": max(0, DAILY_LIMIT - count)}

def increment_usage(user_id: int):
    today = str(date.today())
    conn = get_db()
    conn.execute("""
        INSERT INTO usage_log (user_id, date, count) VALUES (?, ?, 1)
        ON CONFLICT(user_id, date) DO UPDATE SET count = count + 1
    """, (user_id, today))
    conn.commit()
    conn.close()

ANALYSIS_PROMPT = """You are a financial bill analyst. Analyze the uploaded bill and return structured JSON.

Return EXACTLY this JSON structure (no markdown, no code fences, no extra text):
{
  "summary": {
    "billType": "string (e.g., Utility, Phone, Internet, Insurance, Credit Card, Medical, Subscription, Other)",
    "provider": "string (the company/provider name)",
    "totalAmount": number,
    "dueDate": "string (due date)",
    "billingPeriod": "string (optional billing period)",
    "accountNumber": "string (optional account number)"
  },
  "charges": [
    { "name": "string (charge name)", "amount": number, "explanation": "string (plain English)", "category": "string", "isRecurring": bool }
  ],
  "issues": [
    { "type": "unusual_fee|price_increase|duplicate_charge|suspicious_item", "title": "string", "description": "string", "severity": "low|medium|high", "amount": number }
  ],
  "savings": [
    { "category": "string", "title": "string", "description": "string", "potentialSavings": number, "difficulty": "easy|medium|hard" }
  ],
  "aiExplanation": "string (explain this entire bill as if talking to a 12-year-old, simple plain English)"
}"""

def call_gemini(text):
    response = gemini_client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=f"{ANALYSIS_PROMPT}\n\nHere is the bill text:\n\n{text}",
    )
    content = response.text
    if not content:
        raise HTTPException(status_code=500, detail="Empty response from Gemini")
    content = re.sub(r'^```(?:json)?\s*', '', content.strip())
    content = re.sub(r'\s*```$', '', content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"raw": content}

def call_deepseek_pro(text):
    completion = nvidia_client.chat.completions.create(
        model="meta/llama-3.3-70b-instruct",
        messages=[
            {"role": "system", "content": ANALYSIS_PROMPT},
            {"role": "user", "content": f"Here is the bill text:\n\n{text}"},
        ],
        temperature=0.3,
        top_p=0.95,
        max_tokens=16384,
        stream=False,
    )
    content = completion.choices[0].message.content
    if not content:
        raise HTTPException(status_code=500, detail="Empty response from Llama 3.3 70B")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"raw": content}

def get_stripe_session(session_id: str) -> dict:
    if not STRIPE_SECRET_KEY:
        raise HTTPException(status_code=400, detail="Stripe not configured. Contact admin.")
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    try:
        session = stripe.checkout.Session.retrieve(session_id)
        return {
            "id": session.id,
            "status": session.status,
            "customer_email": session.get("customer_details", {}).get("email", ""),
            "amount_total": session.get("amount_total", 0) / 100,
            "mode": session.mode,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Stripe error: {str(e)}")

# --- Routes ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="BillBuddy", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "service": "BillBuddy"}

# --- Auth ---

@app.post("/auth/register")
def register(req: RegisterRequest):
    password_hash = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode()
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (name, email, password_hash, tier) VALUES (?, ?, ?, 'free')",
            (req.name, req.email, password_hash),
        )
        conn.commit()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (req.email,)).fetchone()
        token = create_access_token({"sub": user["email"], "id": user["id"]})
        conn.close()
        return {"token": token, "user": {"id": user["id"], "name": user["name"], "email": user["email"], "tier": "free"}}
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail="Email already registered")

@app.post("/auth/login")
def login(req: LoginRequest):
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (req.email,)).fetchone()
    conn.close()
    if not user or not bcrypt.checkpw(req.password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    active_tier = check_subscription(user)
    token = create_access_token({"sub": user["email"], "id": user["id"]})
    return {
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "tier": active_tier},
    }

@app.get("/auth/me")
def me(user=Depends(get_current_user)):
    tier = check_subscription(user)
    usage = load_usage(user["id"]) if tier == "free" else {"unlimited": True}
    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "tier": tier,
        "usage": usage,
    }

@app.put("/auth/profile")
def update_profile(req: UpdateProfileRequest, user=Depends(get_current_user)):
    conn = get_db()
    conn.execute("UPDATE users SET name = ? WHERE id = ?", (req.name.strip(), user["id"]))
    conn.commit()
    conn.close()
    return {"status": "ok", "name": req.name.strip()}

@app.put("/auth/password")
def change_password(req: ChangePasswordRequest, user=Depends(get_current_user)):
    if not bcrypt.checkpw(req.current_password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if len(req.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters")
    new_hash = bcrypt.hashpw(req.new_password.encode(), bcrypt.gensalt()).decode()
    conn = get_db()
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user["id"]))
    conn.commit()
    conn.close()
    return {"status": "ok", "message": "Password updated"}

@app.post("/auth/subscription/{tier}")
def set_subscription(tier: str, user=Depends(get_current_user)):
    if tier not in ("free", "pro", "family"):
        raise HTTPException(status_code=400, detail="Invalid tier. Use free, pro, or family.")
    conn = get_db()
    if tier == "free":
        conn.execute("UPDATE users SET tier = 'free', subscription_active_until = NULL, stripe_session_id = NULL WHERE id = ?", (user["id"],))
    else:
        conn.execute(
            "UPDATE users SET tier = ?, subscription_active_until = ? WHERE id = ?",
            (tier, (datetime.utcnow() + timedelta(days=31)).isoformat(), user["id"]),
        )
    conn.commit()
    conn.close()
    return {"status": "ok", "tier": tier, "message": f"Subscription set to {tier}"}

# --- Stripe Payment Links ---

@app.get("/stripe/upgrade/{tier}")
def upgrade(tier: str):
    if tier == "pro":
        return RedirectResponse(STRIPE_PRO_LINK)
    elif tier == "family":
        return RedirectResponse(STRIPE_FAMILY_LINK)
    raise HTTPException(status_code=400, detail="Invalid tier. Use 'pro' or 'family'.")

@app.get("/stripe/success")
def stripe_success(session_id: str, user=Depends(get_current_user)):
    session = get_stripe_session(session_id)
    if session["status"] != "complete":
        raise HTTPException(status_code=400, detail="Payment not completed")
    tier = "pro"
    if session["amount_total"] and session["amount_total"] >= 19:
        tier = "family"
    conn = get_db()
    conn.execute(
        "UPDATE users SET tier = ?, stripe_session_id = ?, subscription_active_until = ? WHERE id = ?",
        (tier, session_id, (datetime.utcnow() + timedelta(days=31)).isoformat(), user["id"]),
    )
    conn.commit()
    conn.close()
    return {"status": "success", "tier": tier, "message": f"{tier.title()} subscription activated!"}

@app.post("/stripe/webhook")
async def stripe_webhook(request):
    if not STRIPE_WEBHOOK_SECRET:
        raise HTTPException(status_code=400, detail="Webhook not configured")
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature")
    try:
        event = stripe.Webhook.construct_event(payload, sig_header, STRIPE_WEBHOOK_SECRET)
    except (ValueError, stripe.error.SignatureVerificationError):
        raise HTTPException(status_code=400, detail="Invalid webhook signature")
    if event["type"] == "checkout.session.completed":
        session = event["data"]["object"]
        email = session.get("customer_details", {}).get("email") or session.get("customer_email")
        if email:
            conn = get_db()
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if user:
                tier = "family" if session.get("amount_total", 0) >= 1900 else "pro"
                conn.execute(
                    "UPDATE users SET tier = ?, stripe_session_id = ?, subscription_active_until = ? WHERE id = ?",
                    (tier, session["id"], (datetime.utcnow() + timedelta(days=31)).isoformat(), user["id"]),
                )
                conn.commit()
            conn.close()
    return {"received": True}

# --- Analysis ---

@app.get("/usage")
def usage(user=Depends(get_current_user)):
    tier = check_subscription(user)
    if tier != "free":
        return {"tier": tier, "unlimited": True}
    return load_usage(user["id"])

@app.post("/analyze_free")
def analyze_free(req: AnalyzeRequest, user=Depends(get_current_user)):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="No text provided")
    tier = check_subscription(user)
    if tier != "free":
        raise HTTPException(status_code=400, detail="You are on a paid plan. Use Pro or Family tier.")
    usage_info = load_usage(user["id"])
    if usage_info["count"] >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Free tier limit reached ({DAILY_LIMIT}/day). Upgrade to Pro for unlimited.")
    try:
        result = call_gemini(req.text)
        increment_usage(user["id"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze_pro")
def analyze_pro(req: AnalyzeRequest, user=Depends(get_current_user)):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="No text provided")
    tier = check_subscription(user)
    if tier != "pro":
        raise HTTPException(status_code=402, detail="Pro subscription required. Upgrade at /stripe/upgrade/pro")
    try:
        return call_deepseek_pro(req.text)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze_family")
def analyze_family(req: AnalyzeRequest, user=Depends(get_current_user)):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="No text provided")
    tier = check_subscription(user)
    if tier != "family":
        raise HTTPException(status_code=402, detail="Family subscription required. Upgrade at /stripe/upgrade/family")
    try:
        return call_deepseek_pro(req.text)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Public (no auth) free tier for demo ---

class PublicAnalyzeRequest(BaseModel):
    text: str

PUBLIC_USAGE_FILE = os.path.join(os.path.dirname(__file__), "usage.json")

def load_public_usage():
    today = str(date.today())
    try:
        with open(PUBLIC_USAGE_FILE) as f:
            data = json.load(f)
        if data.get("date") != today:
            data = {"date": today, "count": 0}
    except (FileNotFoundError, json.JSONDecodeError):
        data = {"date": today, "count": 0}
    return data

def save_public_usage(data):
    with open(PUBLIC_USAGE_FILE, "w") as f:
        json.dump(data, f)

@app.post("/analyze_public")
def analyze_public(req: PublicAnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="No text provided")
    data = load_public_usage()
    if data["count"] >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Free demo limit reached ({DAILY_LIMIT}/day). Register for your own account!")
    try:
        result = call_gemini(req.text)
        data["count"] += 1
        save_public_usage(data)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/usage/public")
def usage_public():
    return load_public_usage()

if __name__ == "__main__":
    import uvicorn
    init_db()
    print(" BillBuddy Server running on http://localhost:8000")
    print(f"  Free:  Gemini 3.1 Flash Lite  ({DAILY_LIMIT}/day, login or public)")
    print(f"  Pro:   Llama 3.3 70B via NVIDIA ($9/mo)")
    print(f"  Family:Llama 3.3 70B via NVIDIA ($19/mo)")
    print(f"  Stripe Pro Link:   {STRIPE_PRO_LINK}")
    print(f"  Stripe Family Link:{STRIPE_FAMILY_LINK}")
    uvicorn.run(app, host="127.0.0.1", port=8000)

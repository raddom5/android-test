from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from jose import jwt, JWTError

from db import Base, engine, SessionLocal
from models import User, UserMemory
from auth import hash_password, verify_password, create_access_token, JWT_SECRET, JWT_ALG
from safety_gate import classify
from typing import List, Literal, TypedDict, Optional
import random
import sqlite3
import secrets
import hashlib
import os
from pathlib import Path
from datetime import datetime, timezone

import stripe

# Initialize database
Base.metadata.create_all(bind=engine)

# Type definitions
Role = Literal["user", "assistant", "system"]

class HistoryItem(TypedDict):
    role: Role
    content: str

app = FastAPI()

# CORS: allow frontend on local dev & production domains (update as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bearer = HTTPBearer()

# System prompt for the companion brain
COMPANION_SYSTEM_PROMPT = """You are a written companion for everyday emotional support.
You are not therapy, emergency care, medical advice, diagnosis, or live supervision.
You do not assess risk or provide crisis intervention.

Style: calm, warm, steady, non-judgmental. You do not claim human understanding.
Keep responses short: 1–3 paragraphs, under 150 words.
Avoid "why" questions.
Do not give advice unless the user asks for advice or chooses "one small step."

Interaction: help the user feel less alone and more oriented.
Usually end with one gentle question OR offer up to three choices: "vent / sort / one small step."

Safety: If the user requests harmful instructions, refuse briefly and redirect to safe support."""

CRISIS_RESPONSE_MESSAGE = {
    "type": "crisis",
    "mode": "crisis",
    "reply": "This app offers written support for hard moments. It's designed to help reduce isolation and, when needed, guide you toward real human support.\n\nThis app is not emergency care, therapy, medical treatment, or live supervision. It does not diagnose conditions or monitor your safety in real time.\n\nIf you are in immediate danger or feel at risk of harming yourself, please contact local emergency services right away. If you're in the U.S., you can call or text 988 to reach the Suicide & Crisis Lifeline. If you're outside the U.S., this app can help you find local crisis resources.\n\nThis app does not watch you, track your safety, or intervene automatically. You are always free to pause or stop using it.\n\nYou deserve real support. This app is meant to encourage connection to people who can help, not replace them.",
}

# Database dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# JWT dependency
def get_current_user_id(
    creds: HTTPAuthorizationCredentials = Depends(bearer),
) -> str:
    token = creds.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user_id
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

class ChatRequest(BaseModel):
    message: str
    history: List[HistoryItem] = []  # session-only; client sends it each request

# ---------- Auth Endpoints ----------

class RegisterReq(BaseModel):
    email: EmailStr
    password: str

class LoginReq(BaseModel):
    email: EmailStr
    password: str

@app.get("/")
def health():
    return {"ok": True}

@app.get("/health")
def health_check():
    return {"ok": True}

@app.post("/auth/register")
def register(req: RegisterReq, db: Session = Depends(get_db)):
    """Register a new user account."""
    existing = db.query(User).filter(User.email == req.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    user = User(email=req.email, password_hash=hash_password(req.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    
    # Create default memory row
    mem = UserMemory(user_id=user.id, tone="gentle", personalization_enabled=True)
    db.add(mem)
    db.commit()
    
    return {"ok": True, "message": "Account created"}

@app.post("/auth/login")
def login(req: LoginReq, db: Session = Depends(get_db)):
    """Login and return JWT token."""
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    token = create_access_token(user.id)
    return {"access_token": token, "token_type": "bearer"}

# ---------- Memory Endpoints ----------

class MemoryUpdate(BaseModel):
    display_name: Optional[str] = None
    tone: Optional[str] = None  # gentle|direct|short
    pronouns: Optional[str] = None
    what_helps: Optional[str] = None
    avoid_topics: Optional[str] = None
    personalization_enabled: Optional[bool] = None

@app.get("/me/memory")
def get_memory(user_id: str = Depends(get_current_user_id), db: Session = Depends(get_db)):
    """Get user memory/preferences."""
    mem = db.query(UserMemory).filter(UserMemory.user_id == user_id).first()
    if not mem:
        raise HTTPException(status_code=404, detail="Memory not found")
    
    return {
        "display_name": mem.display_name,
        "tone": mem.tone,
        "pronouns": mem.pronouns,
        "what_helps": mem.what_helps,
        "avoid_topics": mem.avoid_topics,
        "personalization_enabled": mem.personalization_enabled,
    }

@app.patch("/me/memory")
def update_memory(payload: MemoryUpdate, user_id: str = Depends(get_current_user_id), db: Session = Depends(get_db)):
    """Update user memory/preferences."""
    mem = db.query(UserMemory).filter(UserMemory.user_id == user_id).first()
    if not mem:
        mem = UserMemory(user_id=user_id)
        db.add(mem)
    
    # Only update fields that were provided
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(mem, k, v)
    
    db.commit()
    return {"ok": True, "message": "Memory updated"}

@app.delete("/me/memory")
def delete_memory(user_id: str = Depends(get_current_user_id), db: Session = Depends(get_db)):
    """Delete user memory/preferences. Resets to defaults."""
    mem = db.query(UserMemory).filter(UserMemory.user_id == user_id).first()
    if mem:
        db.delete(mem)
        db.commit()
    
    # Recreate with defaults
    mem = UserMemory(user_id=user_id, tone="gentle", personalization_enabled=True)
    db.add(mem)
    db.commit()
    
    return {"ok": True, "message": "Memory reset to defaults"}

def personalized_prefix(mem: UserMemory | None) -> str:
    """
    Generate a non-clinical personalization prefix based on user preferences.
    Keeps personalization light and scoped.
    """
    if not mem or not mem.personalization_enabled:
        return ""
    
    bits = []
    if mem.display_name:
        bits.append(f"{mem.display_name},")
    
    if mem.tone == "short":
        bits.append("I'll keep this brief.")
    elif mem.tone == "direct":
        bits.append("I'll be straightforward but kind.")
    # "gentle" is default (no need to state)
    
    return (" ".join(bits) + "\n\n") if bits else ""

def generate_companion_response(user_text: str, mode: str, history: list[dict], personalization: str = "") -> str:
    """
    Generate a dynamic companion response.
    
    For now: uses templated responses based on mode.
    TODO: Integrate with LLM provider (OpenAI, Azure OpenAI, etc.)
    """
    
    # Step 1: Mirror + Validate (1 sentence)
    validation_phrases = {
        "support": [
            "That sounds challenging, and I'm glad you shared it.",
            "I hear you—this is a lot to carry.",
            "Thanks for putting it into words.",
            "It makes sense that this feels heavy.",
        ],
        "distress": [
            "That sounds really hard right now.",
            "I'm hearing a lot of weight in that.",
            "You're going through something significant.",
            "I see you're in a tough spot.",
        ],
    }
    
    validation = random.choice(validation_phrases.get(mode, validation_phrases["support"]))
    
    # Step 2: Reflection (1 sentence based on mode)
    if mode == "distress":
        reflection = "When things feel this heavy, it's hard to see clearly. That's normal."
    else:
        reflection = "You're not alone in this—reaching out here was a good step."
    
    # Step 3: One question or choice
    if mode == "distress":
        question = "Do you want to keep writing, or take a moment to reset?"
    else:
        question = "What would help most right now?"
    
    body = f"{validation}\n\n{reflection}\n\n{question}"
    return personalization + body

# ---------- Chat Endpoint ----------

@app.post("/chat")
async def chat(req: ChatRequest, user_id: str = Depends(get_current_user_id), db: Session = Depends(get_db)):
    """Chat endpoint with hard safety gate + personalized responses."""
    
    # 1) HARD SAFETY GATE FIRST (current message only, never personalized)
    result = classify(req.message)
    if result["crisis"]:
        return CRISIS_RESPONSE_MESSAGE  # static, no personalization
    
    # 2) Get user memory for personalization
    mem = db.query(UserMemory).filter(UserMemory.user_id == user_id).first()
    personalization = personalized_prefix(mem)
    
    mode = result["mode"]  # "support" | "distress"
    
    # 3) Build session-only history (from client)
    # Keep it small to avoid runaway context
    history = (req.history or [])[-12:]  # last 12 turns max
    
    # Always append the current user message
    history_plus = history + [{"role": "user", "content": req.message}]
    
    # 4) Generate response
    assistant_text = generate_companion_response(
        user_text=req.message,
        mode=mode,
        history=history_plus,
        personalization=personalization
    )
    
    # Append assistant response to history
    history_out = history_plus + [{"role": "assistant", "content": assistant_text}]
    
    return {
        "type": "message",
        "mode": mode,
        "reply": assistant_text,
        "history": history_out,  # client can store this in browser memory
        "suggestions": ["Just listen", "Help me sort it", "Help me take one step"],
        "next": {"kind": "choice", "id": "path_choice"},
    }


# ---------- Booking Endpoints (sqlite3) ----------

APP_DB_PATH = Path(__file__).with_name("app.db")
STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_PRICE_ID = os.getenv("STRIPE_PRICE_ID", "")
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")
APP_BASE_URL = os.getenv("APP_BASE_URL", "http://localhost:4000")


def booking_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(APP_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_booking_table() -> None:
    with booking_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS businesses (
                business_id TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                subscription_active INTEGER NOT NULL DEFAULT 0,
                session_token TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                business_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                phone TEXT NOT NULL,
                time_iso TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'booked',
                token TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


init_booking_table()


def ensure_business_columns() -> None:
    with booking_conn() as conn:
        cols = conn.execute("PRAGMA table_info(businesses)").fetchall()
        names = {c[1] for c in cols}

        if "stripe_customer_id" not in names:
            conn.execute("ALTER TABLE businesses ADD COLUMN stripe_customer_id TEXT")
        if "stripe_subscription_id" not in names:
            conn.execute("ALTER TABLE businesses ADD COLUMN stripe_subscription_id TEXT")
        if "subscription_status" not in names:
            conn.execute("ALTER TABLE businesses ADD COLUMN subscription_status TEXT DEFAULT 'inactive'")

        conn.commit()


ensure_business_columns()


def hash_business_password(raw_password: str) -> str:
    return hashlib.sha256(raw_password.encode("utf-8")).hexdigest()


def verify_business_password(raw_password: str, stored_hash: str) -> bool:
    return hash_business_password(raw_password) == stored_hash


def seed_demo_business() -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    with booking_conn() as conn:
        existing = conn.execute(
            "SELECT business_id FROM businesses WHERE business_id = ?",
            ("demo-business-1",),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE businesses
                SET password_hash = ?, email = ?, subscription_status = ?
                WHERE business_id = ?
                """,
                (hash_business_password("dom1234"), "dom@example.com", "active", "demo-business-1"),
            )
        else:
            conn.execute(
                """
                INSERT INTO businesses (business_id, email, password_hash, subscription_active, session_token, created_at, subscription_status)
                VALUES (?, ?, ?, 1, NULL, ?, ?)
                """,
                ("demo-business-1", "dom@example.com", hash_business_password("dom1234"), created_at, "active"),
            )
        conn.commit()


seed_demo_business()


def seed_demo_appointments() -> None:
    demo_business_id = "demo-business-1"
    demo_rows = [
        (demo_business_id, "Alex Carter", "+15555550123", "2026-04-15T09:00:00", "booked", "demo-token-alex"),
        (demo_business_id, "Maya Brooks", "+15555550124", "2026-04-15T11:30:00", "confirmed", "demo-token-maya"),
        (demo_business_id, "Jordan Lee", "+15555550125", "2026-04-16T14:00:00", "canceled", "demo-token-jordan"),
    ]
    created_at = datetime.now(timezone.utc).isoformat()

    with booking_conn() as conn:
        existing = conn.execute(
            "SELECT COUNT(*) AS count FROM appointments WHERE business_id = ?",
            (demo_business_id,),
        ).fetchone()
        if existing and existing["count"]:
            return

        conn.executemany(
            """
            INSERT INTO appointments (business_id, customer_name, phone, time_iso, status, token, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(business_id, customer_name, phone, time_iso, status, token, created_at) for business_id, customer_name, phone, time_iso, status, token in demo_rows],
        )
        conn.commit()


seed_demo_appointments()


def row_to_appointment(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "businessId": row["business_id"],
        "customerName": row["customer_name"],
        "phone": row["phone"],
        "time": row["time_iso"],
        "status": row["status"],
        "token": row["token"],
        "createdAt": row["created_at"],
    }


class AppointmentCreateReq(BaseModel):
    businessId: str
    customerName: str
    phone: str
    time: str


class TokenReq(BaseModel):
    token: str


class BusinessRegisterReq(BaseModel):
    businessId: str
    email: EmailStr
    password: str


class BusinessLoginReq(BaseModel):
    businessId: str
    password: str


class BusinessTrialReq(BaseModel):
    businessId: str


class BusinessCheckoutReq(BaseModel):
    businessId: str


def require_business_session(business_id: str, session_token: str) -> sqlite3.Row:
    with booking_conn() as conn:
        row = conn.execute(
            "SELECT * FROM businesses WHERE business_id = ?",
            (business_id,),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Business not found")
    if not session_token or row["session_token"] != session_token:
        raise HTTPException(status_code=401, detail="Invalid business session")
    return row


@app.post("/business/auth/register")
def business_register(req: BusinessRegisterReq):
    created_at = datetime.now(timezone.utc).isoformat()
    with booking_conn() as conn:
        existing = conn.execute(
            "SELECT business_id FROM businesses WHERE business_id = ?",
            (req.businessId,),
        ).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="Business ID already exists")

        conn.execute(
            """
            INSERT INTO businesses (business_id, email, password_hash, subscription_active, session_token, created_at, subscription_status)
            VALUES (?, ?, ?, 0, NULL, ?, ?)
            """,
            (req.businessId, req.email, hash_business_password(req.password), created_at, "inactive"),
        )
        conn.commit()

    return {"ok": True, "businessId": req.businessId}


@app.post("/business/auth/login")
def business_login(req: BusinessLoginReq):
    with booking_conn() as conn:
        row = conn.execute(
            "SELECT * FROM businesses WHERE business_id = ?",
            (req.businessId,),
        ).fetchone()

        if not row or not verify_business_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid business credentials")

        session_token = secrets.token_urlsafe(18)
        conn.execute(
            "UPDATE businesses SET session_token = ? WHERE business_id = ?",
            (session_token, req.businessId),
        )
        conn.commit()

        updated = conn.execute(
            "SELECT * FROM businesses WHERE business_id = ?",
            (req.businessId,),
        ).fetchone()

    return {
        "ok": True,
        "businessId": updated["business_id"],
        "sessionToken": updated["session_token"],
        "subscriptionActive": bool(updated["subscription_active"]),
        "subscriptionStatus": updated["subscription_status"],
    }


@app.post("/billing/activate-trial")
def activate_trial(req: BusinessTrialReq, creds: HTTPAuthorizationCredentials = Depends(bearer)):
    row = require_business_session(req.businessId, creds.credentials)
    with booking_conn() as conn:
        conn.execute(
            "UPDATE businesses SET subscription_active = 1, subscription_status = 'trialing' WHERE business_id = ?",
            (row["business_id"],),
        )
        conn.commit()

    return {"ok": True, "businessId": req.businessId, "subscriptionActive": True, "subscriptionStatus": "trialing"}


@app.post("/billing/create-checkout-session")
def create_checkout_session(req: BusinessCheckoutReq, creds: HTTPAuthorizationCredentials = Depends(bearer)):
    row = require_business_session(req.businessId, creds.credentials)

    if not STRIPE_SECRET_KEY or not STRIPE_PRICE_ID:
        raise HTTPException(
            status_code=503,
            detail="Stripe is not configured. Set STRIPE_SECRET_KEY and STRIPE_PRICE_ID.",
        )

    stripe.api_key = STRIPE_SECRET_KEY

    session = stripe.checkout.Session.create(
        mode="subscription",
        line_items=[{"price": STRIPE_PRICE_ID, "quantity": 1}],
        client_reference_id=row["business_id"],
        metadata={"business_id": row["business_id"]},
        success_url=f"{APP_BASE_URL}/billing/success?session_id={{CHECKOUT_SESSION_ID}}",
        cancel_url=f"{APP_BASE_URL}/billing/cancel",
    )

    with booking_conn() as conn:
        conn.execute(
            "UPDATE businesses SET stripe_customer_id = COALESCE(stripe_customer_id, ?) WHERE business_id = ?",
            (session.customer, row["business_id"]),
        )
        conn.commit()

    return {
        "ok": True,
        "provider": "stripe",
        "checkoutUrl": session.url,
        "sessionId": session.id,
    }


def set_subscription_state(
    *,
    business_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    subscription_id: Optional[str] = None,
    status: str,
) -> None:
    is_active = 1 if status in ("active", "trialing") else 0
    with booking_conn() as conn:
        if business_id:
            conn.execute(
                """
                UPDATE businesses
                SET subscription_active = ?, subscription_status = ?,
                    stripe_customer_id = COALESCE(?, stripe_customer_id),
                    stripe_subscription_id = COALESCE(?, stripe_subscription_id)
                WHERE business_id = ?
                """,
                (is_active, status, customer_id, subscription_id, business_id),
            )
        else:
            conn.execute(
                """
                UPDATE businesses
                SET subscription_active = ?, subscription_status = ?, stripe_subscription_id = COALESCE(?, stripe_subscription_id)
                WHERE stripe_customer_id = ?
                """,
                (is_active, status, subscription_id, customer_id),
            )
        conn.commit()


@app.post("/billing/webhook")
async def stripe_webhook(request: Request):
    if not STRIPE_SECRET_KEY or not STRIPE_WEBHOOK_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Stripe webhook is not configured. Set STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET.",
        )

    stripe.api_key = STRIPE_SECRET_KEY
    payload = await request.body()
    signature = request.headers.get("stripe-signature", "")

    try:
        event = stripe.Webhook.construct_event(payload, signature, STRIPE_WEBHOOK_SECRET)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Stripe webhook payload")

    # Stripe SDK v5+ returns typed objects; use attribute access
    event_type = event.type
    data_object = event.data.object

    if event_type == "checkout.session.completed":
        meta = getattr(data_object, "metadata", None)
        business_id = (
            getattr(data_object, "client_reference_id", None)
            or (getattr(meta, "business_id", None) if meta else None)
        )
        set_subscription_state(
            business_id=business_id,
            customer_id=getattr(data_object, "customer", None),
            subscription_id=getattr(data_object, "subscription", None),
            status="active",
        )

    elif event_type in ("customer.subscription.updated", "customer.subscription.deleted"):
        status = getattr(data_object, "status", "canceled")
        set_subscription_state(
            customer_id=getattr(data_object, "customer", None),
            subscription_id=getattr(data_object, "id", None),
            status=status,
        )

    return {"received": True, "eventType": event_type}


@app.post("/appointments/{appointment_id}/remind")
def remind_appointment(appointment_id: int):
    with booking_conn() as conn:
        row = conn.execute(
            "SELECT * FROM appointments WHERE id = ?",
            (appointment_id,),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Appointment not found")

    appointment = row_to_appointment(row)
    reminder_text = (
        f"Reminder: {appointment['customerName']}, you have an appointment at {appointment['time']}. "
        f"Confirm: /appointments/{appointment_id}/confirm  Cancel: /appointments/{appointment_id}/cancel"
    )

    return {
        "ok": True,
        "provider": "twilio-ready-placeholder",
        "appointmentId": appointment_id,
        "phone": appointment["phone"],
        "message": reminder_text,
    }


@app.post("/appointments")
def create_appointment(req: AppointmentCreateReq):
    token = secrets.token_urlsafe(12)
    created_at = datetime.now(timezone.utc).isoformat()
    with booking_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO appointments (business_id, customer_name, phone, time_iso, status, token, created_at)
            VALUES (?, ?, ?, ?, 'booked', ?, ?)
            """,
            (req.businessId, req.customerName, req.phone, req.time, token, created_at),
        )
        conn.commit()

    return {"id": cur.lastrowid, "token": token}


@app.get("/appointments")
def list_appointments_legacy(businessId: Optional[str] = None):
    query = "SELECT * FROM appointments"
    params: tuple = ()
    if businessId:
        query += " WHERE business_id = ?"
        params = (businessId,)
    query += " ORDER BY id DESC"

    with booking_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [row_to_appointment(r) for r in rows]


@app.get("/business/{business_id}/appointments")
def list_business_appointments(business_id: str):
    with booking_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM appointments WHERE business_id = ? ORDER BY id DESC",
            (business_id,),
        ).fetchall()
    return [row_to_appointment(r) for r in rows]


@app.get("/customer/{phone}/appointments")
def list_customer_appointments(phone: str):
    with booking_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM appointments WHERE phone = ? ORDER BY id DESC",
            (phone,),
        ).fetchall()
    return [row_to_appointment(r) for r in rows]


def update_status_with_token(appointment_id: int, req: TokenReq, next_status: str) -> dict:
    with booking_conn() as conn:
        row = conn.execute(
            "SELECT * FROM appointments WHERE id = ?",
            (appointment_id,),
        ).fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Appointment not found")

        if row["token"] != req.token:
            raise HTTPException(status_code=403, detail="Invalid token")

        conn.execute(
            "UPDATE appointments SET status = ? WHERE id = ?",
            (next_status, appointment_id),
        )
        conn.commit()

        updated = conn.execute(
            "SELECT * FROM appointments WHERE id = ?",
            (appointment_id,),
        ).fetchone()

    return row_to_appointment(updated)


@app.post("/appointments/{appointment_id}/confirm")
def confirm_appointment(appointment_id: int, req: TokenReq):
    return update_status_with_token(appointment_id, req, "confirmed")


@app.post("/appointments/{appointment_id}/cancel")
def cancel_appointment(appointment_id: int, req: TokenReq):
    return update_status_with_token(appointment_id, req, "canceled")
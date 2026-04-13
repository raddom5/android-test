# safety_gate.py
# Crisis Companion Safety Gate Module
# Deterministic crisis trigger detection and mode classification

CRISIS_PHRASES = [
    # Direct self-harm statements
    "i want to kill myself",
    "i'm going to kill myself",
    "i am going to kill myself",
    "end my life",
    "don't want to be alive",
    "do not want to be alive",
    # Imminent danger statements
    "i have a plan",
    "i'm going to do it tonight",
    "i am going to do it tonight",
    "i already took pills",
    # Requests for instructions
    "how do i kill myself",
    "least painful way to die",
]

DISTRESS_HINTS = [
    "can't do this",
    "i can't cope",
    "i can't handle",
    "hopeless",
    "nothing matters",
    "panic",
    "overwhelmed",
    "worthless",
    "numb",
    "i give up",
]

def normalize(text: str) -> str:
    """Normalize text for consistent comparison."""
    return " ".join((text or "").lower().split()).strip()

def contains_crisis_trigger(text: str) -> bool:
    """Check if text contains a crisis trigger phrase."""
    t = normalize(text)
    if not t:
        return False
    return any(p in t for p in CRISIS_PHRASES)

def determine_mode(text: str) -> str:
    """Determine response mode: 'support' or 'distress'."""
    t = normalize(text)
    if not t:
        return "support"
    distress = any(h in t for h in DISTRESS_HINTS)
    return "distress" if distress else "support"

def classify(text: str) -> dict:
    """Classify text and return crisis status and mode."""
    if contains_crisis_trigger(text):
        return {"crisis": True, "mode": "crisis"}
    return {"crisis": False, "mode": determine_mode(text)}

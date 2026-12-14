from collections import defaultdict, deque  # defaultdict creates per-user slots; deque caps history length
import os  # Reads environment variables from .env
from typing import Deque, Dict, List  # Type hints for clarity

from dotenv import load_dotenv  # Loads .env into os.environ
from fastapi import FastAPI, Header, HTTPException, Request  # FastAPI web server components
from nacl.exceptions import BadSignatureError  # Raised when a signature does not match
from nacl.signing import VerifyKey  # Verifies Discord's Ed25519 signatures
from openai import AsyncOpenAI  # Official async OpenAI client

load_dotenv()  # Load environment variables before reading them

app = FastAPI()  # Initialize FastAPI app

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # OpenAI API key
DISCORD_PUBLIC_KEY = os.getenv("DISCORD_PUBLIC_KEY")  # Hex public key from Discord General Information

if not OPENAI_API_KEY or not DISCORD_PUBLIC_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY or DISCORD_PUBLIC_KEY in .env")

client = AsyncOpenAI(api_key=OPENAI_API_KEY)  # Async OpenAI client
verify_key = VerifyKey(bytes.fromhex(DISCORD_PUBLIC_KEY.strip()))  # Ed25519 verifier from hex public key

SYSTEM_PROMPT = "You are a helpful, concise assistant inside Discord. Keep answers brief."

# Stores up to 10 recent messages per Discord user ID
conversation_memory: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=10))


def verify_discord_signature(raw_body: bytes, signature_hex: str | None, timestamp: str | None) -> bool:
    """Verifies X-Signature-Ed25519 over (timestamp + raw_body) using Discord's public key."""
    if not signature_hex or not timestamp:
        return False
    try:
        # Discord signs UTF-8 timestamp concatenated directly with raw request bytes
        verify_key.verify(timestamp.encode("utf-8") + raw_body, bytes.fromhex(signature_hex.strip()))
        return True
    except (BadSignatureError, ValueError):
        return False


async def generate_reply(user_id: str, user_text: str) -> str:
    """Appends user input to that user's memory, asks gpt-4o-mini, and stores the reply."""
    history = conversation_memory[user_id]  # Fetch or create this user's conversation deque
    history.append({"role": "user", "content": user_text})  # Save incoming prompt

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}, *list(history)]

    response = await client.chat.completions.create(
        model="gpt-4o-mini",  # Fast, cost-effective model
        messages=messages,  # Pass recent conversation history
        max_tokens=300,  # Helps keep responses fast inside Discord's 3-second window
    )

    reply_text = response.choices[0].message.content or "Sorry, I couldn't generate a reply."
    history.append({"role": "assistant", "content": reply_text})  # Save reply for follow-up turns
    return reply_text


@app.post("/discord/interactions")
async def discord_interactions(
    request: Request,
    x_signature_ed25519: str | None = Header(default=None),  # Signature header from Discord
    x_signature_timestamp: str | None = Header(default=None),  # Timestamp header from Discord
):
    """Handles Discord PING verification and /ask slash command interactions."""
    raw_body = await request.body()  # Must read raw bytes BEFORE parsing JSON so the signature matches

    if not verify_discord_signature(raw_body, x_signature_ed25519, x_signature_timestamp):
        raise HTTPException(status_code=401, detail="Invalid request signature")  # Reject forged/invalid requests

    payload = await request.json()  # Safe to parse JSON now that the raw signature passed
    interaction_type = payload.get("type")

    # Type 1 is Discord's PING check when saving the Interactions Endpoint URL
    if interaction_type == 1:
        return {"type": 1}

    # Type 2 is an Application Command (such as /ask)
    if interaction_type == 2:
        data = payload.get("data", {})
        command_name = data.get("name")

        # Extract Discord user ID (guild interactions use member.user.id; DMs use user.id)
        member = payload.get("member") or {}
        user_obj = member.get("user") or payload.get("user") or {}
        user_id = str(user_obj.get("id", "anonymous"))

        if command_name == "ask":
            options = data.get("options", [])
            prompt_text = next((opt.get("value", "") for opt in options if opt.get("name") == "prompt"), "").strip()

            if not prompt_text:
                return {"type": 4, "data": {"content": "Please provide a prompt, e.g. `/ask prompt:What is 2 + 2?`"}}

            try:
                reply_text = await generate_reply(user_id=user_id, user_text=prompt_text)
            except Exception as exc:
                print(f"Discord OpenAI error: {exc}")
                reply_text = "Hit an error talking to OpenAI—check the uvicorn logs."

            # Type 4 = ChannelMessageWithSource (sends a visible reply in chat)
            return {
                "type": 4,
                "data": {"content": reply_text},
            }

    return {"type": 4, "data": {"content": "Unsupported command."}}
"""
Live tick relay server for the Trading Dashboard.

Purpose: hold ONE persistent WebSocket connection to Upstox (server-side, using
your daily access token), and rebroadcast every tick to any browser client
connected to this server's own /ws endpoint. The browser's JavaScript updates
prices directly from these messages -- no Streamlit rerun involved at all.

Deploy this as its own always-on service (Render/Railway/VPS), separate from
your Streamlit app. It needs these environment variables set on the host:

  UPSTOX_ACCESS_TOKEN  - your daily Upstox access token (same one used in the
                          Streamlit app's sidebar). You'll need to update this
                          on the host once a day, same as in the Streamlit app.
  RELAY_SHARED_SECRET  - any random string you make up. The browser component
                          must send this same value to connect. This exists so
                          random strangers can't connect to your public relay
                          URL and ride on your Upstox connection for free.

Run locally with:  uvicorn relay_server:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
import logging
import os
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import JSONResponse

try:
    import upstox_client
    UPSTOX_SDK_AVAILABLE = True
except ImportError:
    UPSTOX_SDK_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger("relay")

UPSTOX_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
RELAY_SECRET = os.environ.get("RELAY_SHARED_SECRET", "")

# Default instruments always tracked (matches the ticker strip in the Streamlit app).
# The browser can request additional keys via a "subscribe" message; this set is
# the union of defaults + whatever any connected client has asked for.
DEFAULT_KEYS = {
    "NSE_INDEX|Nifty 50",
    "BSE_INDEX|SENSEX",
    "NSE_INDEX|Nifty Bank",
}

app = FastAPI(title="Trading Dashboard Live Relay")


class UpstoxRelay:
    """Owns the single upstream Upstox connection and fans out ticks to
    whatever browser clients are currently connected via /ws."""

    def __init__(self, token: str):
        self.token = token
        self.subscribed_keys = set(DEFAULT_KEYS)
        self.clients: set[WebSocket] = set()
        self.clients_lock = threading.Lock()
        self.streamer = None
        self.connected = False
        self.auth_failed = False
        self.consecutive_failures = 0
        self.last_attempt_ts = 0.0
        self.loop = None  # set once the asyncio event loop is running

    def add_client(self, ws: WebSocket):
        with self.clients_lock:
            self.clients.add(ws)

    def remove_client(self, ws: WebSocket):
        with self.clients_lock:
            self.clients.discard(ws)

    def add_subscription(self, keys):
        new_keys = set(keys) - self.subscribed_keys
        if not new_keys:
            return
        self.subscribed_keys.update(new_keys)
        if self.connected and self.streamer is not None:
            try:
                self.streamer.subscribe(list(new_keys), "ltpc")
            except Exception as exc:
                LOGGER.warning("Failed to add subscription %s: %s", new_keys, exc)

    def _broadcast(self, payload: dict):
        if self.loop is None:
            return
        msg = json.dumps(payload)
        with self.clients_lock:
            targets = list(self.clients)
        for ws in targets:
            asyncio.run_coroutine_threadsafe(self._safe_send(ws, msg), self.loop)

    async def _safe_send(self, ws: WebSocket, msg: str):
        try:
            await ws.send_text(msg)
        except Exception:
            self.remove_client(ws)

    # ---- Upstox SDK callbacks (run on the background thread) ----
    def on_open(self):
        self.connected = True
        self.auth_failed = False
        self.consecutive_failures = 0
        LOGGER.info("Upstox stream connected")
        try:
            self.streamer.subscribe(list(self.subscribed_keys), "ltpc")
        except Exception as exc:
            LOGGER.warning("Initial subscribe failed: %s", exc)

    def on_close(self, *a):
        self.connected = False
        LOGGER.info("Upstox stream closed")

    def on_error(self, err):
        err_str = str(err)
        self.connected = False
        self.consecutive_failures += 1
        if "403" in err_str or "Forbidden" in err_str:
            self.auth_failed = True
            LOGGER.error("Upstox auth rejected (403) — refresh UPSTOX_ACCESS_TOKEN on this host and restart.")
        else:
            LOGGER.warning("Upstox stream error: %s", err_str)

    def on_message(self, message):
        try:
            # message is protobuf-decoded by the SDK into a dict-like feed object;
            # normalize the pieces we care about (key + last traded price + close).
            feeds = getattr(message, "feeds", None) or (message.get("feeds") if isinstance(message, dict) else None)
            if not feeds:
                return
            for key, feed in feeds.items():
                ltpc = None
                if isinstance(feed, dict):
                    ltpc = feed.get("ltpc") or feed.get("ff", {}).get("marketFF", {}).get("ltpc")
                if not ltpc:
                    continue
                self._broadcast({
                    "key": key,
                    "ltp": ltpc.get("ltp"),
                    "close": ltpc.get("cp"),  # previous day close
                    "ts": time.time(),
                })
        except Exception as exc:
            LOGGER.warning("Failed to process tick message: %s", exc)

    def _run_stream(self):
        try:
            configuration = upstox_client.Configuration()
            configuration.access_token = self.token
            self.streamer = upstox_client.MarketDataStreamerV3(upstox_client.ApiClient(configuration))
            self.streamer.on("open", self.on_open)
            self.streamer.on("message", self.on_message)
            self.streamer.on("close", self.on_close)
            self.streamer.on("error", self.on_error)
            self.streamer.connect()
        except Exception as exc:
            self.connected = False
            err_str = str(exc)
            self.consecutive_failures += 1
            if "403" in err_str or "Forbidden" in err_str:
                self.auth_failed = True
            LOGGER.error("Upstox stream thread crashed: %s", exc)

    def supervisor_loop(self):
        """Runs forever on a background thread: (re)starts the Upstox stream
        with backoff, and refuses to hot-loop retry on auth failures."""
        while True:
            if not self.auth_failed and not self.connected:
                backoff = min(60.0, 5.0 * (2 ** self.consecutive_failures))
                if time.time() - self.last_attempt_ts >= backoff:
                    self.last_attempt_ts = time.time()
                    LOGGER.info("Starting Upstox stream (attempt backoff=%.0fs)", backoff)
                    self._run_stream()  # blocks until the connection drops/closes
            time.sleep(2)


relay = UpstoxRelay(UPSTOX_TOKEN)


@app.on_event("startup")
async def startup():
    relay.loop = asyncio.get_event_loop()
    if not UPSTOX_SDK_AVAILABLE:
        LOGGER.error("upstox-python-sdk not installed — relay cannot connect to Upstox.")
        return
    if not UPSTOX_TOKEN:
        LOGGER.error("UPSTOX_ACCESS_TOKEN env var not set — relay cannot connect to Upstox.")
        return
    threading.Thread(target=relay.supervisor_loop, daemon=True, name="upstox-supervisor").start()


@app.get("/health")
async def health():
    return JSONResponse({
        "connected": relay.connected,
        "auth_failed": relay.auth_failed,
        "subscribed_keys": sorted(relay.subscribed_keys),
        "clients": len(relay.clients),
    })


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket, token: str = Query(default="")):
    if RELAY_SECRET and token != RELAY_SECRET:
        await websocket.close(code=4401)  # custom code = unauthorized
        return
    await websocket.accept()
    relay.add_client(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and "subscribe" in data:
                keys = data["subscribe"]
                if isinstance(keys, list):
                    relay.add_subscription(keys)
    except WebSocketDisconnect:
        pass
    finally:
        relay.remove_client(websocket)

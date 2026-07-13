import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .routers import chat, conversations, documents, generate
from .services import embeddings
from .services.store import get_record_store, get_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Load persisted state up front so the first request is fast.
    get_record_store()
    get_vector_store()
    # Warm the BGE-M3 embedder once, in the background, so the API starts
    # serving immediately. Anything needing embeddings blocks until ready.
    if settings.eager_load_embeddings:
        embeddings.preload_in_background()
    yield


app = FastAPI(title="Study Bot API", lifespan=lifespan)

@app.middleware("http")
async def request_timing(request: Request, call_next):
    """Log how long each API request takes, behind the DEBUG_TIMING flag."""
    if not get_settings().debug_timing:
        return await call_next(request)
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("timing: %s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(conversations.router, prefix="/api")
app.include_router(generate.router, prefix="/api")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}

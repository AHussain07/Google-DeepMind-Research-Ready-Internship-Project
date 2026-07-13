import logging
import time

from fastapi import APIRouter, HTTPException

from ..config import get_settings
from ..schemas import ConversationCreate, ConversationDetail, ConversationOut
from ..services.store import get_record_store

router = APIRouter(tags=["conversations"])
logger = logging.getLogger(__name__)


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations() -> list[ConversationOut]:
    start = time.perf_counter()
    convs = get_record_store().list_conversations()
    if get_settings().debug_timing:
        logger.info("timing: list_conversations data access %.1f ms (%d convs)", (time.perf_counter() - start) * 1000, len(convs))
    return [ConversationOut(**conv) for conv in convs]


@router.post("/conversations", response_model=ConversationOut, status_code=201)
def create_conversation(body: ConversationCreate | None = None) -> ConversationOut:
    title = (body.title.strip() if body and body.title else "") or "New chat"
    conv = get_record_store().create_conversation(title=title)
    return ConversationOut(id=conv["id"], title=conv["title"], updated_at=conv["updated_at"])


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str) -> ConversationDetail:
    conv = get_record_store().get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return ConversationDetail(**conv)


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str) -> None:
    conv = get_record_store().delete_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

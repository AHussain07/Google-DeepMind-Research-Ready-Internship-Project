import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..schemas import ChatRequest, ChatResponse
from ..services import generation
from ..services.llm import LLMNotConfiguredError
from ..services.store import get_record_store, new_id, now_iso

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)


def _resolve_conversation(conversation_id: str | None) -> dict:
    """Reuse the conversation when it exists, otherwise start a new one. The
    response carries the real id so the frontend can adopt it."""
    records = get_record_store()
    conversation = None
    if conversation_id:
        conversation = records.get_conversation(conversation_id)
    if conversation is None:
        conversation = records.create_conversation()
    return conversation


def _persist_exchange(
    conversation_id: str,
    question: str,
    approach: str,
    answer: str,
    sources: list[dict],
    confidence: int | None,
    retrieval_strength: float | None,
) -> str:
    """Store the question and the answer, and return the conversation's title.

    The title is read back rather than derived here: append_message is what
    names an untitled conversation after its first question, so reading it back
    keeps that rule in one place.
    """
    records = get_record_store()
    records.append_message(
        conversation_id,
        {
            "id": new_id(),
            "role": "user",
            "text": question,
            "approach": approach,
            "sources": [],
            "created_at": now_iso(),
        },
    )
    records.append_message(
        conversation_id,
        {
            "id": new_id(),
            "role": "bot",
            "text": answer,
            "approach": None,
            "sources": sources,
            "created_at": now_iso(),
            "confidence": confidence,
            "retrieval_strength": retrieval_strength,
        },
    )
    updated = records.get_conversation(conversation_id)
    return updated["title"] if updated else "New chat"


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    conversation = _resolve_conversation(request.conversation_id)

    try:
        answer, sources, confidence, retrieval_strength = generation.answer_question(
            question=question,
            approach=request.approach,
            history=conversation["messages"],
            document_ids=request.document_ids,
        )
    except LLMNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    title = _persist_exchange(
        conversation["id"],
        question,
        request.approach,
        answer,
        sources,
        confidence,
        retrieval_strength,
    )

    return ChatResponse(
        answer=answer,
        sources=sources,
        conversation_id=conversation["id"],
        title=title,
        confidence=confidence,
        retrieval_strength=retrieval_strength,
    )


def _sse(payload: dict) -> str:
    """One Server-Sent Event. The blank line terminates the event."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """The same answer as /chat, streamed as it is generated.

    Emits `token` events as the model produces text, then one `done` event with
    the sources, confidence and title. Faithfulness scoring needs the finished
    answer, so it runs after the last token: the student reads the reply while
    it is being checked rather than waiting on two Gemini calls before seeing
    anything at all.

    Errors cannot use an HTTP status once the stream has started, so they are
    sent as an `error` event and the frontend surfaces them like any other.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    conversation = _resolve_conversation(request.conversation_id)

    def events() -> Iterator[str]:
        # The id goes out first so the frontend can adopt the conversation even
        # if generation then fails.
        yield _sse({"type": "start", "conversation_id": conversation["id"]})

        try:
            for event in generation.answer_question_stream(
                question=question,
                approach=request.approach,
                history=conversation["messages"],
                document_ids=request.document_ids,
            ):
                if event["type"] == "token":
                    yield _sse(event)
                    continue

                # The final event: persist, then send the title along with it.
                title = _persist_exchange(
                    conversation["id"],
                    question,
                    request.approach,
                    event["answer"],
                    event["sources"],
                    event["confidence"],
                    event["retrieval_strength"],
                )
                yield _sse({**event, "conversation_id": conversation["id"], "title": title})

        except LLMNotConfiguredError as error:
            yield _sse({"type": "error", "detail": str(error)})
        except Exception:
            logger.exception("Streaming chat failed")
            yield _sse(
                {
                    "type": "error",
                    "detail": "Something went wrong while answering. Please try again.",
                }
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Stops a reverse proxy buffering the stream and defeating the point.
            "X-Accel-Buffering": "no",
        },
    )

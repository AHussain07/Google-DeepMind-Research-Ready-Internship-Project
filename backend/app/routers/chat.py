from fastapi import APIRouter, HTTPException

from ..schemas import ChatRequest, ChatResponse
from ..services import generation
from ..services.llm import LLMNotConfiguredError
from ..services.store import get_record_store, new_id, now_iso

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    records = get_record_store()

    # Reuse the conversation when it exists, otherwise start a new one. The
    # response carries the real id so the frontend can adopt it.
    conversation = None
    if request.conversation_id:
        conversation = records.get_conversation(request.conversation_id)
    if conversation is None:
        conversation = records.create_conversation()

    try:
        answer, sources, confidence, retrieval_strength = generation.answer_question(
            question=question,
            approach=request.approach,
            history=conversation["messages"],
            document_ids=request.document_ids,
        )
    except LLMNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    records.append_message(
        conversation["id"],
        {
            "id": new_id(),
            "role": "user",
            "text": question,
            "approach": request.approach,
            "sources": [],
            "created_at": now_iso(),
        },
    )
    records.append_message(
        conversation["id"],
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

    # Read the title back rather than deriving it here: append_message is what
    # names an untitled conversation after its first question.
    updated = records.get_conversation(conversation["id"])

    return ChatResponse(
        answer=answer,
        sources=sources,
        conversation_id=conversation["id"],
        title=updated["title"] if updated else conversation["title"],
        confidence=confidence,
        retrieval_strength=retrieval_strength,
    )

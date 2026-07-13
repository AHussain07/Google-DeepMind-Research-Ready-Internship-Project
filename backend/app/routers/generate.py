from typing import Literal

from fastapi import APIRouter, HTTPException, Response

from ..schemas import GenerateRequest, GenerateResponse
from ..services import materials
from ..services.llm import LLMNotConfiguredError

router = APIRouter(tags=["generate"])


@router.post("/generate", response_model=GenerateResponse)
def generate_material(request: GenerateRequest) -> GenerateResponse:
    try:
        record = materials.generate_material(request.material_type, request.document_ids)
    except materials.MaterialError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except LLMNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return GenerateResponse(**record)


@router.get("/generate/{generation_id}/download")
def download_material(
    generation_id: str,
    format: Literal["markdown", "pdf", "apkg"] = "markdown",
) -> Response:
    record = materials.get_generation(generation_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="This generated material is no longer available. Generate it again.",
        )

    if format == "markdown":
        return Response(
            content=record["content"],
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{record["filename"]}.md"'
            },
        )

    title = materials.MATERIAL_TITLES.get(record["material_type"], "Study material")

    if format == "apkg":
        apkg_bytes = materials.to_apkg(record["content"], title)
        if apkg_bytes is None:
            raise HTTPException(
                status_code=501,
                detail="Anki export is not available for this material on this server.",
            )
        return Response(
            content=apkg_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{record["filename"]}.apkg"'
            },
        )

    pdf_bytes = materials.to_pdf(record["content"], title)
    if pdf_bytes is None:
        raise HTTPException(
            status_code=501,
            detail="PDF export is not available on this server. Download the Markdown file instead.",
        )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{record["filename"]}.pdf"'},
    )

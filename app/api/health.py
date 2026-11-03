from fastapi import APIRouter

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness only: the process is up. Dependency checks do not belong here."""
    return {"status": "ok"}

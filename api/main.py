"""HTTP service over the same code as the app. Run: uvicorn api.main:app"""
import json
import logging
from datetime import date
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Path, Query, UploadFile
from pydantic import BaseModel

from retention import service, weekly
from retention.config import OUTPUTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="Customer retention API")

AsOf = Annotated[date | None, Query(description="Score as of this date. Default: newest date in the data")]
Week = Annotated[str, Path(pattern=r"^\d{4}-W\d{2}$")]


def resolve(as_of: date | None) -> pd.Timestamp:
    when = pd.Timestamp(as_of) if as_of else service.latest_date()
    try:
        service.scored(when)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return when


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "newest_date": str(service.latest_date().date())}


@app.get("/overview")
def overview(as_of: AsOf = None) -> dict:
    return service.overview(resolve(as_of))


@app.get("/segments")
def segments(as_of: AsOf = None) -> list[dict]:
    return json.loads(service.segment_table(resolve(as_of)).to_json(orient="records"))


@app.get("/customers/{customer_id}")
def customer(customer_id: int, as_of: AsOf = None) -> dict:
    found = service.customer(customer_id, resolve(as_of))
    if found is None:
        raise HTTPException(404, "No valid purchase by this customer before that date")
    return found


@app.get("/priority")
def priority(as_of: AsOf = None, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
    return json.loads(service.priority_rows(resolve(as_of), limit).to_json(orient="records"))


class WeeklyRequest(BaseModel):
    as_of: date | None = None
    language: Literal["en", "ar"] = "en"


@app.post("/weekly-run")
def weekly_run(request: WeeklyRequest) -> dict:
    """Prepare the week and claim it. `send` is true only for the first call of a week."""
    result = weekly.prepare(resolve(request.as_of), request.language)
    return {"send": weekly.claim(result["week"])} | result


@app.post("/weekly-run/{week}/sent")
def weekly_sent(week: Week) -> dict:
    if not weekly.mark_sent(week):
        raise HTTPException(409, f"Week {week} is '{weekly.status(week)}', expected 'claimed'")
    return {"week": week, "status": "sent"}


@app.post("/mock-crm/weekly-list", tags=["mock"])
def mock_crm(
    week: Annotated[str, Form(pattern=r"^\d{4}-W\d{2}$")],
    summary: Annotated[str, Form()],
    contacts: Annotated[UploadFile, File()],
) -> dict:
    """Stands in for a real CRM or mailing tool. Saves what it receives, rejects repeats."""
    folder = OUTPUTS / "mock_crm" / week
    if folder.exists():
        raise HTTPException(409, f"Week {week} was already received")
    rows = len(pd.read_csv(contacts.file))
    contacts.file.seek(0)
    folder.mkdir(parents=True)
    (folder / "contacts.csv").write_bytes(contacts.file.read())
    (folder / "summary.txt").write_text(summary)
    return {"received": week, "rows": rows}

from __future__ import annotations

import hmac
import os
import re
from typing import Annotated, Any

import requests
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from fastapi.encoders import jsonable_encoder
from starlette.responses import JSONResponse

app = FastAPI(title="BondDate MOEX ISS Relay", docs_url=None, redoc_url=None)
UPSTREAM = "https://iss.moex.com/iss/engines/futures/markets/forts/securities"
TIMEOUT = (5, 20)
ALLOWED_PARAMS = {
    "iss.meta",
    "iss.only",
    "securities.columns",
    "marketdata.columns",
}


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = os.environ.get("RELAY_API_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Relay authentication is not configured")
    supplied = authorization or ""
    if not supplied.startswith("Bearer ") or not hmac.compare_digest(supplied[7:], expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def forward(path: str, params: dict[str, Any] | None = None, xml: bool = False):
    safe_params = {key: value for key, value in (params or {}).items() if key in ALLOWED_PARAMS}
    try:
        upstream = requests.get(
            UPSTREAM + path,
            params=safe_params,
            timeout=TIMEOUT,
            headers={"User-Agent": "BondDate-MOEX-Relay/1.0"},
        )
        upstream.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="MOEX ISS upstream request failed: " + type(exc).__name__) from exc
    if xml:
        return Response(content=upstream.content, media_type="application/xml", status_code=upstream.status_code)
    try:
        return JSONResponse(content=jsonable_encoder(upstream.json()), status_code=upstream.status_code)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="MOEX ISS returned invalid JSON") from exc


@app.get("/health")
def health():
    return {"ok": True, "service": "BondDate MOEX ISS Relay"}


@app.get("/forts/securities", dependencies=[Depends(require_token)])
def forts_securities(iss_meta: str | None = None):
    params = {"iss.meta": iss_meta} if iss_meta is not None else {}
    # Preserve the client's exact ISS query parameters via the explicit endpoint contract.
    from fastapi import Request
    return forward("/" , params, xml=True)


@app.get("/forts/securities/{secid}", dependencies=[Depends(require_token)])
def forts_security(secid: str, request_params: dict[str, Any] | None = None):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", secid):
        raise HTTPException(status_code=400, detail="Invalid SECID")
    return forward("/" + secid + ".json", request_params, xml=False)

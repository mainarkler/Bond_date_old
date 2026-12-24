from __future__ import annotations

import hmac
import os
import re
from typing import Annotated, Any

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import Response, JSONResponse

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


def forward(path: str, params: dict[str, Any], xml: bool = False):
    safe_params = {key: value for key, value in params.items() if key in ALLOWED_PARAMS}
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
        return JSONResponse(content=upstream.json(), status_code=upstream.status_code)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="MOEX ISS returned invalid JSON") from exc


@app.get("/health")
def health():
    return {"ok": True, "service": "BondDate MOEX ISS Relay"}


@app.get("/forts/securities", dependencies=[Depends(require_token)])
def forts_securities(request: Request):
    return forward(".xml", dict(request.query_params), xml=True)


@app.get("/forts/securities/{secid}", dependencies=[Depends(require_token)])
def forts_security(secid: str, request: Request):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", secid):
        raise HTTPException(status_code=400, detail="Invalid SECID")
    return forward("/" + secid + ".json", dict(request.query_params), xml=False)

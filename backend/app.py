"""FastAPI application: lifecycle, error handling and the API routers.

Start with ``uvicorn backend.app:app``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import state
from backend.config import FRONTEND_ORIGINS
from backend.errors import MotionStopped, WorkerError
from backend.api import camera, demos, execute, reference, robot, search, status
from backend.robots.arms import close_robots
from backend.vision.yoloe_remote import YoloeServerError


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    state.camera.close()
    close_robots()


app = FastAPI(title="OneShotRoutine", lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    logging.getLogger(__name__).exception("Unhandled API error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(MotionStopped)
async def motion_stopped(_request: Any, exc: MotionStopped) -> JSONResponse:
    # Stop is a user decision, not a failure; the arm holds its last goal.
    return JSONResponse(status_code=409, content={"detail": str(exc) or "Stopped", "stopped": True})


@app.exception_handler(WorkerError)
async def worker_error(_request: Any, exc: WorkerError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(YoloeServerError)
async def yoloe_server_error(_request: Any, exc: YoloeServerError) -> JSONResponse:
    # Server down or failing: a clear 503 instead of an internal 500.
    return JSONResponse(status_code=503, content={"detail": str(exc)})


app.include_router(status.router)
app.include_router(camera.router)
app.include_router(reference.router)
app.include_router(demos.router)
app.include_router(robot.router)
app.include_router(search.router)
app.include_router(execute.router)

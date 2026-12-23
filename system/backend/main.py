"""FastAPI entrypoint for the Flutter-based Neri client."""

from .main_core import app
from .dinov3_environment import dinov3_environment_router
from .dino_feedback_api import dino_feedback_router
from system.model_sync.integration import wire_model_sync

app.include_router(dinov3_environment_router())
app.include_router(dino_feedback_router())
wire_model_sync(app)

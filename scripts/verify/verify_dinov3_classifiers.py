"""Exercise the desktop installer, model discovery, and inference in an isolated directory."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from system.dinov3.component import install_dinov3_component
from system.dinov3.distribution import DinoV3DistributionClient, DINO_DISTRIBUTION_URL_ENV
from system.dinov3.runtime import load_dinov3_model
from system.model_sync.catalog import discover_models
from system.model_sync.layout import get_model_layout


@contextmanager
def serve(release):
    import uvicorn
    from server.model_distribution.app import create_app
    from server.model_distribution.config import DistributionConfig

    with tempfile.TemporaryDirectory() as state:
        app = create_app(DistributionConfig(
            Path(state), openlist_token="local-test", dinov3_current_root=release,
            requests_per_minute=2000,
        ))
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", access_log=False)
        server = uvicorn.Server(config)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.05)
                if not server.started:
                    raise RuntimeError("Local model service did not start")
                yield f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
            finally:
                server.should_exit = True
                thread.join(10)


def verify(work, runtime, *, seed=None):
    from PIL import Image
    import numpy as np

    res = work / runtime / "res"
    res.mkdir(parents=True, exist_ok=False)
    layout = get_model_layout(res)
    root = layout.dinov3_root
    if seed:
        if not install_dinov3_component(root=root, seed_dir=seed)["healthy"]:
            raise RuntimeError("Invalid upgrade source")
    client = DinoV3DistributionClient(runtime=runtime, current=True, installed_dir=root)
    manifest = client.fetch_manifest()
    changed = [e for e in manifest.files if client.installed_file(e) is None]
    print(runtime, manifest.manifest_id, len(changed), sum(e.size for e in changed), flush=True)
    status = install_dinov3_component(root=root, runtime_choice=runtime)
    if not status["healthy"] or status["resolved_runtime_choice"] != runtime:
        raise RuntimeError(status)
    if any(client.installed_file(e) is None for e in manifest.files):
        raise ValueError("Installed bytes do not match the server snapshot")
    inventory = json.loads((root / "package_inventory.json").read_bytes())
    models = discover_models(layout, "cls")
    if (status["manifest"] != inventory["manifests"][0]
            or sorted(Path(model.path).name for model in models) != sorted(inventory["manifests"])):
        raise ValueError("Unexpected component selection or catalog")
    crop = np.asarray(Image.open(REPO / "res/demo/demo1.png").convert("RGB").resize((224, 224)))
    for model in models:
        loaded = load_dinov3_model(model.path, use_shared_learning=False)
        try:
            prediction = loaded.classifier.classify_event([crop])[0]
            if not math.isfinite(prediction.known_score):
                raise ValueError("Nonfinite model output")
            print(model.name, len(loaded.model.classes), loaded.classifier.encoder.device,
                  round(prediction.known_score, 5), flush=True)
        finally:
            loaded.close()
            del loaded
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-local", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--runtime", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    args = parser.parse_args()
    if args.serve_local:
        with serve(args.serve_local) as origin:
            os.environ[DINO_DISTRIBUTION_URL_ENV] = origin
            for runtime in args.runtime:
                verify(args.work, runtime, seed=args.seed)
    else:
        for runtime in args.runtime:
            verify(args.work, runtime, seed=args.seed)

# Model synchronization deployment

Deployed on 2026-09-08 (Asia/Shanghai) to the authorized Neri server.

The desktop uses `https://myneri.top/api/models/v1`. The model service authenticates
to the loopback OpenList instance and exposes only `/Neri_Data/Model` through the
existing allowlisted manifest protocol. Users do not enter OpenList credentials.
Validated Microsoft HTTPS links are preferred; the server proxy is the fallback.

## Server configuration

- Code: `/opt/neri-models/server/model_distribution`
- Unit: `neri-models.service`, enabled on boot, dedicated `neri-models` user
- Listen address: `127.0.0.1:8002`
- Private environment: `/etc/neri-models.env`, root-owned, mode `0600`
- State and hash cache: `/var/lib/neri-models`, service-owned, mode `0700`
- OpenList: `http://127.0.0.1:5244`, using the existing server-held credential
- Public health: `https://myneri.top/api/models/health`
- Nginx site backup: `/var/backups/neri-models-20260907-164720/myneri.top`

The `/api/models/` location proxies to port 8002 with access logging disabled.
Nginx configuration validation passed before reload. Existing training upload,
OpenList, and website API services remained active.

## Verification

The initial manifest contained two detection models, no classification models,
and `tracker.yaml`. Cold hash generation took 84.32 seconds; the next manifest
request took 5.21 seconds. The client now gives manifest generation up to 900
seconds, matching nginx, while other requests retain their existing timeout.

Loopback verification downloaded `tracker.yaml` through both OneDrive and the
server proxy and matched the manifest byte size and SHA-256. A `bytes=10-19`
proxy request returned exactly 10 bytes with status 206 and the correct
`Content-Range`. Public model, training, and website API health checks returned
HTTP 200 after the route was enabled.

The Windows desktop client then completed a full synchronization into an isolated
temporary model directory: all three files used OneDrive directly, with no proxy
requests. A second synchronization downloaded no files. A separate run forced the
direct connection to fail for `tracker.yaml`; the manager successfully used the
public server proxy and verified the result. Forty automated distribution,
client, manager, and local API tests passed, including anonymous access without
credential disclosure, incomplete listings, short streams, and range handling.

## Rollback

Stop and disable `neri-models.service`, remove only the `/api/models/` location,
run `nginx -t`, then reload nginx. The backup captures the predeployment site;
compare it before restoring so later website changes are not overwritten.
Existing local models remain available when synchronization cannot reach the
service. No OpenList credential is stored in this repository or sent to clients.

## DINOv3 (Neri1.1) component protocol — current

The optional component protocol publishes the exported Neri1.1 package under
`/Neri_Data/Model/DINOv3`. The desktop downloads the recursive tree, verifies
the `.neri.json` contract, checkpoint SHA-256, encoder SHA-256, and official
encoder source tree, then atomically activates `res/model/DINOv3`.

The public manifest is
`https://myneri.top/api/models/v1/dinov3/manifest`; direct capabilities use
`POST /api/models/v1/dinov3/direct`, with the existing proxy endpoint as
fallback. Component installation is separate from ordinary detection and
classification model sync. A healthy component exposes Delete in Environment
Maintenance and is discovered as a NeriCloud classification model.

## Multi-model classifier updates

The desktop installer uses `GET /api/models/v1/dinov3/current/manifest?runtime=cpu`
or `runtime=gpu`. Both use the existing direct capability and ranged proxy routes.
The logical prefixes are `DINOv3/current/cpu/` and `DINOv3/current/gpu/`. Each
package contains its own `package_inventory.json`. The first item in `manifests`
is the default. Prior single-model clients keep the original preview endpoints
and OneDrive mappings. The new packages use the local server proxy and its
existing traffic limits.

In **设置 → 环境维护**, choose the runtime and install the component. For an
installed component, **检查更新** compares the active files to the cloud snapshot
without starting maintenance. Confirming an update reuses files with matching
size and SHA-256 and downloads changed files into staging. Switching runtimes
uses **安装/切换**. The active directory changes only after package validation.
An existing selection is kept if its manifest is still present. Local samples
remain outside the component.

### Publishing

Prepare a clean CPU release under `<release>/cpu` and a matching PyTorch
release under `<release>/gpu`. Use the official preview encoder inventory for
the PyTorch code and weights. Do not copy a desktop runtime state file, user
data, or a learning database into a release.

```powershell
python scripts/distribution/package_dinov3_classifiers.py --cpu <release>/cpu --source <original-model-dir> --preview <verified-gpu-preview> --output <release>/gpu
python scripts/distribution/package_dinov3_cloud_service.py --output <release>/service-bundle.zip
python scripts/distribution/publish_dinov3_classifiers.py --root <release> --check
python scripts/verify/verify_dinov3_classifiers.py --serve-local <release> --work <new-isolated-directory>
```

Upload both directories, the service bundle and `scripts/distribution/publish_dinov3_classifiers.py`
to a versioned staging directory. Compare the publisher script hash and the
fingerprint printed by `--check` with the local values. On the server, from that
directory, an administrator runs the following command.

```sh
sudo python3 -I publish_dinov3_classifiers.py --apply <verified-fingerprint>
```

The publisher sets `NERI_DINOV3_CURRENT_ROOT` in a separate
`60-classifiers.conf` drop-in, restarts `neri-models`, verifies both new
snapshots and compares both preview IDs to their pre-activation values.
It rolls back the drop-in on failure. To restore a previous deployment, use
`sudo python3 -I publish_dinov3_classifiers.py --rollback <backup-directory>`
with the backup path in the deployment receipt. To test production downloads,
run `scripts/verify/verify_dinov3_classifiers.py --work <new-isolated-directory>`
with the desktop Python environment. The optional `--seed` argument accepts a
previous component directory for an upgrade test.

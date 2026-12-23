"""Issue short-lived, fixed-file upload capabilities; keep drive credentials server-side."""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import posixpath
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import unicodedata
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from server.shared import BudgetCounter, OpenListError, openlist_call, write_transaction
from system.transfer_policy import valid_upload_url


class BrokerError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(message)


class OwnedRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    secret: str = Field(min_length=32, max_length=128, pattern=r'^[A-Za-z0-9_-]+$')


class Completion(OwnedRequest):
    revision: int = Field(ge=1, le=2147483647)


class Submission(Completion):
    device_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    device_secret: str = Field(min_length=32, max_length=128, pattern=r'^[A-Za-z0-9_-]+$')
    sample_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    species: list[str] = Field(min_length=1, max_length=8)
    image_bytes: int = Field(ge=1, le=16 * 1024 * 1024)
    annotation_bytes: dict[str, int]
    classes_bytes: dict[str, int]

    @field_validator('species')
    @classmethod
    def safe_species(cls, values):
        if len({unicodedata.normalize('NFC', x).casefold() for x in values}) != len(values):
            raise ValueError('duplicate species')
        for name in values:
            if (not 1 <= len(name) <= 80 or name != name.strip() or name.endswith('.')
                    or re.search(r'[\\/:*?"<>|%\x00-\x1f\x7f]', name) or name in ('.', '..')):
                raise ValueError('invalid species name')
        return values


@dataclass
class BrokerConfig:
    state_dir: Path
    root_path: str = '/Neri_Data/Training'
    openlist_url: str = 'http://127.0.0.1:5244'
    openlist_token: str = ''
    public_url: str = 'https://myneri.top/api/training'
    requests_per_minute: int = 60
    daily_ip_bytes: int = 512 * 1024 * 1024
    daily_total_bytes: int = 2 * 1024 * 1024 * 1024

    @classmethod
    def from_env(cls):
        return cls(Path(os.environ.get('NERI_TRAINING_STATE', '/var/lib/neri-training')),
                   openlist_token=os.environ['NERI_OPENLIST_TOKEN'],
                   daily_ip_bytes=int(os.environ.get('NERI_DAILY_IP_BYTES', 512 * 1024 * 1024)),
                   daily_total_bytes=int(os.environ.get('NERI_DAILY_TOTAL_BYTES', 2 * 1024 ** 3)))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenListDrive:
    def __init__(self, config):
        self.config = config
        self.opener = urllib.request.build_opener(NoRedirect)

    def _call(self, endpoint, body, headers=None, missing_ok=False):
        try:
            return openlist_call(self.config, endpoint, body, headers=headers,
                                 missing_ok=missing_ok, opener=self.opener)
        except OpenListError as exc:
            reason = 'drive_operation_failed' if str(exc) == 'drive_operation_failed' else 'drive_unavailable'
            raise BrokerError(502, reason) from None

    def mkdir(self, path):
        existing = self.stat(path)
        if existing is not None:
            if not existing['is_dir']:
                raise BrokerError(502, 'drive_operation_failed')
            return
        try:
            self._call('mkdir', {'path': path})
        except BrokerError:
            # Other samples can create the same device or species folder.
            existing = self.stat(path)
            if existing is None or not existing['is_dir']:
                raise

    def stat(self, path):
        self._call('list', {'path': posixpath.dirname(path), 'password': '', 'page': 1,
                           'per_page': 1, 'refresh': True}, missing_ok=True)
        value = self._call('get', {'path': path, 'password': ''}, missing_ok=True)
        return None if value is None else {'size': value['size'], 'is_dir': value['is_dir']}

    def create_session(self, path, size):
        result = self._call('get_direct_upload_info', {'path': posixpath.dirname(path),
            'file_name': posixpath.basename(path), 'file_size': size, 'tool': 'HttpDirect'},
            {'File-Path': urllib.parse.quote(path, safe=''), 'Overwrite': 'true'})
        if not valid_upload_url(result.get('upload_url')) or result.get('method', 'PUT') != 'PUT':
            raise BrokerError(502, 'invalid_drive_capability')
        return {'upload_url': result['upload_url'], 'chunk_size': 5242880}

    def delete(self, path):
        if self.stat(path) is not None:
            self._call('remove', {'dir': posixpath.dirname(path), 'names': [posixpath.basename(path)]})

    def cancel(self, url):
        if not valid_upload_url(url):
            raise BrokerError(502, 'invalid_drive_capability')
        try:
            with self.opener.open(urllib.request.Request(url, method='DELETE'), timeout=20):
                pass
        except urllib.error.HTTPError as error:
            if error.code not in (404, 410):
                raise BrokerError(502, 'cancel_failed') from None
        except OSError:
            raise BrokerError(502, 'cancel_failed') from None


_BUDGETS = BudgetCounter('budgets', ('key',), 'amount')


class Broker:
    def __init__(self, config, drive, clock=time.time):
        self.config, self.drive, self.clock = config, drive, clock
        self._last_budget_prune_minute: int = -1
        config.state_dir.mkdir(parents=True, exist_ok=True)
        self.sample_lock_dir = config.state_dir / 'sample-locks'
        self.sample_lock_dir.mkdir(mode=0o700, exist_ok=True)
        self.db_path = config.state_dir / 'broker.sqlite3'
        with self.db() as db:
            db.executescript('''
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY,owner TEXT NOT NULL,
                    latest INTEGER NOT NULL,completed INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL,updated REAL NOT NULL,deleted INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS revisions(id TEXT NOT NULL,rev INTEGER NOT NULL,
                    signature TEXT NOT NULL,targets TEXT NOT NULL,complete INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL,PRIMARY KEY(id,rev));
                CREATE TABLE IF NOT EXISTS pending_removals(id INTEGER PRIMARY KEY,
                    sample_id TEXT NOT NULL,targets TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS pending_removals_sample ON pending_removals(sample_id);
                CREATE TABLE IF NOT EXISTS budgets(key TEXT PRIMARY KEY,amount INTEGER NOT NULL);
            ''')
            columns = {row['name'] for row in db.execute('PRAGMA table_info(samples)')}
            if 'device_id' not in columns:
                db.execute("ALTER TABLE samples ADD COLUMN device_id TEXT NOT NULL DEFAULT ''")
            db.execute('CREATE INDEX IF NOT EXISTS samples_device ON samples(device_id)')
            db.execute('INSERT OR IGNORE INTO settings VALUES (?,?)', ('ip_salt', secrets.token_hex(32)))
            self.salt = db.execute('SELECT value FROM settings WHERE key=?', ('ip_salt',)).fetchone()[0]
        if os.name != 'nt':
            config.state_dir.chmod(0o700)
            self.db_path.chmod(0o600)

    def db(self):
        return write_transaction(self.db_path, timeout=60)

    @contextmanager
    def _sample_lock(self, sample_id, *, blocking=True):
        # Keep the lock file stable so separate processes always lock the same inode.
        filename = hashlib.sha256(sample_id.encode()).hexdigest() + '.lock'
        with (self.sample_lock_dir / filename).open('a+b') as handle:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as error:
                        if error.errno != errno.EACCES:
                            raise
                        if not blocking:
                            raise BlockingIOError(error.errno, error.strerror) from error
                        time.sleep(0.05)
            else:
                import fcntl
                mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
                fcntl.flock(handle.fileno(), mode)
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def owner(secret):
        return hashlib.sha256(secret.encode()).hexdigest()

    def authorize(self, db, sample_id, secret):
        sample = db.execute('SELECT * FROM samples WHERE id=?', (sample_id,)).fetchone()
        if sample is None or not hmac.compare_digest(sample['owner'], self.owner(secret)):
            raise BrokerError(403, 'sample_access_denied')
        return sample

    def budget(self, ip, size=0):
        ip_hash = hmac.new(self.salt.encode(), ip.encode(), hashlib.sha256).hexdigest()
        minute, day = int(self.clock() // 60), int(self.clock() // 86400)
        limits = [(f'm:{minute}:{ip_hash}', 1, self.config.requests_per_minute)]
        if size:
            limits += [(f'd:{day}:{ip_hash}', size, self.config.daily_ip_bytes),
                       (f'd:{day}:total', size, self.config.daily_total_bytes)]
        with self.db() as db:
            for key, amount, limit in limits:
                _BUDGETS.reserve(db, (key,), amount, limit, BrokerError(429, 'training_upload_limit'))
            if minute != self._last_budget_prune_minute:
                db.execute("DELETE FROM budgets WHERE (key LIKE 'm:%' AND CAST(substr(key,3,instr(substr(key,3),':')-1) AS INTEGER)<?) OR (key LIKE 'd:%' AND CAST(substr(key,3,instr(substr(key,3),':')-1) AS INTEGER)<?)", (minute - 2, day - 1))
                self._last_budget_prune_minute = minute

    def _cancel(self, targets):
        for target in targets:
            if target.get('remote_url'):
                self.drive.cancel(target['remote_url'])

    def _remove(self, targets):
        self._cancel(targets)
        for target in targets:
            self.drive.delete(target['path'])

    @staticmethod
    def _retire_revisions(db, revisions):
        for row in revisions:
            db.execute('INSERT INTO pending_removals(sample_id,targets) VALUES (?,?)',
                       (row['id'], row['targets']))
            db.execute('DELETE FROM revisions WHERE id=? AND rev=?', (row['id'], row['rev']))

    def _flush_pending_removals(self, sample_id):
        # The caller holds this sample's lock, including while SQLite is closed.
        with self.db() as db:
            rows = db.execute('SELECT id,targets FROM pending_removals WHERE sample_id=? ORDER BY id',
                              (sample_id,)).fetchall()
        for row in rows:
            self._remove(json.loads(row['targets']))
            with self.db() as db:
                db.execute('DELETE FROM pending_removals WHERE id=?', (row['id'],))

    def _public_targets(self, targets):
        return [{'kind': t['kind'], 'species': t['species'], 'chunk_size': 5242880,
                 'upload_url': t['remote_url'],
                 'cancel_url': self.config.public_url.rstrip('/') + '/v1/uploads/' + t['token']} for t in targets]

    def _persist_targets(self, sample_id, revision, targets):
        with self.db() as db:
            db.execute(
                'UPDATE revisions SET targets=? WHERE id=? AND rev=?',
                (json.dumps(targets), sample_id, revision),
            )

    @staticmethod
    def _validated_sizes(data):
        species = set(data.species)
        if set(data.annotation_bytes) != species or set(data.classes_bytes) != species:
            raise BrokerError(422, 'species_size_map_mismatch')
        annotation = {}
        classes = {}
        for name in data.species:
            try:
                annotation_size = int(data.annotation_bytes[name])
                classes_size = int(data.classes_bytes[name])
            except (TypeError, ValueError, KeyError):
                raise BrokerError(422, 'invalid_yolo_sizes') from None
            if not 0 <= annotation_size <= 1024 * 1024 or not 1 <= classes_size <= 64 * 1024:
                raise BrokerError(422, 'invalid_yolo_sizes')
            annotation[name] = annotation_size
            classes[name] = classes_size
        return annotation, classes

    def create(self, data, ip):
        expected_device = hashlib.sha256(data.device_secret.encode()).hexdigest()[:32]
        if not hmac.compare_digest(data.device_id, expected_device):
            raise BrokerError(403, 'device_access_denied')
        annotation_sizes, classes_sizes = self._validated_sizes(data)
        total = data.image_bytes * len(data.species) + sum(annotation_sizes.values()) + sum(classes_sizes.values())
        self.budget(ip, total)
        signature = json.dumps([
            sorted(data.species), data.image_bytes,
            sorted(annotation_sizes.items()), sorted(classes_sizes.items()),
        ])
        with self._sample_lock(data.sample_id):
            with self.db() as db:
                sample = db.execute('SELECT * FROM samples WHERE id=?', (data.sample_id,)).fetchone()
                if sample:
                    self.authorize(db, data.sample_id, data.secret)
                    if sample['device_id'] and sample['device_id'] != data.device_id:
                        raise BrokerError(403, 'device_access_denied')
                    if data.revision < sample['latest'] or (sample['deleted'] and data.revision <= sample['latest']):
                        raise BrokerError(409, 'stale_revision')
                else:
                    db.execute('INSERT INTO samples(id,owner,latest,created,updated) VALUES (?,?,?,?,?)',
                               (data.sample_id, self.owner(data.secret), data.revision, self.clock(), self.clock()))
                # A legacy sample can be associated only after its private sample
                # secret was verified. Existing target paths remain usable.
                db.execute('UPDATE samples SET device_id=? WHERE id=?', (data.device_id, data.sample_id))
                old = db.execute('SELECT * FROM revisions WHERE id=? AND rev=?', (data.sample_id, data.revision)).fetchone()
                if old and old['signature'] != signature:
                    raise BrokerError(409, 'revision_payload_changed')

            if sample is not None:
                self._flush_pending_removals(data.sample_id)
            response = {'sample_id': data.sample_id, 'revision': data.revision,
                        'device_id': data.device_id, 'targets': []}
            if old and old['complete']:
                return {**response, 'already_complete': True}

            targets = []
            attempt = secrets.token_hex(8)
            device_folder = self.config.root_path.rstrip('/') + '/' + data.device_id
            for species in data.species:
                folder = device_folder + '/' + species
                files = [
                    ('image', '.jpg', data.image_bytes),
                    ('annotation', '.txt', annotation_sizes[species]),
                    ('classes', '.classes.txt', classes_sizes[species]),
                ]
                for kind, suffix, size in files:
                    path = f'{folder}/{data.sample_id}-r{data.revision}-{attempt}{suffix}'
                    targets.append({'kind': kind, 'species': species, 'path': path, 'size': size,
                                    'token': secrets.token_urlsafe(32)})
            with self.db() as db:
                old_revisions = db.execute('SELECT id,rev,targets FROM revisions WHERE id=? AND complete=0',
                                           (data.sample_id,)).fetchall()
                self._retire_revisions(db, old_revisions)
                db.execute('INSERT INTO revisions VALUES (?,?,?,?,0,?)',
                           (data.sample_id, data.revision, signature, json.dumps(targets), self.clock()))
                db.execute('UPDATE samples SET latest=?,updated=?,deleted=0 WHERE id=?', (data.revision, self.clock(), data.sample_id))
            if old_revisions:
                self._flush_pending_removals(data.sample_id)
            ensured_dirs = {device_folder}
            try:
                self.drive.mkdir(device_folder)
                for target in targets:
                    parent_dir = posixpath.dirname(target['path'])
                    if parent_dir not in ensured_dirs:
                        self.drive.mkdir(parent_dir)
                        ensured_dirs.add(parent_dir)
                    capability = self.drive.create_session(target['path'], target['size'])
                    if not valid_upload_url(capability.get('upload_url')):
                        raise BrokerError(502, 'invalid_drive_capability')
                    target['remote_url'] = capability['upload_url']
            except BaseException:
                if any('remote_url' in target for target in targets):
                    try:
                        self._persist_targets(data.sample_id, data.revision, targets)
                    except Exception:
                        pass
                raise
            try:
                self._persist_targets(data.sample_id, data.revision, targets)
            except BaseException:
                try:
                    self._cancel(targets)
                except Exception:
                    pass
                raise
            response['targets'] = self._public_targets(targets)
            return response

    def cancel_upload(self, token, ip):
        self.budget(ip)
        if not re.fullmatch(r'[A-Za-z0-9_-]{43}', token):
            raise BrokerError(403, 'upload_access_denied')
        with self.db() as db:
            row = db.execute('SELECT id,rev FROM revisions WHERE complete=0 AND instr(targets,?)>0',
                             (token,)).fetchone()
        if row is None:
            raise BrokerError(403, 'upload_access_denied')
        row_id, row_rev = row['id'], row['rev']
        with self._sample_lock(row_id):
            with self.db() as db:
                row = db.execute('SELECT targets FROM revisions WHERE id=? AND rev=? AND complete=0',
                                 (row_id, row_rev)).fetchone()
                if row is None:
                    raise BrokerError(403, 'upload_access_denied')
                targets = json.loads(row['targets'])
                if not any(hmac.compare_digest(t['token'], token) for t in targets):
                    raise BrokerError(403, 'upload_access_denied')
            self._remove(targets)
            with self.db() as db:
                db.execute('DELETE FROM revisions WHERE id=? AND rev=?', (row_id, row_rev))
        return {'status': 'cancelled'}

    def complete(self, sample_id, revision, secret, ip):
        self.budget(ip)
        # Authenticate before creating a lock file for a caller-supplied ID.
        with self.db() as db:
            self.authorize(db, sample_id, secret)
        with self._sample_lock(sample_id):
            with self.db() as db:
                sample = self.authorize(db, sample_id, secret)
                row = db.execute('SELECT * FROM revisions WHERE id=? AND rev=?', (sample_id, revision)).fetchone()
                if sample['deleted'] or sample['latest'] != revision or row is None:
                    raise BrokerError(409, 'stale_revision')
                targets = json.loads(row['targets'])
            for target in targets:
                value = self.drive.stat(target['path'])
                if value is None or value['is_dir']:
                    raise BrokerError(409, 'upload_incomplete')
                if value['size'] != target['size']:
                    self._remove(targets)
                    with self.db() as db:
                        db.execute('DELETE FROM revisions WHERE id=? AND rev=?', (sample_id, revision))
                    raise BrokerError(413, 'uploaded_size_mismatch')
            with self.db() as db:
                old_revisions = db.execute('SELECT id,rev,targets FROM revisions WHERE id=? AND rev<>?',
                                           (sample_id, revision)).fetchall()
                self._retire_revisions(db, old_revisions)
                db.execute('UPDATE revisions SET complete=1 WHERE id=? AND rev=?', (sample_id, revision))
                db.execute('UPDATE samples SET completed=?,updated=? WHERE id=?', (revision, self.clock(), sample_id))
            self._flush_pending_removals(sample_id)
            return {'status': 'complete'}

    def delete(self, sample_id, secret, ip):
        self.budget(ip)
        with self.db() as db:
            self.authorize(db, sample_id, secret)
        with self._sample_lock(sample_id):
            with self.db() as db:
                self.authorize(db, sample_id, secret)
                revisions = db.execute('SELECT id,rev,targets FROM revisions WHERE id=?', (sample_id,)).fetchall()
                self._retire_revisions(db, revisions)
                db.execute('UPDATE samples SET deleted=1,completed=0,updated=? WHERE id=?', (self.clock(), sample_id))
            self._flush_pending_removals(sample_id)
        return {'status': 'deleted'}

    def cleanup(self):
        now = self.clock()
        cutoff = (now - 1200, now - 365 * 86400)
        expired_condition = '(complete=0 AND created<?) OR created<?'
        with self.db() as db:
            candidates = db.execute(
                f'SELECT id FROM revisions WHERE {expired_condition} '
                'UNION SELECT sample_id FROM pending_removals ORDER BY id',
                cutoff,
            ).fetchall()
        for candidate in candidates:
            sample_id = candidate['id']
            try:
                with self._sample_lock(sample_id, blocking=False):
                    with self.db() as db:
                        expired = db.execute(
                            f'SELECT id,rev,targets FROM revisions WHERE id=? AND ({expired_condition})',
                            (sample_id, *cutoff),
                        ).fetchall()
                        self._retire_revisions(db, expired)
                        db.executemany('UPDATE samples SET completed=0 WHERE id=? AND completed=?',
                                       [(row['id'], row['rev']) for row in expired])
                    self._flush_pending_removals(sample_id)
            except (BlockingIOError, BrokerError):
                # Busy samples and failed remote removals are retried by the next sweep.
                continue


def create_app(config=None, drive=None):
    config = config or BrokerConfig.from_env()
    broker = Broker(config, drive or OpenListDrive(config))
    stop = threading.Event()

    def clean_loop():
        while not stop.is_set():
            try:
                broker.cleanup()
            except Exception:
                pass
            stop.wait(300)

    @asynccontextmanager
    async def lifespan(app):
        worker = threading.Thread(target=clean_loop, name='training-retention', daemon=True)
        worker.start()
        yield
        stop.set()
        worker.join(timeout=2)

    app = FastAPI(title='Neri training upload', docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.exception_handler(BrokerError)
    async def broker_error(request, error):
        return JSONResponse({'error': error.message}, status_code=error.status)

    @app.middleware('http')
    async def native_only(request, call_next):
        if request.headers.get('origin'):
            return JSONResponse({'error': 'native_client_required'}, status_code=403)
        return await call_next(request)

    def client_ip(request):
        peer = request.client.host if request.client else 'unknown'
        return request.headers.get('x-real-ip', peer) if peer in ('127.0.0.1', '::1') else peer

    @app.get('/health')
    def health():
        return {'status': 'ok', 'schema_version': 3}

    @app.post('/v1/submissions')
    def create(data: Submission, request: Request):
        return broker.create(data, client_ip(request))

    @app.delete('/v1/uploads/{token}')
    def cancel_upload(token: str, request: Request):
        return broker.cancel_upload(token, client_ip(request))

    @app.post('/v1/submissions/{sample_id}/complete')
    def complete(sample_id: str, data: Completion, request: Request):
        return broker.complete(sample_id, data.revision, data.secret, client_ip(request))

    @app.delete('/v1/submissions/{sample_id}')
    def delete(sample_id: str, data: OwnedRequest, request: Request):
        return broker.delete(sample_id, data.secret, client_ip(request))

    return app

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import publish as bot


class ReleasePolicy(unittest.TestCase):
    def setUp(self):
        self.sha = "abcdef" + "a" * 34
        self.build = dict(id=123, run_number=45, head_sha=self.sha, head_branch="nightly",
                          head_repository=dict(full_name=bot.REPO),
                          repository=dict(full_name=bot.REPO, id=1), event="push",
                          path=".github/workflows/" + bot.BUILD, status="completed",
                          conclusion="success")
        self.perf = dict(self.build, id=124, run_number=12, path=".github/workflows/" + bot.PERF)
        self.artifact = dict(name="Neri_v3.1.3_alpha1_x64_lite", size_in_bytes=100,
                             digest="sha256:" + "e" * 64, id=999, expired=False,
                             workflow_run=dict(id=123, repository_id=1,
                                               head_repository_id=1, head_sha=self.sha))
        self.notes = "连续审核"
        self.c = bot.Candidate("3.1.3-alpha1", self.notes, self.build, self.perf, self.artifact)
        self.changelog = ("# Neri\n\n## ✨ Neri 3.1.3-alpha1 更新日志 (2026.12.27)\n\n"
                          "连续审核\n\n---\n\n## 旧版\n旧内容")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def make_zip(self, code="abcdef", extra=None):
        path = self.directory / self.c.filename
        with zipfile.ZipFile(path, "w") as z:
            for file in ("Neri.exe", "data/app.so", "toolkit/python.exe", "flutter_windows.dll"):
                z.writestr("Neri/" + file, b"payload")
            z.writestr("Neri/system/version.py",
                       f'BASE_VERSION = "3.1.3-alpha1"\nDEFAULT_BUILD_CODE = "{code}"\n'
                       'DEFAULT_BUILD_NUMBER = 45\n')
            z.writestr("Neri/res/demo/README_Update.md", self.changelog.replace("\n", "\r\n"))
            if extra:
                z.writestr(extra, b"unexpected")
        self.artifact.update(digest="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
                             size_in_bytes=path.stat().st_size)
        return path

    def test_version_and_release_notes(self):
        self.assertEqual(bot.metadata("version: 3.1.3-alpha1+1552",
                                     'BASE_VERSION = "3.1.3-alpha1"', self.changelog),
                         ("3.1.3-alpha1", self.notes))
        self.assertEqual(self.c.tag, "v3.1.3-alpha1(abcdef)")
        self.assertTrue(self.c.preview)
        self.assertEqual(self.c.filename, self.artifact["name"] + ".zip")
        for invalid in ("", "3.1.3-foo", "3.1-alpha1", "3.1.3\nother"):
            with self.assertRaises(ValueError):
                bot.version_key(invalid)
        for key in ("3.1.3", "3.1.4-beta2"):
            with self.assertRaises(ValueError):
                bot.release_notes(self.changelog, key)
        with self.assertRaises(ValueError):
            bot.metadata("version: 3.1.3-alpha1+1552", 'BASE_VERSION = "3.1.2"', self.changelog)

    def test_order_matches_updater(self):
        versions = ["3.1.3-alpha2", "3.1.3-alpha10", "3.1.3-beta1", "3.1.3-rc1", "3.1.3", "3.2.0-alpha1"]
        self.assertEqual(sorted(reversed(versions), key=bot.version_key), versions)
        self.assertEqual(bot.version_key("3.1.3-release"), bot.version_key("3.1.3"))

    def test_never_republish_same_version_or_downgrade(self):
        for tag in ("v3.1.3-alpha1(123456)", "v3.1.3-alpha1", "v3.1.4", "v3.1.3-beta1"):
            allowed, _ = bot.existing(self.c, [dict(tag_name=tag, draft=False)])
            self.assertFalse(allowed)
        draft = dict(tag_name=self.c.tag, draft=True, target_commitish=self.sha,
                     body=self.c.description())
        self.assertEqual(bot.existing(self.c, [draft]), (True, draft))
        with self.assertRaises(ValueError):
            bot.existing(self.c, [dict(draft, target_commitish="other")])

    def jobs(self, workflow):
        return [dict(name=name, conclusion="success",
                     steps=[dict(name=s, conclusion="success") for s in required])
                for name, required in bot.CHECKS[workflow].items()]

    def test_workflow_provenance_and_required_steps(self):
        for workflow, run in [(bot.BUILD, self.build), (bot.PERF, self.perf)]:
            jobs = self.jobs(workflow)
            bot.verify_run(run, workflow, self.sha, jobs)
            for change in (dict(event="pull_request"), dict(head_branch="dev"),
                           dict(head_sha="other"), dict(conclusion="failure"),
                           dict(head_repository=dict(full_name="someone/Neri"))):
                with self.assertRaises(ValueError):
                    bot.verify_run({**run, **change}, workflow, self.sha, jobs)
            jobs[0]["steps"][0]["conclusion"] = "skipped"
            with self.assertRaises(ValueError):
                bot.verify_run(run, workflow, self.sha, jobs)

    def test_artifact_binding(self):
        bot.artifact_for(self.build, [self.artifact], self.c.version)
        for items in ([], [self.artifact] * 2, [dict(self.artifact, expired=True)],
                      [dict(self.artifact, digest=None)],
                      [dict(self.artifact, workflow_run=dict(self.artifact["workflow_run"], id=9))]):
            with self.assertRaises(ValueError):
                bot.artifact_for(self.build, items, self.c.version)

    def test_checksum_and_contents(self):
        path = self.make_zip()
        package, checksum = bot.prepare(self.c, self.directory)
        self.assertEqual(package, path)
        self.assertEqual(checksum.read_text(), f"{bot.sha256(path)}  {path.name}\n")
        path.write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            bot.verify_zip(self.c, path)
        for kwargs in [dict(code="fedcba"), dict(extra="Neri/../bad"), dict(extra="other/file"),
                       dict(extra="Neri/neri.exe")]:
            with self.assertRaises(ValueError):
                bot.verify_zip(self.c, self.make_zip(**kwargs))

    def test_stable_requires_manual_confirmation(self):
        def api(path):
            if path == "git/ref/heads/nightly":
                return {"object": {"sha": self.sha}}
            if path.startswith("actions/workflows/"):
                return {"workflow_runs": [self.build if bot.BUILD in path else self.perf]}
            if "/jobs?" in path:
                return {"jobs": self.jobs(bot.BUILD if "/123/" in path else bot.PERF)}
            if "/artifacts?" in path:
                return {"artifacts": [self.artifact]}
            return self.build

        self.artifact["name"] = "Neri_v3.1.3_release_x64_lite"
        with patch.object(bot, "api", side_effect=api), patch.object(bot, "source", return_value=""), \
                patch.object(bot, "metadata", return_value=("3.1.3", "notes")):
            self.assertIsNone(bot.eligible(123, ""))
            with self.assertRaises(ValueError):
                bot.eligible(123, "3.1.2")
            self.assertFalse(bot.eligible(123, "3.1.3").preview)

    def test_upload_checksums_before_publication_and_resume(self):
        self.make_zip()
        files = bot.prepare(self.c, self.directory)
        assets = [dict(name=p.name, state="uploaded", size=p.stat().st_size,
                       digest="sha256:" + bot.sha256(p)) for p in files]
        draft = dict(id=1234, tag_name=self.c.tag, target_commitish=self.sha, body=self.c.description(),
                     draft=True, prerelease=True, assets=assets[:1])
        published = []
        staged = dict(draft, assets=[dict(assets[0], digest="wrong"), assets[1]])

        def api(path, method="GET", body=None):
            if path.startswith("git/matching-refs/"):
                return []
            if path.startswith("git/ref/"):
                return {"object": {"sha": self.sha}}
            if method == "PATCH":
                published.append(body)
                return dict(staged, draft=False, html_url="test")
            return staged

        with patch.object(bot, "api", side_effect=api), patch.object(bot, "gh") as upload, \
                patch.object(bot, "releases", return_value=[draft]):
            with self.assertRaises(ValueError):
                bot.publish(self.c, files)
            self.assertEqual(published, [])
            staged["assets"] = assets
            bot.publish(self.c, files)
            upload.assert_called_with("release", "upload", self.c.tag, str(files[1]), "--repo", bot.REPO)
            self.assertEqual(published, [{"draft": False, "prerelease": True, "make_latest": "false"}])

import unittest
from pathlib import Path

from system.model_sync.layout import get_model_layout, migrate_legacy_layout
from system.version import BASE_VERSION, DEFAULT_BUILD_NUMBER, format_app_version, format_pubspec_version


class ReleaseContractTests(unittest.TestCase):
    def test_local_windows_release_and_package_guard_the_app_engine(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        configure = (scripts / "configure_windows_product.ps1").read_text(encoding="utf-8")
        hook = scripts / "neri_windows_engine.cmake"
        self.assertIn(hook.name, configure)
        cmake = hook.read_text(encoding="utf-8")
        self.assertIn('CMAKE_INSTALL_CONFIG_NAME STREQUAL \\"Release\\"', cmake)
        self.assertIn('${INSTALL_BUNDLE_LIB_DIR}/flutter_windows.dll', cmake)
        self.assertNotIn('${FLUTTER_LIBRARY}', cmake)
        for source in (cmake, (scripts / "package_windows.ps1").read_text(encoding="utf-8")):
            self.assertIn("flutter_accessibility_hotfix.py", source)

    def test_nightly_version_is_3_1_2_alpha1_with_valid_build_number(self):
        self.assertEqual(BASE_VERSION, "3.1.2-alpha1")
        self.assertEqual(format_app_version("abc123"), "3.1.2_alpha1(abc123)")
        self.assertEqual(format_pubspec_version(646), "3.1.2-alpha1+646")
        self.assertGreaterEqual(DEFAULT_BUILD_NUMBER, 1)
        self.assertLessEqual(DEFAULT_BUILD_NUMBER, 65535)

    def test_repository_tracks_lowercase_model_directory(self):
        resource_root = Path(__file__).resolve().parents[1] / "res"
        directory_names = {child.name for child in resource_root.iterdir() if child.is_dir()}
        self.assertIn("model", directory_names)
        self.assertNotIn("Model", directory_names)

    def test_canonical_local_model_root_is_lowercase_model(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            layout = get_model_layout(Path(tmp))
            self.assertEqual(layout.root.name, "model")
            self.assertEqual(layout.detect_user, Path(tmp).resolve() / "model" / "detect" / "user")
            self.assertEqual(layout.cls_sync, Path(tmp).resolve() / "model" / "cls" / "sync")
            self.assertEqual(layout.tracker, Path(tmp).resolve() / "model" / "tracker.yaml")

    def test_flat_legacy_lowercase_model_is_migrated_in_place(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            resource_root = Path(tmp)
            legacy_root = resource_root / "model"
            legacy_root.mkdir(parents=True)
            (legacy_root / "legacy.pt").write_bytes(b"legacy")
            (legacy_root / "tracker.yaml").write_text("tracker_type: botsort\n", encoding="utf-8")

            report = migrate_legacy_layout(resource_root)
            layout = get_model_layout(resource_root)

            self.assertGreaterEqual(report.moved, 1)
            self.assertEqual((layout.detect_user / "legacy.pt").read_bytes(), b"legacy")
            self.assertTrue(layout.tracker.is_file())


if __name__ == "__main__":
    unittest.main()

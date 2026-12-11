"""
SignSpeak — Python Pipeline Unit Tests (stdlib unittest)
Run: python3 -m unittest discover -s python_pipeline -p "test_*.py" -v
"""

import json
import unittest
from pathlib import Path

from pipeline_utils import (
    FEATURE_SET_GEOM_V1,
    MIN_DYNAMIC_SAMPLES_PER_CLASS,
    SINGLE_HAND_DIM,
    TWO_HAND_DIM,
    TWO_HAND_ENGINEERED_DIM,
    analyze_detection_rate_warnings,
    analyze_two_hand_detection_warnings,
    append_engineered_hand_features,
    build_evaluation_manifest,
    check_dynamic_samples_threshold,
    compute_tfjs_model_content_hash,
    correct_landmarks_for_aspect_ratio,
    mirror_engineered_feature_vector,
    mirror_two_hand_feature_vector,
    normalize_two_hand_frame,
    three_way_split_indices,
)
from apply_signer_review import (
    SignerReviewError,
    apply_review_csv,
    apply_review_rows,
    validate_isl_vocabulary_config,
)


def make_hand_vec(x_sign: float, y_base: float, z_base: float) -> list[float]:
    vec = [0.0] * SINGLE_HAND_DIM
    for i in range(1, 21):
        vec[i * 3] = x_sign * (0.05 * i)
        vec[i * 3 + 1] = y_base - 0.02 * i
        vec[i * 3 + 2] = z_base + 0.005 * i
    return vec


class TestSignSpeakPipelineUtils(unittest.TestCase):
    def test_mirror_two_hand_swaps_slots_and_negates_x(self) -> None:
        left_hand = make_hand_vec(1.0, -0.2, 0.01)
        right_hand = make_hand_vec(-0.6, -0.5, -0.02)
        combined = left_hand + right_hand

        mirrored = mirror_two_hand_feature_vector(combined, language="ASL", label="Help")
        self.assertEqual(len(mirrored), TWO_HAND_DIM)

        # Slot 0 of mirrored must equal right_hand with negated x
        for i in range(1, 21):
            self.assertAlmostEqual(mirrored[i * 3], -right_hand[i * 3], places=6)
            self.assertAlmostEqual(mirrored[i * 3 + 1], right_hand[i * 3 + 1], places=6)
            self.assertAlmostEqual(mirrored[i * 3 + 2], right_hand[i * 3 + 2], places=6)
            # Slot 1 of mirrored must equal left_hand with negated x
            self.assertAlmostEqual(mirrored[SINGLE_HAND_DIM + i * 3], -left_hand[i * 3], places=6)
            self.assertAlmostEqual(mirrored[SINGLE_HAND_DIM + i * 3 + 1], left_hand[i * 3 + 1], places=6)
            self.assertAlmostEqual(mirrored[SINGLE_HAND_DIM + i * 3 + 2], left_hand[i * 3 + 2], places=6)

        # Wrists remain at origin
        self.assertEqual(mirrored[0:3], [0.0, 0.0, 0.0])
        self.assertEqual(mirrored[SINGLE_HAND_DIM : SINGLE_HAND_DIM + 3], [0.0, 0.0, 0.0])

    def test_mirror_single_hand_preserves_zero_padding_and_isl_opt_in(self) -> None:
        single = make_hand_vec(1.0, -0.3, 0.01) + [0.0] * SINGLE_HAND_DIM
        mirrored = mirror_two_hand_feature_vector(single, language="ASL", label="A")
        self.assertTrue(all(v == 0.0 for v in mirrored[SINGLE_HAND_DIM:]))
        self.assertAlmostEqual(mirrored[3], -single[3], places=6)

        # ISL mirroring disabled by default unless label is explicitly allowlisted
        isl_default = mirror_two_hand_feature_vector(single, language="ISL", label="A")
        self.assertEqual(isl_default, single)

        isl_allowed = mirror_two_hand_feature_vector(
            single, language="ISL", label="A", allow_isl_mirror_labels={"A"}
        )
        self.assertAlmostEqual(isl_allowed[3], -single[3], places=6)

    def test_three_way_signer_held_out_split_is_disjoint(self) -> None:
        labels = []
        signers = []
        for s_idx in range(10):
            for lbl in ["A", "B", "C"]:
                for _ in range(4):
                    labels.append(lbl)
                    signers.append(f"signer_{s_idx:02d}")

        res = three_way_split_indices(labels, signers, origin="external", seed=42)
        self.assertTrue(res["held_out_by_signer"])
        self.assertEqual(res["split_method"], "signer-held-out-3way")

        tr_signers = {signers[i] for i in res["train_idx"]}
        val_signers = {signers[i] for i in res["val_idx"]}
        test_signers = {signers[i] for i in res["test_idx"]}
        self.assertTrue(tr_signers and val_signers and test_signers)
        self.assertEqual(tr_signers & val_signers, set())
        self.assertEqual(tr_signers & test_signers, set())
        self.assertEqual(val_signers & test_signers, set())
        self.assertEqual(
            len(res["train_idx"]) + len(res["val_idx"]) + len(res["test_idx"]),
            len(labels),
        )

    def test_missing_signer_ids_marked_not_signer_held_out(self) -> None:
        labels = ["A"] * 12 + ["B"] * 12
        signers = ["unknown"] * len(labels)
        res = three_way_split_indices(labels, signers, origin="external", seed=42)
        self.assertFalse(res["held_out_by_signer"])
        self.assertEqual(res["split_method"], "random-not-signer-held-out")
        self.assertEqual(res["splits"]["testSigners"], 0)
        self.assertTrue(any("not signer-held-out" in w.lower() or "heldoutbysigner=false" in w.lower() for w in res["warnings"]))

    def test_teach_single_signer_splits_strictly_by_session_and_never_held_out_by_signer(self) -> None:
        labels = []
        signers = []
        sessions = []
        for sess_idx in range(4):
            for lbl in ["Coffee", "Water"]:
                for _ in range(10):  # burst of 10 near-duplicate frames per session
                    labels.append(lbl)
                    signers.append("local-signer-1")
                    sessions.append(f"session-{sess_idx}")

        res = three_way_split_indices(
            labels, signers, sessions, origin="teach-tab-single-signer", seed=42
        )
        self.assertFalse(res["held_out_by_signer"])
        self.assertEqual(res["split_method"], "session-held-out-single-signer")

        tr_sess = {sessions[i] for i in res["train_idx"]}
        val_sess = {sessions[i] for i in res["val_idx"]}
        te_sess = {sessions[i] for i in res["test_idx"]}
        self.assertEqual(tr_sess & val_sess, set())
        self.assertEqual(tr_sess & te_sess, set())
        self.assertEqual(val_sess & te_sess, set())

        # Fewer than 3 sessions must raise instead of leaking burst frames across splits
        with self.assertRaises(ValueError):
            three_way_split_indices(
                ["A"] * 20,
                ["local-signer-1"] * 20,
                ["session-0"] * 10 + ["session-1"] * 10,
                origin="teach-tab-single-signer",
            )

    def test_dynamic_samples_threshold_refuses_below_minimum(self) -> None:
        below = ["Hello"] * (MIN_DYNAMIC_SAMPLES_PER_CLASS - 1) + ["Yes"] * MIN_DYNAMIC_SAMPLES_PER_CLASS
        ok, _, deficits, err = check_dynamic_samples_threshold(below)
        self.assertFalse(ok)
        self.assertIn("Hello", deficits)
        self.assertIsNotNone(err)

        valid = ["Hello"] * MIN_DYNAMIC_SAMPLES_PER_CLASS + ["Yes"] * MIN_DYNAMIC_SAMPLES_PER_CLASS
        ok2, counts, deficits2, err2 = check_dynamic_samples_threshold(valid)
        self.assertTrue(ok2)
        self.assertEqual(counts["Hello"], MIN_DYNAMIC_SAMPLES_PER_CLASS)
        self.assertEqual(deficits2, {})
        self.assertIsNone(err2)

    def test_bundled_model_sha256_matches_metadata_content_hash(self) -> None:
        model_dir = Path(__file__).resolve().parent.parent / "public" / "models" / "asl-static-v5"
        meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        eval_manifest = json.loads((model_dir / "evaluation.json").read_text(encoding="utf-8"))
        computed = compute_tfjs_model_content_hash(model_dir)
        self.assertEqual(computed, meta["contentHash"])
        self.assertEqual(computed, eval_manifest["modelContentHash"])
        self.assertEqual(meta["version"], "5.0.0")
        self.assertEqual(meta["featureSetVersion"], "geom-v1")
        self.assertEqual(meta["inputDim"], 164)
        self.assertEqual(meta["trainedOn"], "real-dataset")
        self.assertTrue(meta["experimental"])
        self.assertEqual(eval_manifest["featureSetVersion"], "geom-v1")
        self.assertTrue(eval_manifest["testSetPreviouslyInspected"])
        self.assertTrue(eval_manifest["heldOutBySigner"])
        self.assertFalse(eval_manifest["dataset"]["isSynthetic"])
        self.assertGreaterEqual(eval_manifest["splits"]["testSigners"], 2)
        self.assertIn("crossValidation", eval_manifest)
        self.assertIn("crossDatasetEvaluations", eval_manifest)
        self.assertEqual(len(eval_manifest["labels"]), 24)
        self.assertNotIn("J", eval_manifest["labels"])
        self.assertNotIn("Z", eval_manifest["labels"])
        self.assertNotIn("validationAccuracy", meta)

        # Retired asl-static-v4 must never ship active weights or model.json
        retired_v4 = Path(__file__).resolve().parent.parent / "public" / "models" / "asl-static-v4"
        self.assertFalse((retired_v4 / "model.json").exists())
        self.assertFalse((retired_v4 / "weights.bin").exists())

    def test_detection_rate_warnings_and_manifest_builder(self) -> None:
        det = {
            "A": {"totalImages": 100, "detected": 70, "failed": 30, "rate": 0.70},
            "B": {"totalImages": 100, "detected": 98, "failed": 2, "rate": 0.98},
        }
        warns = analyze_detection_rate_warnings(det)
        self.assertTrue(any("70.0%" in w for w in warns))
        self.assertTrue(any("spread" in w.lower() for w in warns))

        manifest = build_evaluation_manifest(
            model_version="2.0.0",
            model_content_hash="a" * 64,
            dataset_name="test-ds",
            dataset_version="1.0",
            dataset_license="CC-BY-4.0",
            dataset_source="teach-tab-single-signer",
            is_synthetic=False,
            splits={"trainSigners": 1, "valSigners": 0, "testSigners": 0, "trainSamples": 10, "valSamples": 5, "testSamples": 5},
            held_out_by_signer=True,  # Must be forced False because source == teach-tab-single-signer
            split_method="session-held-out-single-signer",
            random_seed=42,
            evaluated_at="2026-12-03T00:00:00Z",
            labels=["A", "B"],
            overall_test_accuracy=0.85,
            per_class_accuracy={"A": 0.8, "B": 0.9},
            confusion_matrix=[[4, 1], [0, 5]],
            per_class_detection_rate=det,
            warnings=warns,
        )
        self.assertFalse(manifest["heldOutBySigner"])

    def test_isl_config_enforces_mirroring_off_and_static_z(self) -> None:
        cfg_path = Path(__file__).resolve().parent / "config_isl.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["language"], "ISL")
        self.assertEqual(cfg["excluded_dynamic_labels"], ["J"])
        self.assertEqual(cfg["export_dir"], "../public/models/isl-static-v1")
        self.assertFalse(cfg["augmentation"]["horizontal_mirror"])
        self.assertEqual(cfg["augmentation"]["isl_mirror_allowed_labels"], [])

        # Verify active bundled ISL dynamic word model (INCLUDE-50, 50 words, heldOutBySigner=False)
        isl_dyn_dir = Path(__file__).resolve().parent.parent / "public" / "models" / "isl-dynamic-v2"
        isl_dyn_meta = json.loads((isl_dyn_dir / "metadata.json").read_text(encoding="utf-8"))
        isl_dyn_eval = json.loads((isl_dyn_dir / "evaluation.json").read_text(encoding="utf-8"))
        isl_dyn_hash = compute_tfjs_model_content_hash(isl_dyn_dir)
        self.assertEqual(isl_dyn_hash, isl_dyn_meta["contentHash"])
        self.assertEqual(isl_dyn_hash, isl_dyn_eval["modelContentHash"])
        self.assertEqual(isl_dyn_meta["version"], "2.0.0")
        self.assertEqual(len(isl_dyn_meta["labels"]), 50)
        self.assertFalse(isl_dyn_eval["heldOutBySigner"])
        self.assertEqual(isl_dyn_meta["mode"], "dynamic")
        self.assertEqual(isl_dyn_meta["sequenceLength"], 30)

        # Retired isl-dynamic-v1 must remain historical record only (no active model.json or weights.bin)
        retired_v1 = Path(__file__).resolve().parent.parent / "public" / "models" / "isl-dynamic-v1"
        self.assertFalse((retired_v1 / "model.json").exists())
        self.assertFalse((retired_v1 / "weights.bin").exists())

    def test_isl_static_v1_metadata_when_present(self) -> None:
        isl_static_dir = Path(__file__).resolve().parent.parent / "public" / "models" / "isl-static-v1"
        if not (isl_static_dir / "model.json").exists():
            self.skipTest("isl-static-v1 model files are absent (optional ISL fingerspelling disabled by default)")
        isl_static_meta = json.loads((isl_static_dir / "metadata.json").read_text(encoding="utf-8"))
        isl_static_eval = json.loads((isl_static_dir / "evaluation.json").read_text(encoding="utf-8"))
        isl_static_hash = compute_tfjs_model_content_hash(isl_static_dir)
        self.assertEqual(isl_static_hash, isl_static_meta["contentHash"])
        self.assertEqual(isl_static_hash, isl_static_eval["modelContentHash"])
        self.assertEqual(len(isl_static_meta["labels"]), 25)
        self.assertNotIn("J", isl_static_meta["labels"])
        self.assertFalse(isl_static_eval["heldOutBySigner"])
        self.assertEqual(isl_static_eval["dataLimitationLabel"], "very-limited")

    def test_two_hand_detection_warnings_flags_occluded_isl_classes_only(self) -> None:
        det = {
            "A": {"totalImages": 100, "detected": 95, "failed": 5, "rate": 0.95, "twoHandDetected": 52, "twoHandRate": 0.5474},
            "B": {"totalImages": 100, "detected": 96, "failed": 4, "rate": 0.96, "twoHandDetected": 90, "twoHandRate": 0.9375},
            "C": {"totalImages": 100, "detected": 98, "failed": 2, "rate": 0.98, "twoHandDetected": 2, "twoHandRate": 0.0204},
        }
        warns = analyze_two_hand_detection_warnings(det)
        self.assertEqual(len(warns), 1)
        self.assertIn("A (54.7%)", warns[0])
        self.assertNotIn("C (", warns[0])
        self.assertNotIn("B (", warns[0])

    def test_geom_v1_parity_fixture_and_mirror_consistency(self) -> None:
        from pipeline_utils import (
            HAND_GEOM_DIM,
            SIGNED_LATERAL_GEOM_INDICES,
            TWO_HAND_ENGINEERED_DIM,
            append_engineered_hand_features,
            extract_engineered_hand_features,
            mirror_engineered_feature_vector,
        )

        fixture_path = Path(__file__).resolve().parent / "fixtures" / "geom_v1_parity_fixture.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.assertEqual(fixture["featureSetVersion"], "geom-v1")
        self.assertEqual(fixture["handGeomDim"], HAND_GEOM_DIM)
        self.assertGreaterEqual(len(fixture["cases"]), 8)

        for case in fixture["cases"]:
            vec126 = case["input126"]
            expected_geom = case["expectedGeom38"]
            expected_mirrored_geom = case["expectedMirroredGeom38"]

            actual_geom = extract_engineered_hand_features(vec126)
            self.assertEqual(len(actual_geom), HAND_GEOM_DIM * 2)
            for a, b in zip(actual_geom, expected_geom):
                self.assertAlmostEqual(a, b, delta=1e-5, msg=f"Parity mismatch in {case['name']}")

            # Mirroring 126-dim landmarks then recomputing geom MUST match direct 164-dim mirror
            full164 = append_engineered_hand_features(vec126)
            self.assertEqual(len(full164), TWO_HAND_ENGINEERED_DIM)
            mirrored_from_lm = append_engineered_hand_features(
                mirror_two_hand_feature_vector(vec126, language="ASL")
            )
            mirrored_direct = mirror_engineered_feature_vector(full164, language="ASL")
            for a, b in zip(mirrored_from_lm, mirrored_direct):
                self.assertAlmostEqual(a, b, delta=1e-5, msg=f"Mirror mismatch in {case['name']}")
            for a, b in zip(mirrored_direct[TWO_HAND_DIM:], expected_mirrored_geom):
                self.assertAlmostEqual(a, b, delta=1e-5, msg=f"Mirrored fixture mismatch in {case['name']}")

            if case["name"] == "empty_missing_slots":
                self.assertTrue(all(v == 0.0 for v in actual_geom))
                self.assertEqual(actual_geom[0], 0.0)
                self.assertEqual(actual_geom[HAND_GEOM_DIM], 0.0)
            elif case["name"] == "two_hand_populated":
                # Hand 0 and Hand 1 both present; mirrored slot 0 equals mirrored original slot 1
                self.assertEqual(actual_geom[0], 1.0)
                self.assertEqual(actual_geom[HAND_GEOM_DIM], 1.0)
                for local_idx in range(HAND_GEOM_DIM):
                    orig_h1 = actual_geom[HAND_GEOM_DIM + local_idx]
                    mir_h0 = mirrored_direct[TWO_HAND_DIM + local_idx]
                    expected_val = -orig_h1 if local_idx in SIGNED_LATERAL_GEOM_INDICES else orig_h1
                    self.assertAlmostEqual(mir_h0, expected_val, delta=1e-5)
            elif case["name"].startswith("single_hand_"):
                # Hand 0 present, Hand 1 missing -> zeros + presence=0
                self.assertEqual(actual_geom[0], 1.0)
                self.assertTrue(all(v == 0.0 for v in actual_geom[HAND_GEOM_DIM:]))
                # Signed lateral features flip sign under horizontal mirror
                for local_idx in SIGNED_LATERAL_GEOM_INDICES:
                    self.assertAlmostEqual(
                        mirrored_direct[TWO_HAND_DIM + local_idx],
                        -actual_geom[local_idx],
                        delta=1e-5,
                    )

        # Verify semantic separation on target confusion pairs
        by_name = {c["name"]: c["expectedGeom38"] for c in fixture["cases"]}
        self.assertGreater(by_name["single_hand_U_uncrossed"][4], 0.0)
        self.assertLess(by_name["single_hand_R_crossed"][4], 0.0)
        self.assertLess(by_name["single_hand_R_tilted_30deg"][4], 0.0)
        self.assertGreater(by_name["single_hand_C_open"][8], by_name["single_hand_O_closed"][8] * 3.0)
        self.assertLess(by_name["single_hand_E_thumb_under_tips"][13], by_name["single_hand_M_thumb_tucked_behind"][13])

    def test_pad_image_for_retry_black_vs_reflect_borders(self) -> None:
        try:
            import numpy as np
            from extract_asl_dataset import pad_image_for_retry
        except ImportError:
            self.skipTest("numpy/cv2 not installed in this Python interpreter")

        # Dark studio border image -> padded with pure black border (0, 0, 0)
        dark_img = np.zeros((100, 100, 3), dtype=np.uint8)
        dark_img[25:75, 25:75] = 180
        padded_dark = pad_image_for_retry(dark_img, pad_fraction=0.50)
        self.assertEqual(padded_dark.shape, (260, 260, 3))
        self.assertEqual(int(padded_dark[0, 0].sum()), 0)
        self.assertEqual(int(padded_dark[130, 130, 0]), 180)

        # Bright natural-room border image -> padded via reflection (non-zero corners)
        bright_img = np.full((100, 100, 3), 140, dtype=np.uint8)
        padded_bright = pad_image_for_retry(bright_img, pad_fraction=0.50)
        self.assertEqual(padded_bright.shape, (260, 260, 3))
        self.assertEqual(int(padded_bright[0, 0, 0]), 140)

    def test_import_volunteer_exports_builds_untouched_test_folder_and_npz(self) -> None:
        try:
            import tempfile
            import numpy as np
            from import_volunteer_exports import import_volunteer_exports
        except ImportError:
            self.skipTest("numpy not installed in this Python interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports_dir = root / "exports"
            exports_dir.mkdir()
            out_dir = root / "fresh_by_signer"
            out_npz = root / "fresh_test.npz"

            for signer_idx in (1, 2):
                signer_id = f"volunteer_{signer_idx:02d}"
                samples = []
                for lbl in ("A", "S", "E"):
                    for j in range(10):
                        samples.append(
                            {
                                "id": f"{signer_id}-{lbl}-{j}",
                                "label": lbl,
                                "features": [0.0] * TWO_HAND_DIM,
                                "language": "ASL",
                                "createdAt": 1700000000000 + j,
                                "signerId": signer_id,
                                "sessionId": f"session-{signer_idx}-a",
                            }
                        )
                payload = {
                    "version": 1,
                    "language": "ASL",
                    "windowSize": 30,
                    "origin": "teach-tab-single-signer",
                    "signerId": signer_id,
                    "sessionId": f"session-{signer_idx}-a",
                    "sessionIds": [f"session-{signer_idx}-a"],
                    "staticSamples": samples,
                    "dynamicSamples": [],
                    "exportedAt": "2026-12-04T00:00:00Z",
                }
                (exports_dir / f"signspeak-dataset-asl-{signer_id}.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )

            meta = import_volunteer_exports(exports_dir, out_dir, out_npz, min_per_letter=10)
            self.assertEqual(meta["distinctSigners"], 2)
            self.assertEqual(meta["totalSamples"], 60)
            self.assertEqual(meta["role"], "fresh-untouched-test-only")
            self.assertTrue(meta["doNotUseForTrainingOrTuning"])
            self.assertFalse(meta["testSetPreviouslyInspected"])
            self.assertTrue((out_dir / "volunteer_01.json").exists())
            self.assertTrue((out_dir / "volunteer_02.json").exists())
            self.assertTrue((out_dir / "volunteer_test_manifest.json").exists())

            data = np.load(out_npz, allow_pickle=True)
            self.assertEqual(data["X"].shape, (60, TWO_HAND_DIM))
            self.assertEqual(set(data["signer_ids"].tolist()), {"volunteer_01", "volunteer_02"})
            self.assertEqual(len(set(data["session_ids"].tolist())), 2)


class TestApplySignerReview(unittest.TestCase):
    def _repo_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    def test_bundled_isl_vocabulary_and_template_csv_validate_cleanly(self) -> None:
        root = self._repo_root()
        config_path = root / "src" / "config" / "islVocabulary.json"
        csv_path = root / "python_pipeline" / "signer_review_template.csv"

        config = json.loads(config_path.read_text(encoding="utf-8"))
        errors = validate_isl_vocabulary_config(config)
        self.assertEqual(errors, [])

        entries = config["entries"]
        self.assertEqual(len(entries), 90)
        self.assertEqual(sum(1 for e in entries if e["reviewStatus"] == "reviewed"), 0)
        self.assertEqual(sum(1 for e in entries if e["hasModelSupport"]), 50)
        self.assertEqual(sum(1 for e in entries if not e["hasModelSupport"]), 40)

        # Strict provenance assertion: fail if any entry is marked reviewed without reviewer + YYYY-MM-DD date
        for entry in entries:
            if entry["reviewStatus"] == "reviewed":
                self.assertTrue(entry.get("reviewedBy") and str(entry["reviewedBy"]).strip())
                self.assertRegex(str(entry.get("reviewedDate") or ""), r"^\d{4}-\d{2}-\d{2}$")

        # Dry-run over the template CSV should skip all 18 blank-status rows with zero errors
        updated, summary = apply_review_csv(csv_path, config_path, dry_run=True)
        self.assertEqual(summary["processed"], 0)
        self.assertEqual(summary["skippedBlank"], 18)
        self.assertEqual(validate_isl_vocabulary_config(updated), [])

    def test_apply_review_rows_handles_correct_regional_variant_and_incorrect(self) -> None:
        config = {
            "schemaVersion": "signspeak-isl-vocabulary-v1",
            "vocabularyNote": "Test note",
            "entries": [
                {
                    "id": "isl-hello",
                    "english": "Hello",
                    "category": "Greetings & Daily",
                    "source": "not found in portal index: needs ISLRTC or signer confirmation",
                    "hasModelSupport": True,
                    "reviewStatus": "unreviewed",
                    "reviewedBy": None,
                    "reviewedDate": None,
                    "notes": "",
                    "flaggedIncorrect": False,
                    "hidden": False,
                },
                {
                    "id": "isl-water",
                    "english": "Water",
                    "category": "Food & Drink",
                    "source": "Ramakrishna Mission portal index (name only)",
                    "hasModelSupport": False,
                    "reviewStatus": "unreviewed",
                    "reviewedBy": None,
                    "reviewedDate": None,
                    "notes": "",
                    "flaggedIncorrect": False,
                    "hidden": False,
                },
                {
                    "id": "isl-dog",
                    "english": "Dog",
                    "category": "Animals",
                    "source": "INCLUDE-50 dataset",
                    "hasModelSupport": True,
                    "reviewStatus": "unreviewed",
                    "reviewedBy": None,
                    "reviewedDate": None,
                    "notes": "",
                    "flaggedIncorrect": False,
                    "hidden": False,
                },
            ],
        }

        rows = [
            {
                "word": "Hello",
                "status": "correct",
                "reviewer": "Asha Rao",
                "date": "2026-12-05",
                "notes": "Matches standard Mumbai/Delhi usage.",
            },
            {
                "word": "Water",
                "status": "regional variant",
                "reviewer": "Asha Rao",
                "date": "2026-12-05",
                "notes": "Common in Bengaluru & Chennai; north uses alternate handshape.",
            },
            {
                "word": "Dog",
                "status": "incorrect",
                "reviewer": "Asha Rao",
                "date": "2026-12-05",
                "notes": "Model label mismatches ISL sign.",
            },
        ]

        updated, summary = apply_review_rows(config, rows)
        self.assertEqual(summary["processed"], 3)
        self.assertEqual(summary["markedReviewedCorrect"], 1)
        self.assertEqual(summary["markedReviewedRegionalVariant"], 1)
        self.assertEqual(summary["flaggedIncorrectAndHidden"], 1)
        self.assertEqual(validate_isl_vocabulary_config(updated), [])

        by_word = {e["english"]: e for e in updated["entries"]}
        self.assertEqual(by_word["Hello"]["reviewStatus"], "reviewed")
        self.assertEqual(by_word["Hello"]["reviewedBy"], "Asha Rao")
        self.assertEqual(by_word["Hello"]["reviewedDate"], "2026-12-05")
        self.assertFalse(by_word["Hello"]["flaggedIncorrect"])
        self.assertFalse(by_word["Hello"]["hidden"])

        self.assertEqual(by_word["Water"]["reviewStatus"], "reviewed")
        self.assertIn("Regional variant:", by_word["Water"]["notes"])

        # Incorrect entries stay unreviewed, flagged, and hidden
        self.assertEqual(by_word["Dog"]["reviewStatus"], "unreviewed")
        self.assertTrue(by_word["Dog"]["flaggedIncorrect"])
        self.assertTrue(by_word["Dog"]["hidden"])
        self.assertIn("Flagged incorrect:", by_word["Dog"]["notes"])

    def test_apply_review_rows_rejects_missing_reviewer_bad_date_bad_status_and_unknown_word(self) -> None:
        config = {
            "schemaVersion": "signspeak-isl-vocabulary-v1",
            "vocabularyNote": "Test note",
            "entries": [
                {
                    "id": "isl-hello",
                    "english": "Hello",
                    "category": "Greetings & Daily",
                    "source": "INCLUDE-50 dataset",
                    "hasModelSupport": True,
                    "reviewStatus": "unreviewed",
                    "reviewedBy": None,
                    "reviewedDate": None,
                    "notes": "",
                    "flaggedIncorrect": False,
                    "hidden": False,
                },
            ],
        }

        with self.assertRaises(SignerReviewError):
            apply_review_rows(
                config,
                [{"word": "Hello", "status": "correct", "reviewer": "", "date": "2026-12-05", "notes": ""}],
            )

        with self.assertRaises(SignerReviewError):
            apply_review_rows(
                config,
                [{"word": "Hello", "status": "correct", "reviewer": "Asha", "date": "12-05-2026", "notes": ""}],
            )

        with self.assertRaises(SignerReviewError):
            apply_review_rows(
                config,
                [{"word": "Hello", "status": "approved", "reviewer": "Asha", "date": "2026-12-05", "notes": ""}],
            )

        with self.assertRaises(SignerReviewError):
            apply_review_rows(
                config,
                [{"word": "UnknownSign", "status": "correct", "reviewer": "Asha", "date": "2026-12-05", "notes": ""}],
            )

        # validate_isl_vocabulary_config also catches reviewed entries without reviewer or date
        broken = json.loads(json.dumps(config))
        broken["entries"][0]["reviewStatus"] = "reviewed"
        errs = validate_isl_vocabulary_config(broken)
        self.assertGreaterEqual(len(errs), 2)


class TestSummarizeAbRuns(unittest.TestCase):
    def test_summarize_ab_runs_handles_json_and_csv_and_prints_disclaimer(self) -> None:
        import tempfile
        from summarize_ab_runs import (
            DISCLAIMER_LABEL,
            format_ab_summary_report,
            load_ab_export_file,
            summarize_ab_runs,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "run_a.json"
            csv_path = root / "run_c.csv"

            run_a_payload = {
                "disclaimer": DISCLAIMER_LABEL,
                "run": {
                    "id": "ab-run-a",
                    "schemaVersion": "signspeak-ab-run-v1",
                    "configId": "a-on-balanced",
                    "configCode": "A",
                    "configLabel": "Run A: Aspect Correction On + Balanced",
                    "stage1HashesVerified": True,
                    "modelVersion": "4.0.0",
                    "settingsUsed": {
                        "liveAspectCorrection": True,
                        "readingSpeedPreset": "balanced",
                    },
                    "device": {
                        "deviceAndOs": "Pixel 8 / Android 15",
                        "browser": "Chrome",
                        "camera": "front",
                        "orientation": "portrait",
                        "hand": "Right",
                        "lighting": "Window light",
                    },
                    "letterResults": [
                        {
                            "targetLetter": "A",
                            "status": "correct",
                            "committedLetter": "A",
                            "timeToCommitMs": 720,
                            "top3Chips": [{"label": "A", "confidence": 0.92}],
                        },
                        {
                            "targetLetter": "P",
                            "status": "wrong",
                            "committedLetter": "G",
                            "timeToCommitMs": 1050,
                            "top3Chips": [{"label": "G", "confidence": 0.72}],
                        },
                        {
                            "targetLetter": "T",
                            "status": "timeout",
                            "committedLetter": None,
                            "timeToCommitMs": None,
                            "top3Chips": [{"label": "S", "confidence": 0.41}],
                        },
                    ],
                },
            }
            json_path.write_text(json.dumps(run_a_payload), encoding="utf-8")

            csv_content = "\n".join(
                [
                    "# One person's check, not an accuracy measurement.",
                    "run_id,config_id,config_label,live_aspect_correction,reading_speed_preset,stage1_hashes_verified,device_os,camera,orientation,target_letter,status,committed_letter,time_to_commit_ms,top3_chips",
                    "ab-run-c,c-off-balanced,Run C: Aspect Correction Off + Balanced,false,balanced,true,Pixel 8 / Android 15,front,portrait,A,correct,A,780,A:90%",
                    "ab-run-c,c-off-balanced,Run C: Aspect Correction Off + Balanced,false,balanced,true,Pixel 8 / Android 15,front,portrait,P,correct,P,910,P:85%",
                    "ab-run-c,c-off-balanced,Run C: Aspect Correction Off + Balanced,false,balanced,true,Pixel 8 / Android 15,front,portrait,T,wrong,S,1100,S:70%",
                ]
            )
            csv_path.write_text(csv_content, encoding="utf-8")

            run_a = load_ab_export_file(json_path)
            run_c = load_ab_export_file(csv_path)
            self.assertEqual(run_a.config_id, "a-on-balanced")
            self.assertTrue(run_a.live_aspect_correction)
            self.assertEqual(run_c.config_id, "c-off-balanced")
            self.assertFalse(run_c.live_aspect_correction)

            summary = summarize_ab_runs([run_a, run_c])
            self.assertEqual(summary["disclaimer"], DISCLAIMER_LABEL)
            self.assertEqual(summary["overall"]["a-on-balanced"]["correct"], 1)
            self.assertEqual(summary["overall"]["a-on-balanced"]["wrong"], 1)
            self.assertEqual(summary["overall"]["a-on-balanced"]["timeout"], 1)
            self.assertEqual(summary["overall"]["c-off-balanced"]["correct"], 2)
            self.assertEqual(summary["overall"]["c-off-balanced"]["wrong"], 1)

            report = format_ab_summary_report(summary)
            self.assertIn(DISCLAIMER_LABEL, report)
            self.assertIn("One person's check, not an accuracy measurement.", report)
            self.assertIn("ERR->G", report)
            self.assertIn("TIMEOUT", report)
            self.assertIn("ERR->S", report)


class TestAslStaticV5Pipeline(unittest.TestCase):
    def _sample_iso_hand(self) -> list[dict[str, float]]:
        pts = [
            (0.50, 0.78, 0.00),
            (0.45, 0.74, -0.02), (0.41, 0.69, -0.03), (0.38, 0.64, -0.04), (0.36, 0.59, -0.04),
            (0.45, 0.58, -0.01), (0.44, 0.50, -0.02), (0.43, 0.44, -0.03), (0.42, 0.39, -0.03),
            (0.50, 0.56, 0.00), (0.50, 0.47, -0.01), (0.50, 0.41, -0.02), (0.50, 0.36, -0.02),
            (0.55, 0.58, 0.01), (0.56, 0.51, 0.00), (0.56, 0.46, -0.01), (0.56, 0.42, -0.01),
            (0.60, 0.61, 0.02), (0.61, 0.56, 0.01), (0.62, 0.52, 0.00), (0.62, 0.48, 0.00),
        ]
        return [{"x": x, "y": y, "z": z} for x, y, z in pts]

    def test_aspect_ratio_invariance_across_1_1_4_3_16_9_9_16(self) -> None:
        iso_hand = self._sample_iso_hand()
        ref126 = normalize_two_hand_frame([iso_hand], frame_aspect_ratio=1.0)
        ref164 = append_engineered_hand_features(ref126)
        self.assertEqual(len(ref164), TWO_HAND_ENGINEERED_DIM)

        for ar in (1.0, 4.0 / 3.0, 16.0 / 9.0, 9.0 / 16.0):
            projected = [{"x": p["x"], "y": p["y"] * ar, "z": p["z"]} for p in iso_hand]
            corrected = correct_landmarks_for_aspect_ratio(projected, ar)
            self.assertAlmostEqual(corrected[8]["y"], iso_hand[8]["y"], places=6)
            v126 = normalize_two_hand_frame([projected], frame_aspect_ratio=ar)
            v164 = append_engineered_hand_features(v126)
            max_diff = max(abs(a - b) for a, b in zip(v164, ref164))
            self.assertLess(max_diff, 1e-5, f"Aspect invariance drift for ar={ar}: {max_diff}")

    def test_geom_v1_mirroring_consistency_single_and_two_hand(self) -> None:
        h1 = self._sample_iso_hand()
        h2 = [{"x": p["x"] + 0.25, "y": p["y"] - 0.04, "z": p["z"] + 0.01} for p in h1]
        for hands in ([h1], [h1, h2]):
            v126 = normalize_two_hand_frame(hands, frame_aspect_ratio=16.0 / 9.0)
            direct = append_engineered_hand_features(
                mirror_two_hand_feature_vector(v126, language="ASL", label="A")
            )
            via_geom = mirror_engineered_feature_vector(
                append_engineered_hand_features(v126), language="ASL", label="A"
            )
            max_diff = max(abs(a - b) for a, b in zip(direct, via_geom))
            self.assertLess(max_diff, 1e-5, f"Mirror consistency drift: {max_diff}")

    def test_bundled_asl_static_v5_hash_and_provenance(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        v5_dir = repo_root / "public" / "models" / "asl-static-v5"
        self.assertTrue((v5_dir / "model.json").exists())
        self.assertTrue((v5_dir / "weights.bin").exists())
        self.assertTrue((v5_dir / "metadata.json").exists())
        self.assertTrue((v5_dir / "evaluation.json").exists())

        computed_hash = compute_tfjs_model_content_hash(v5_dir)
        meta = json.loads((v5_dir / "metadata.json").read_text(encoding="utf-8"))
        ev = json.loads((v5_dir / "evaluation.json").read_text(encoding="utf-8"))

        self.assertEqual(meta["version"], "5.0.0")
        self.assertEqual(meta["featureSetVersion"], FEATURE_SET_GEOM_V1)
        self.assertEqual(meta["inputDim"], TWO_HAND_ENGINEERED_DIM)
        self.assertEqual(meta["contentHash"], computed_hash)
        self.assertEqual(ev["modelVersion"], "5.0.0")
        self.assertEqual(ev["modelContentHash"], computed_hash)
        self.assertTrue(ev["heldOutBySigner"])
        self.assertEqual(ev["crossValidation"]["unseenSigners"], 4)
        self.assertTrue(
            any(
                (not e.get("testSetPreviouslyInspected")) and e.get("heldOutBySigner")
                for e in ev.get("crossDatasetEvaluations", [])
            )
        )


class TestIslDynamicV2Pipeline(unittest.TestCase):
    def test_bundled_isl_dynamic_v2_hash_guardrails_and_vocab_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        v2_dir = repo_root / "public" / "models" / "isl-dynamic-v2"
        self.assertTrue((v2_dir / "model.json").exists())
        self.assertTrue((v2_dir / "weights.bin").exists())
        self.assertTrue((v2_dir / "metadata.json").exists())
        self.assertTrue((v2_dir / "evaluation.json").exists())

        computed_hash = compute_tfjs_model_content_hash(v2_dir)
        meta_text = (v2_dir / "metadata.json").read_text(encoding="utf-8")
        eval_text = (v2_dir / "evaluation.json").read_text(encoding="utf-8")
        meta = json.loads(meta_text)
        ev = json.loads(eval_text)

        self.assertEqual(meta["version"], "2.0.0")
        self.assertEqual(meta["mode"], "dynamic")
        self.assertEqual(meta["sequenceLength"], 30)
        self.assertEqual(meta["inputDim"], 126)
        self.assertEqual(meta["contentHash"], computed_hash)
        self.assertEqual(meta["modelContentHash"], computed_hash)
        self.assertEqual(ev["modelVersion"], "2.0.0")
        self.assertEqual(ev["modelContentHash"], computed_hash)
        self.assertFalse(ev["heldOutBySigner"])
        self.assertFalse(ev["testSetPreviouslyInspected"])
        self.assertEqual(ev["dataLimitationLabel"], "small-public-dataset")
        self.assertEqual(ev["dataset"]["license"], "CC-BY-4.0")
        self.assertEqual(ev["dataset"]["documentedSigners"], 7)
        self.assertEqual(ev["aspectHandling"]["aspectRatioLabel"], "16:9")
        self.assertEqual(meta["aspectRatioLabel"], "16:9")
        self.assertNotRegex(meta_text.lower(), r"\bofficial\b")
        self.assertNotRegex(eval_text.lower(), r"\bofficial\b")

        vocab_path = repo_root / "src" / "config" / "islVocabulary.json"
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        supported = sorted(e["english"] for e in vocab["entries"] if e.get("hasModelSupport"))
        self.assertEqual(len(meta["labels"]), 50)
        self.assertEqual(sorted(meta["labels"]), supported)
        self.assertEqual(sum(1 for e in vocab["entries"] if e.get("reviewStatus") == "reviewed"), 0)

        # Historical v1 metadata/evaluation remain untouched and v1 weights are NOT fabricated
        v1_dir = repo_root / "public" / "models" / "isl-dynamic-v1"
        self.assertTrue((v1_dir / "metadata.json").exists())
        self.assertTrue((v1_dir / "evaluation.json").exists())
        self.assertFalse((v1_dir / "model.json").exists())
        self.assertFalse((v1_dir / "weights.bin").exists())


if __name__ == "__main__":
    unittest.main()






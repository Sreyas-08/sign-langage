"""
SignSpeak — Offline Webcam Landmark Data Collection Script
==========================================================
Captures 21-point MediaPipe hand landmarks (up to 2 hands -> 126 normalized features)
using the exact same wrist-centered, palm-scaled normalization as src/ml/normalization.ts.

Outputs a SignSpeak v1 dataset JSON file that can be:
  1) Trained offline with train_and_export.py, OR
  2) Imported directly into the SignSpeak web app ("Teach" -> "Import Dataset").

Usage:
  python collect_data.py --mode static --label A --samples 60 --output dataset.json
  python collect_data.py --mode dynamic --label Hello --samples 25 --window 30 --output dataset.json
"""

import argparse
import json
import math
import os
import time
from typing import List, Dict, Any

import cv2
import mediapipe as mp
import numpy as np


from pipeline_utils import (
    LANDMARK_COUNT,
    SINGLE_HAND_DIM,
    TWO_HAND_DIM,
    adapt_landmarks_to_target_aspect_ratio,
    compute_hand_scale,
    correct_landmarks_for_aspect_ratio,
    normalize_hand_landmarks,
    normalize_two_hand_frame,
)


def load_or_init_dataset(path: str, language: str, window_size: int, signer_id: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "version": 1,
        "language": language,
        "windowSize": window_size,
        "origin": "offline-webcam-collector",
        "signerId": signer_id,
        "sessionIds": [],
        "staticSamples": [],
        "dynamicSamples": [],
        "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect normalized sign landmarks via webcam.")
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument("--label", required=True, help="Sign class label (e.g. A, Hello, ISL-A)")
    parser.add_argument("--language", choices=["ASL", "ISL"], default="ASL")
    parser.add_argument("--signer-id", required=True, help="Distinct anonymous signer ID (e.g. signer_01)")
    parser.add_argument("--session-id", default=None, help="Recording session ID (defaults to timestamped session)")
    parser.add_argument("--samples", type=int, default=40, help="Number of samples/clips to collect")
    parser.add_argument("--window", type=int, default=30, help="Frames per clip in dynamic mode")
    parser.add_argument("--output", default="dataset.json", help="Output dataset JSON path")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    args = parser.parse_args()

    session_id = args.session_id or f"session-{int(time.time())}"
    dataset = load_or_init_dataset(args.output, args.language, args.window, args.signer_id)
    if session_id not in dataset.setdefault("sessionIds", []):
        dataset["sessionIds"].append(session_id)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    collected = 0
    recording = False
    current_clip: List[List[float]] = []

    print(
        f"[SignSpeak] Mode={args.mode} Label='{args.label}' Signer='{args.signer_id}' "
        f"Session='{session_id}' Target={args.samples}"
    )
    print("Press SPACE to start/pause recording, Q to quit and save.")

    try:
        while collected < args.samples:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands_detector.process(rgb)

            extracted_hands: List[List[Dict[str, float]]] = []
            if result.multi_hand_landmarks:
                for hand_lms in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                    extracted_hands.append([
                        {"x": float(p.x), "y": float(p.y), "z": float(p.z)}
                        for p in hand_lms.landmark
                    ])

            if recording and extracted_hands:
                fh, fw = frame.shape[:2]
                frame_aspect = float(fw) / float(fh) if fh > 0 else 1.0
                feat = normalize_two_hand_frame(extracted_hands, frame_aspect_ratio=frame_aspect)
                if args.mode == "static":
                    dataset["staticSamples"].append({
                        "id": f"py-st-{int(time.time() * 1000)}-{collected}",
                        "label": args.label,
                        "features": feat,
                        "language": args.language,
                        "signerId": args.signer_id,
                        "sessionId": session_id,
                        "createdAt": int(time.time() * 1000),
                    })
                    collected += 1
                else:
                    current_clip.append(feat)
                    if len(current_clip) >= args.window:
                        dataset["dynamicSamples"].append({
                            "id": f"py-dyn-{int(time.time() * 1000)}-{collected}",
                            "label": args.label,
                            "sequence": current_clip[: args.window],
                            "language": args.language,
                            "signerId": args.signer_id,
                            "sessionId": session_id,
                            "createdAt": int(time.time() * 1000),
                        })
                        current_clip = []
                        collected += 1
                        recording = False  # Pause briefly between clips

            status = "RECORDING" if recording else "PAUSED (Press SPACE)"
            cv2.putText(
                frame,
                f"Label: {args.label} | {collected}/{args.samples} | {status}",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 120) if recording else (255, 255, 255),
                2,
            )
            cv2.imshow("SignSpeak Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
                current_clip = []
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands_detector.close()

    dataset["exportedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved {collected} new samples to {args.output}")


if __name__ == "__main__":
    main()

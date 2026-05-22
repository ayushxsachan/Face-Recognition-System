"""
Real-time Face Recognition System

This program loads known face images from the known_faces folder, learns one
face encoding per person, and then recognizes people from a live webcam feed.

Press q in the webcam window to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_KNOWN_FACES_DIR = PROJECT_DIR / "known_faces"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class KnownFace:
    """Stores a person's display name and their face encoding."""

    name: str
    encoding: np.ndarray


def configure_logging() -> None:
    """Configure simple console logging for beginner-friendly diagnostics."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def find_image_files(known_faces_dir: Path) -> list[Path]:
    """Return all supported image files from the known_faces directory."""

    if not known_faces_dir.exists():
        raise FileNotFoundError(
            f"Known faces folder not found: {known_faces_dir}. "
            "Create it and add images named like Rahul.jpg or Priya.png."
        )

    if not known_faces_dir.is_dir():
        raise NotADirectoryError(f"Expected a folder, but got: {known_faces_dir}")

    return sorted(
        file_path
        for file_path in known_faces_dir.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def load_rgb_image(image_path: Path) -> np.ndarray:
    """
    Load an image as RGB and apply EXIF orientation.

    Many phone photos are saved sideways with orientation metadata. Normal image
    viewers fix that automatically, but face detection libraries often need us
    to apply the rotation before processing.
    """

    with Image.open(image_path) as image:
        corrected_image = ImageOps.exif_transpose(image).convert("RGB")
        return np.array(corrected_image)


def choose_largest_face(face_locations: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    """
    Choose the largest detected face from a training image.

    Training images should ideally contain one clear face. If multiple faces are
    present, using the largest face is usually the least surprising fallback.
    """

    return max(
        face_locations,
        key=lambda location: (location[2] - location[0]) * (location[1] - location[3]),
    )


def load_known_faces(known_faces_dir: Path) -> list[KnownFace]:
    """
    Load all known faces from disk and return their encodings.

    The person's name is taken from the image file name:
    known_faces/Rahul.jpg -> Rahul
    """

    known_faces: list[KnownFace] = []
    image_files = find_image_files(known_faces_dir)

    if not image_files:
        logging.warning(
            "No training images found in %s. All camera faces will be marked Unknown.",
            known_faces_dir,
        )
        return known_faces

    logging.info("Loading %d training image(s) from %s", len(image_files), known_faces_dir)

    for image_path in image_files:
        name = image_path.stem.strip()

        if not name:
            logging.warning("Skipping %s because the file name is empty.", image_path.name)
            continue

        try:
            # Load the image, find faces, and create one numeric face encoding.
            image = load_rgb_image(image_path)
            face_locations = face_recognition.face_locations(image, model="hog")

            if not face_locations:
                logging.warning(
                    "Skipping %s: no face was detected in the training image.",
                    image_path.name,
                )
                continue

            if len(face_locations) > 1:
                logging.warning(
                    "%s contains multiple faces. Using the largest detected face for %s.",
                    image_path.name,
                    name,
                )

            selected_face = choose_largest_face(face_locations)
            encodings = face_recognition.face_encodings(image, known_face_locations=[selected_face])

            if not encodings:
                logging.warning(
                    "Skipping %s: a face was found, but no encoding could be created.",
                    image_path.name,
                )
                continue

            known_faces.append(KnownFace(name=name, encoding=encodings[0]))
            logging.info("Loaded face encoding for %s", name)

        except Exception as error:  # noqa: BLE001 - log and continue with remaining images.
            logging.warning("Skipping %s: %s", image_path.name, error)

    if not known_faces:
        logging.warning(
            "No usable face encodings were loaded. Check that training images are clear, "
            "front-facing, and contain at least one face."
        )

    return known_faces


def recognize_face(
    face_encoding: np.ndarray,
    known_faces: list[KnownFace],
    tolerance: float,
) -> str:
    """
    Compare one camera face encoding with known encodings and return a name.

    Lower tolerance is stricter. Common values are 0.45 to 0.60.
    """

    if not known_faces:
        return "Unknown"

    known_encodings = [known_face.encoding for known_face in known_faces]
    distances = face_recognition.face_distance(known_encodings, face_encoding)

    if len(distances) == 0:
        return "Unknown"

    best_match_index = int(np.argmin(distances))
    best_distance = distances[best_match_index]

    if best_distance <= tolerance:
        return known_faces[best_match_index].name

    return "Unknown"


def draw_face_label(
    frame: np.ndarray,
    face_location: tuple[int, int, int, int],
    name: str,
) -> None:
    """Draw a rectangle around a face and place the person's name above it."""

    top, right, bottom, left = face_location
    box_color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
    text_color = (255, 255, 255)
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.7
    thickness = 1

    cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

    text_width, text_height = cv2.getTextSize(name, font, font_scale, thickness)[0]
    label_top = max(top - text_height - 12, 0)
    label_bottom = max(top, text_height + 12)
    label_right = min(left + text_width + 12, frame.shape[1] - 1)

    cv2.rectangle(
        frame,
        (left, label_top),
        (label_right, label_bottom),
        box_color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        name,
        (left + 6, label_bottom - 8),
        font,
        font_scale,
        text_color,
        thickness,
    )


def scale_face_location(
    face_location: tuple[int, int, int, int],
    scale: float,
) -> tuple[int, int, int, int]:
    """Convert a face location from a resized frame back to original frame size."""

    top, right, bottom, left = face_location
    multiplier = 1 / scale
    return (
        int(top * multiplier),
        int(right * multiplier),
        int(bottom * multiplier),
        int(left * multiplier),
    )


def run_webcam_recognition(
    known_faces: list[KnownFace],
    camera_index: int,
    frame_scale: float,
    tolerance: float,
    detection_model: str,
    process_every_n_frames: int,
) -> None:
    """Start the webcam and recognize faces in real time."""

    if not 0 < frame_scale <= 1:
        raise ValueError("frame_scale must be greater than 0 and less than or equal to 1.")

    if process_every_n_frames < 1:
        raise ValueError("process_every_n_frames must be at least 1.")

    video_capture = cv2.VideoCapture(camera_index)

    if not video_capture.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Check your camera connection and permissions."
        )

    logging.info("Webcam started. Press q to quit.")

    frame_count = 0
    latest_face_locations: list[tuple[int, int, int, int]] = []
    latest_face_names: list[str] = []

    try:
        while True:
            success, frame = video_capture.read()

            if not success:
                logging.warning("Could not read a frame from the webcam.")
                break

            frame_count += 1

            if frame_count % process_every_n_frames == 0:
                # Work on a smaller copy of the frame for speed, then scale
                # face locations back to the original frame for drawing.
                small_frame = cv2.resize(frame, (0, 0), fx=frame_scale, fy=frame_scale)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                small_face_locations = face_recognition.face_locations(
                    rgb_small_frame,
                    model=detection_model,
                )
                small_face_encodings = face_recognition.face_encodings(
                    rgb_small_frame,
                    small_face_locations,
                )

                latest_face_locations = [
                    scale_face_location(face_location, frame_scale)
                    for face_location in small_face_locations
                ]
                latest_face_names = [
                    # Each live face is compared with every known face encoding.
                    recognize_face(face_encoding, known_faces, tolerance)
                    for face_encoding in small_face_encodings
                ]

            for face_location, name in zip(latest_face_locations, latest_face_names):
                draw_face_label(frame, face_location, name)

            cv2.imshow("Face Recognition System", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        video_capture.release()
        cv2.destroyAllWindows()
        logging.info("Webcam stopped.")


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Real-time face recognition using OpenCV and face_recognition."
    )
    parser.add_argument(
        "--known-dir",
        type=Path,
        default=DEFAULT_KNOWN_FACES_DIR,
        help="Folder containing known face images. Default: known_faces",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index. Use 0 for the default camera.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.25,
        help="Resize factor for faster processing. Example: 0.25 means 25%% size.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.50,
        help="Recognition tolerance. Lower is stricter; 0.45-0.60 is common.",
    )
    parser.add_argument(
        "--model",
        choices=("hog", "cnn"),
        default="hog",
        help="Face detection model. hog is faster on CPU; cnn is more accurate but slower.",
    )
    parser.add_argument(
        "--process-every",
        type=int,
        default=2,
        help="Process every Nth frame for better performance.",
    )
    return parser.parse_args()


def main() -> int:
    """Application entry point."""

    configure_logging()
    args = parse_args()

    try:
        known_faces = load_known_faces(args.known_dir)
        run_webcam_recognition(
            known_faces=known_faces,
            camera_index=args.camera,
            frame_scale=args.scale,
            tolerance=args.tolerance,
            detection_model=args.model,
            process_every_n_frames=args.process_every,
        )
        return 0

    except KeyboardInterrupt:
        logging.info("Stopped by user.")
        return 0
    except Exception as error:  # noqa: BLE001 - show a clean message instead of a traceback.
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())

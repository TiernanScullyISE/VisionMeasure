import csv
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from werkzeug.exceptions import RequestEntityTooLarge

from calibration import MEASUREMENT_INSET_MM
from evaluation import load_evaluation
from vision import measure_objects

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_SIDE = 2000
MAX_PREVIEW_SIDE = 1200
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP", "HEIF")
PHOTO_SUFFIX = {"JPEG": ".jpeg", "MPO": ".jpeg", "PNG": ".png", "WEBP": ".webp", "HEIF": ".heic"}

register_heif_opener(thumbnails=False, depth_images=False, aux_images=False)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["LOCAL_PHOTO_DIRECTORY"] = Path(__file__).with_name("local-photos")
app.config["EVALUATION_CSV"] = Path(__file__).parent / "docs" / "evaluation_results.csv"


@app.get("/")
def home():
    """Render the app and any recorded physical evaluation results."""
    evaluation = None
    evaluation_error = None
    try:
        evaluation = load_evaluation(app.config["EVALUATION_CSV"])
    except (OSError, UnicodeError, csv.Error):
        evaluation_error = "Could not read the evaluation results. Save them as a UTF-8 comma-delimited CSV."
    except ValueError as error:
        evaluation_error = str(error)
    return render_template("index.html", evaluation=evaluation, evaluation_error=evaluation_error)


def decode_photo(stream):
    """Return the upright, bounded BGR image and its detected file format."""
    with Image.open(stream, formats=PHOTO_FORMATS) as photo:
        if photo.width * photo.height > MAX_IMAGE_PIXELS:
            raise RequestEntityTooLarge()
        # HEIF and multi-picture JPEG containers open on the primary still.
        if photo.format not in ("HEIF", "MPO") and getattr(photo, "is_animated", False):
            raise ValueError("Expected a still photograph.")

        upright = ImageOps.exif_transpose(photo)
        # The HEIF decoder can report a different size after loading the pixels.
        if upright.width * upright.height > MAX_IMAGE_PIXELS:
            raise RequestEntityTooLarge()
        upright.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        if upright.has_transparency_data:
            rgba = upright.convert("RGBA")
            rgb = Image.new("RGB", upright.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = upright.convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), photo.format


def archive_photo(stream, photo_format):
    """Save the original photo once, under a name derived from its bytes."""
    stream.seek(0)
    original = stream.read()
    digest = sha256(original).hexdigest()
    directory = app.config["LOCAL_PHOTO_DIRECTORY"]
    destination = directory / (digest + PHOTO_SUFFIX[photo_format])
    if destination.is_file():
        return

    directory.mkdir(parents=True, exist_ok=True)
    staged = NamedTemporaryFile(dir=directory, prefix=".upload-", delete=False)
    staged_path = Path(staged.name)
    try:
        with staged:
            staged.write(original)
        # Publish only a complete file. Concurrent uploads of the same bytes share one path.
        staged_path.replace(destination)
    finally:
        staged_path.unlink(missing_ok=True)


def encode_preview(image, *, lossless=False):
    """Encode a browser preview without altering the pixels used for measurement."""
    if lossless:
        extension, media_type, options = ".png", "image/png", []
    else:
        extension, media_type, options = ".jpg", "image/jpeg", [cv2.IMWRITE_JPEG_QUALITY, 88]
        height, width = image.shape[:2]
        if max(width, height) > MAX_PREVIEW_SIDE:
            factor = MAX_PREVIEW_SIDE / max(width, height)
            size = (max(1, round(width * factor)), max(1, round(height * factor)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    encoded, buffer = cv2.imencode(extension, image, options)
    if not encoded:
        raise ValueError("Preview encoding failed.")
    return f"data:{media_type};base64," + b64encode(buffer.tobytes()).decode("ascii")


def error_response(code, message, status):
    return jsonify(error={"code": code, "message": message}), status


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return error_response("upload_too_large", "Choose a smaller photo. The upload limit is 16 MB.", 413)


@app.post("/api/measure")
def measure():
    """Measure one uploaded photograph and return the results and annotated image."""
    photos = request.files.getlist("image")
    if len(photos) != 1 or not photos[0].filename:
        return error_response("missing_photo", "Choose one photograph to measure.", 400)

    try:
        image, photo_format = decode_photo(photos[0].stream)
    except (RequestEntityTooLarge, Image.DecompressionBombError):
        return error_response("image_too_large", "Choose a photo with at most 25 megapixels.", 413)
    except (EOFError, OSError, SyntaxError, ValueError):
        message = "Choose a readable JPEG, PNG, WebP or HEIC/HEIF still photo."
        return error_response("invalid_photo", message, 400)

    try:
        archive_photo(photos[0].stream, photo_format)
    except OSError:
        return error_response("archive_failed", "The photo could not be saved to the local test folder.", 500)

    started = perf_counter()
    try:
        result = measure_objects(image)
    except ValueError as error:
        message = f"{error} Use the A4 sheet downloaded from this page and photograph it with all four markers clear."
        return error_response("calibration_failed", message, 422)
    cv_time_ms = (perf_counter() - started) * 1000

    images = result["images"]
    try:
        annotated = encode_preview(images["measurement"], lossless=True)
        # The Measure result and the final explorer stage share the annotated image.
        previews = {
            stage: encode_preview(stage_image, lossless=stage == "segmentation")
            for stage, stage_image in images.items()
            if stage != "measurement"
        }
    except (ValueError, cv2.error):
        return error_response("preview_failed", "The measurement images could not be prepared. Try again.", 500)

    return jsonify(
        calibration_status="calibrated",
        detected_ids=result["detected_ids"],
        pixels_per_mm=result["pixels_per_mm"],
        count=len(result["objects"]),
        objects=result["objects"],
        border_touching_count=result["border_touching_count"],
        cv_time_ms=cv_time_ms,
        annotated_image=annotated,
        pipeline={
            "previews": previews,
            "original_size_px": images["original"].shape[:2][::-1],
            "rectified_size_px": images["perspective_correction"].shape[:2][::-1],
            "region_size_px": images["greyscale"].shape[:2][::-1],
            "crop_inset_mm": MEASUREMENT_INSET_MM,
            "gaussian_kernel": result["gaussian_kernel"],
            "otsu_threshold": result["otsu_threshold"],
            "min_contour_area_mm2": result["min_contour_area_mm2"],
            "min_contour_area_px2": result["min_contour_area_px2"],
        },
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)

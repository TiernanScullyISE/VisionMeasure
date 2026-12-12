from base64 import b64decode
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app import MAX_PREVIEW_SIDE, MAX_UPLOAD_BYTES, app, decode_photo
from make_sheet import build_sheet
from vision import measure_objects


@pytest.fixture(autouse=True)
def photo_directory(tmp_path, monkeypatch):
    directory = tmp_path / "local-photos"
    monkeypatch.setitem(app.config, "LOCAL_PHOTO_DIRECTORY", directory)
    return directory


def image_bytes(image, image_format="PNG", **options):
    stream = BytesIO()
    image.save(stream, format=image_format, **options)
    stream.seek(0)
    return stream


def upload(client, stream, filename="photo.jpg", content_type="image/jpeg"):
    return client.post("/api/measure", data={"image": (stream, filename, content_type)})


def test_home_page_loads():
    with app.test_client() as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert b"<title>VisionMeasure</title>" in response.data
    assert b'/static/style.css"' in response.data
    assert b'/static/app.js"' in response.data
    assert b'id="pipeline-view"' in response.data
    assert b'Try the coaster photo' in response.data


def test_home_stylesheet_loads():
    with app.test_client() as client:
        response = client.get("/static/style.css")

    assert response.status_code == 200
    assert response.mimetype == "text/css"


def test_calibration_sheet_can_be_downloaded():
    response = app.test_client().get("/static/calibration_sheet.pdf")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF-")


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP", "HEIF"])
def test_measures_supported_formats_by_their_bytes(image_format):
    with app.open_resource("tests/synthetic-sheet.jpg") as source, Image.open(source) as sample:
        # Use the same synthetic scene and misleading filename and MIME type in each upload.
        stream = image_bytes(sample, image_format)
    response = upload(app.test_client(), stream)

    assert response.status_code == 200
    result = response.get_json()
    assert result["calibration_status"] == "calibrated"
    assert result["detected_ids"] == [0, 1, 2, 3]
    assert result["count"] == 3
    assert result["border_touching_count"] == 0
    assert result["pixels_per_mm"] == 5
    assert result["cv_time_ms"] > 0
    for measurement, expected in zip(result["objects"], [(42, 20), (47, 18), (32, 32)], strict=True):
        # Resampling and compression can shift the fitted sides by a few pixels.
        assert (measurement["length_mm"], measurement["width_mm"]) == pytest.approx(expected, abs=1)

    media_type, encoded = result["annotated_image"].split(",", 1)
    assert media_type == "data:image/png;base64"
    with Image.open(BytesIO(b64decode(encoded))) as annotated:
        assert annotated.size == (650, 950)
        assert annotated.format == "PNG"


def test_pipeline_response_contains_actual_images_and_parameters():
    client = app.test_client()
    sample = client.get("/static/coaster.png")
    assert sample.status_code == 200
    assert sample.mimetype == "image/png"
    original = sample.data
    response = upload(client, BytesIO(original), "coaster.png", "image/png")
    assert response.status_code == 200
    result = response.get_json()
    coaster, = result["objects"]
    assert (coaster["length_mm"], coaster["width_mm"]) == pytest.approx((99.6, 99.4), abs=0.1)
    pipeline = result["pipeline"]
    image, _ = decode_photo(BytesIO(original))
    actual = measure_objects(image)
    images = actual["images"]
    assert set(pipeline["previews"]) == set(images) - {"measurement"}
    assert pipeline["original_size_px"] == [image.shape[1], image.shape[0]]
    assert pipeline["rectified_size_px"] == [901, 1201]
    assert pipeline["region_size_px"] == [650, 950]
    assert pipeline["crop_inset_mm"] == 25
    for parameter in ("otsu_threshold", "min_contour_area_mm2", "min_contour_area_px2"):
        assert pipeline[parameter] == actual[parameter]
    assert pipeline["gaussian_kernel"] == list(actual["gaussian_kernel"])
    assert result["objects"] == actual["objects"]

    for stage, url in pipeline["previews"].items():
        media_type, encoded = url.split(",", 1)
        with Image.open(BytesIO(b64decode(encoded))) as preview:
            if stage == "segmentation":
                assert media_type == "data:image/png;base64"
                np.testing.assert_array_equal(np.asarray(preview), images[stage])
            else:
                assert media_type == "data:image/jpeg;base64"
                assert preview.format == "JPEG"
                assert max(preview.size) <= MAX_PREVIEW_SIDE


@pytest.mark.parametrize("image_format", ["JPEG", "HEIF"])
def test_corrects_exif_orientation_before_resizing(image_format):
    upright = Image.new("RGB", (2100, 800), (200, 30, 20))
    upright.paste((20, 50, 180), (0, 400, 2100, 800))
    stored = upright.transpose(Image.Transpose.ROTATE_90)
    exif = stored.getexif()
    exif[274] = 6  # When reading the stored pixels, rotate 90 degrees clockwise.

    bgr, detected_format = decode_photo(image_bytes(stored, image_format, exif=exif.tobytes()))

    assert detected_format == image_format
    assert bgr.shape == (762, 2000, 3)
    np.testing.assert_allclose(bgr[100, 100], (20, 30, 200), atol=5)
    np.testing.assert_allclose(bgr[650, 100], (180, 50, 20), atol=5)


def test_measures_a_photo_with_exif_rotation():
    with app.open_resource("tests/synthetic-sheet.jpg") as source, Image.open(source) as sample:
        stored = sample.transpose(Image.Transpose.ROTATE_90)
        exif = stored.getexif()
        exif[274] = 6
        stream = image_bytes(stored, "JPEG", exif=exif)

    response = upload(app.test_client(), stream)
    assert response.status_code == 200
    assert response.get_json()["count"] == 3


def test_measures_the_primary_still_in_a_tiled_heic_file():
    with app.open_resource("tests/synthetic-sheet.jpg") as source, Image.open(source) as sample:
        cover = Image.new("RGB", (256, 256), "white")
        stream = image_bytes(cover, "HEIF", save_all=True, append_images=[sample], primary_index=1, tile_size=512)

    with Image.open(stream) as heic:
        assert heic.tell() == 1 and heic.n_frames == 2
        assert heic.info["tiling"]["tile_width"] == 512
    stream.seek(0)
    response = upload(app.test_client(), stream, filename="IMG_0042.HEIC", content_type="image/heic")
    assert response.status_code == 200
    assert response.get_json()["count"] == 3


def test_measures_the_primary_still_in_a_multipicture_jpeg():
    with app.open_resource("tests/synthetic-sheet.jpg") as source, Image.open(source) as sample:
        auxiliary = Image.new("RGB", (250, 300), "grey")
        stream = image_bytes(sample, "MPO", save_all=True, append_images=[auxiliary])

    with Image.open(stream) as photo:
        assert photo.format == "MPO" and photo.n_frames == 2
    stream.seek(0)
    response = upload(app.test_client(), stream, filename="IMG_0042.jpeg")
    assert response.status_code == 200
    assert response.get_json()["count"] == 3


def test_animated_webp_is_rejected():
    first = Image.new("RGB", (64, 64), "black")
    second = Image.new("RGB", (64, 64), "white")
    stream = image_bytes(first, "WEBP", save_all=True, append_images=[second], duration=100)
    response = upload(app.test_client(), stream)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_photo"


def test_decodes_transparent_photo_pixels_on_white():
    photo = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    photo.putpixel((5, 5), (10, 100, 220, 255))
    bgr, _ = decode_photo(image_bytes(photo))
    np.testing.assert_array_equal(bgr[0, 0], (255, 255, 255))
    np.testing.assert_array_equal(bgr[5, 5], (220, 100, 10))


def test_empty_calibrated_sheet_has_zero_objects():
    response = upload(app.test_client(), image_bytes(build_sheet().convert("L")))
    assert response.status_code == 200
    assert response.get_json()["count"] == 0
    assert response.get_json()["objects"] == []


def test_photo_without_markers_returns_calibration_error():
    response = upload(app.test_client(), image_bytes(Image.new("RGB", (320, 400), "white")))
    assert response.status_code == 422
    error = response.get_json()["error"]
    assert error["code"] == "calibration_failed"
    assert "Missing calibration marker IDs" in error["message"]
    assert "A4 sheet downloaded from this page" in error["message"]
    assert "objects" not in response.get_json()
    assert "pipeline" not in response.get_json()


def test_missing_photo_returns_a_clear_error():
    response = app.test_client().post("/api/measure")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "missing_photo"


@pytest.mark.parametrize("stream_content", [b"ordinary text", b"\x89PNG\r\n\x1a\n"])
def test_invalid_or_truncated_image_is_rejected(stream_content, photo_directory):
    response = upload(app.test_client(), BytesIO(stream_content))
    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error["code"] == "invalid_photo"
    assert "HEIC" in error["message"]
    assert not photo_directory.exists()


def test_upload_byte_limit():
    response = upload(app.test_client(), BytesIO(b"x" * (MAX_UPLOAD_BYTES + 1)))
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "upload_too_large"


def test_decoded_pixel_limit_even_below_upload_limit():
    stream = image_bytes(Image.new("1", (5000, 5001)))
    assert stream.getbuffer().nbytes < MAX_UPLOAD_BYTES
    response = upload(app.test_client(), stream)
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "image_too_large"


def test_saves_each_readable_photo_once_even_when_calibration_fails(photo_directory):
    first = image_bytes(Image.new("RGB", (320, 400), "white")).getvalue()
    second = image_bytes(Image.new("RGB", (320, 400), "grey")).getvalue()
    client = app.test_client()

    for data, name in [(first, "first.jpg"), (first, "same-photo.png"), (second, "first.jpg")]:
        response = upload(client, BytesIO(data), filename=name)
        assert response.status_code == 422

    originals = {sha256(data).hexdigest() + ".png": data for data in (first, second)}
    assert {file.name: file.read_bytes() for file in photo_directory.iterdir()} == originals
    name = next(iter(originals))
    assert client.get(f"/local-photos/{name}").status_code == 404
    assert client.get(f"/static/{name}").status_code == 404


def test_reports_when_a_readable_photo_cannot_be_saved(photo_directory):
    photo_directory.write_text("A file is blocking the photo folder.", encoding="utf-8")
    stream = image_bytes(Image.new("RGB", (320, 400), "white"))
    response = upload(app.test_client(), stream)
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "archive_failed"

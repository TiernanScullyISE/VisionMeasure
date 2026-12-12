# VisionMeasure

VisionMeasure is a local web application for estimating the length and width of flat objects from one photograph. Upload a photo of the calibration sheet to see the annotated objects, dimensions and timings.

## Set up on Windows

Use Python 3.14. The app was tested with Python 3.14.2. Open the VisionMeasure folder in VS Code and run these commands in a PowerShell terminal at the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` installs the application dependencies and pytest. To install just the application dependencies, use `requirements.txt` instead.

## Run and test

Start the app from the repository folder:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Select **Try the coaster photo** for a quick laptop demo, or choose your own photograph and select **Measure photo**. Use **Reset** to clear the current result. Press `Ctrl+C` in the terminal to stop the server.

After measuring, select **Inspect CV pipeline**. Choose any of the eight stages or use **Previous** and **Next** to step through them. Compare the original with the rectified or annotated image, then use **Measurement** to see how the first object's actual pixel dimensions were converted to millimetres.

Run the automated tests from the same folder:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Calibration sheet

Open the [A4 calibration sheet](static/calibration_sheet.pdf). To regenerate it, run this from the repository folder:

```powershell
.\.venv\Scripts\python.exe make_sheet.py
```

Print at **100% (Actual size)** on A4 with fit to page turned off. With a ruler, check for **180 mm across** and **240 mm down** between the outermost black marker corners. Keep the sheet flat. Print scaling errors carry through to the estimated dimensions.

## Photograph and upload

Place separate, flat, dark objects in the centre of the sheet. Use even light and keep all four markers visible. The app accepts JPEG, PNG, WebP and HEIC/HEIF still photos. For multi-picture JPEG and HEIF files, it measures the primary still image. The server limits upload requests to 16 MB and decoded photos to 25 megapixels, corrects the photo orientation and scales the longest side down to 2,000 pixels when needed. [Pillow HEIF plugin](https://pillow-heif.readthedocs.io/en/stable/pillow-plugin.html)

**CV processing** times the pipeline on the server after decoding and before encoding. **Upload to results** times the browser from submission until the annotated image has decoded and the result has rendered. The example uses a real overhead photograph of a 97 × 97 mm coaster. It runs through the same pipeline as a new upload. The generated three-shape scene is a test fixture in `tests/synthetic-sheet.jpg`.

The app saves the original bytes of each readable upload in the Git-ignored `local-photos/` folder, including photos that fail calibration. Filenames use the SHA-256 hash of the file contents, so uploading the exact same bytes again uses the existing copy. Reset clears the browser results.

### Live demo on a private network

For the campus demo, connect your laptop to **UL Guest**. From the repository folder in VS Code PowerShell, run:

```powershell
.\run-demo.ps1
```

Ask the lecturer to **join UL Guest on their phone and type the address printed on the `Running on` line**, including `http://` and `:5000`. The script reads your laptop’s current Wi-Fi IPv4 address. Leave the PowerShell terminal open during the demo.

If UL Guest blocks connections between devices, connect both devices to a trusted hotspot and rerun the script. It will print the new address.

## Marker detection and perspective correction

OpenCV reads the black-and-white pattern inside each ArUco marker to identify it and determine its orientation. The code selects one outer corner per marker, in order from the top left clockwise around the sheet. The decoded orientation keeps those corner choices consistent when the photo is rotated. [OpenCV marker detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)

Four non-collinear point pairs define a planar perspective transform (homography). In `vision.py`, these pairs link the observed corners to `(0, 0)`, `(900, 0)`, `(900, 1200)` and `(0, 1200)` in the top-down image, at **5 px/mm**. The output is 901 × 1201 pixels so both endpoints are included. Slicing rows `[125:1075]` and columns `[125:775]` produces a clean measurement region 650 pixels wide and 950 pixels tall. The transform corrects perspective on the sheet plane. Lens distortion and height above the sheet can still affect estimates. [OpenCV geometric image transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

### Object measurement

Call `measure_objects(image)` in `vision.py` with a decoded BGR image of the sheet. It returns the eight pipeline images in order, measurements in pixels and millimetres, and the parameters used in the run.

1. **Greyscale and filtering.** Convert the calibrated crop to one intensity channel. A 5 × 5 Gaussian filter smooths it by averaging neighbouring pixels with more weight near the centre.
2. **Segmentation.** Otsu chooses one threshold for the crop by minimising the intensity variation within the two resulting classes. Inverting the threshold output makes dark objects white in the mask. [OpenCV thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
3. **Contours.** Trace outer boundaries so a washer's hole adds no contour. Filter regions below 10 mm² (250 px²). Mark remaining regions that touch the crop edge in orange and exclude them from measurement. Kept contours appear in green. Touching objects may merge. [OpenCV contour operations](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)
4. **Measurement.** Fit a minimum-area rectangle around each retained contour. The rectangle can rotate to follow the object. Its longer and shorter sides give the length and width. Divide each side in pixels by 5 px/mm, and round only when displaying the values. [OpenCV rotated rectangles](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)

## Evaluation

The **Evaluation** tab reads `docs/evaluation_results.csv` on page load. The six recorded photographs include three views of one square coaster. Timings use the first desktop replay of each file in Edge over localhost. The report uses five passes for timing and counts each photograph once for measurement error.

For new trials, use the [CSV template](docs/evaluation_template.csv). Match one detected box to each ruler-checked object and leave unmatched estimates blank. A note shared by every row appears above the results.

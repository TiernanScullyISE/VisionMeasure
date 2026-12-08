# VisionMeasure

VisionMeasure is a local web application for estimating the length and width of flat objects from one photograph. The Python pipeline now calibrates an image and measures objects. Photo upload from the responsive home page is in development.

## Set up on Windows

Use Python 3.14. The app was tested with Python 3.14.2. In the VS Code PowerShell terminal, run the following:

```powershell
Set-Location 'C:\Users\User\repos\VisionMeasure'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` installs the application dependencies and pytest. To install just the application dependencies, use `requirements.txt` instead.

## Run and test

Start the app from the repository folder:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The VisionMeasure home page should appear. Use `Ctrl+C` in the terminal to stop the server.

Run the automated tests from the same folder:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Calibration sheet

Open the [provisional A4 calibration sheet](static/calibration_sheet.pdf). To regenerate it, run this from the repository folder:

```powershell
.\.venv\Scripts\python.exe make_sheet.py
```

Print at **100% (Actual size)** on A4 with fit to page turned off. With a ruler, check for **180 mm across** and **240 mm down** between the outermost black marker corners. Keep the sheet flat. Print scaling errors carry through to the estimated dimensions.

### Marker detection and perspective correction

OpenCV reads the black-and-white pattern inside each ArUco marker to identify it and determine its orientation. The code selects one outer corner per marker, in order from the top left clockwise around the sheet. The decoded orientation keeps those corner choices consistent when the photo is rotated. [OpenCV marker detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)

Four non-collinear point pairs define a planar perspective transform (homography). In `vision.py`, these pairs link the observed corners to `(0, 0)`, `(900, 0)`, `(900, 1200)` and `(0, 1200)` in the top-down image, at **5 px/mm**. The output is 901 × 1201 pixels so both endpoints are included. Slicing rows `[125:1075]` and columns `[125:775]` produces a clean measurement region 650 pixels wide and 950 pixels tall. The transform corrects perspective on the sheet plane. Lens distortion and height above the sheet can still affect estimates. [OpenCV geometric image transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

### Object measurement

Call `measure_objects(image)` in `vision.py` with a decoded BGR image of the sheet. It returns the eight pipeline images in order, measurements in pixels and millimetres, and the parameters used in the run.

1. **Greyscale and filtering.** Convert the calibrated crop to one intensity channel. A 5 × 5 Gaussian filter smooths it by averaging neighbouring pixels with more weight near the centre.
2. **Segmentation.** Otsu chooses one threshold for the crop by minimising the intensity variation within the two resulting classes. Inverting the threshold output makes dark objects white in the mask. [OpenCV thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
3. **Contours.** Trace outer boundaries so a washer's hole adds no contour. Filter regions below 10 mm² (250 px²). Mark remaining regions that touch the crop edge in orange and exclude them from measurement. Kept contours appear in green. Touching objects may merge. [OpenCV contour operations](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)
4. **Measurement.** Fit a minimum-area rectangle around each retained contour. The rectangle can rotate to follow the object. Its longer and shorter sides give the length and width. Divide each side in pixels by 5 px/mm, and round only when displaying the values. [OpenCV rotated rectangles](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)

# VisionMeasure

VisionMeasure is a local web application for estimating the length and width of flat objects from one photograph. The current build serves the responsive home page. Photo upload and measurement are in development.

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

Run the smoke tests from the same folder:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

from flask import Flask, render_template

app = Flask(__name__)


@app.get("/")
def home():
    """Render the VisionMeasure home page."""
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)

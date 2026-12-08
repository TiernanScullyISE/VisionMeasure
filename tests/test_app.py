from app import app


def test_home_page_loads():
    with app.test_client() as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert b"<title>VisionMeasure</title>" in response.data
    assert b'/static/style.css"' in response.data


def test_home_stylesheet_loads():
    with app.test_client() as client:
        response = client.get("/static/style.css")

    assert response.status_code == 200
    assert response.mimetype == "text/css"

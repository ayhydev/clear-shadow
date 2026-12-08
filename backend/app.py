from pathlib import Path

from flask import Flask, jsonify, request

from backend.models.loader import load_model_for_inference
from backend.services.pipeline import process_image
from backend.utils.image_utils import decode_upload, png_data_url


def create_app():
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    app = Flask(__name__, static_folder=frontend, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    model, size = load_model_for_inference()

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.errorhandler(413)
    def upload_too_large(error):
        return jsonify(error="Upload exceeds 10 MiB."), 413

    @app.post("/api/process")
    def process():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Provide an image in the 'image' field."), 400
        try:
            image = decode_upload(upload.read())
        except ValueError as error:
            return jsonify(error=str(error)), 400
        mask, corrected, status = process_image(image, model, size)
        return jsonify(mask=png_data_url(mask), result=png_data_url(corrected), status=status)

    return app

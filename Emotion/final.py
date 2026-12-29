import base64
import threading
from flask import Flask, Response, jsonify, render_template, request
from video import VideoCamera, analyze_image_bytes

app = Flask(__name__)

_camera = None
_camera_lock = threading.Lock()


def get_camera():
    global _camera
    with _camera_lock:
        if _camera is None:
            _camera = VideoCamera()
        return _camera


@app.route("/")
def index():
    return render_template("index.html")


def gen(camera):
    while True:
        frame = camera.get_frame()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n"
        )


@app.route("/video_feed")
def video_feed():
    camera = get_camera()
    return Response(
        gen(camera),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/stats")
def stats():
    camera = get_camera()
    return jsonify(camera.get_stats())


@app.route("/reset", methods=["POST"])
def reset():
    camera = get_camera()
    camera.reset_stats()
    return jsonify({"status": "ok", "stats": camera.get_stats()})


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    try:
        img_bytes = file.read()
        annotated_bytes, detections = analyze_image_bytes(img_bytes)
        encoded_img = base64.b64encode(annotated_bytes).decode("utf-8")
        return jsonify({
            "image": f"data:image/jpeg;base64,{encoded_img}",
            "detections": detections,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="localhost", port=5000, debug=True, threaded=True, use_reloader=False)

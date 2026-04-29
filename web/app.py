import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

from config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS, MAX_CONTENT_LENGTH
from recognizer import PlateRecognizer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

recognizer = PlateRecognizer()


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "车牌识别服务运行中"})


@app.route('/recognize', methods=['POST'])
def recognize_plate():
    if 'image' not in request.files:
        return jsonify({"success": False, "error": "请求中未找到图片文件，请使用 'image' 作为字段名上传"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "error": "未选择文件"}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": f"不支持的文件类型，仅支持: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"success": False, "error": "无法解码图片，请确认图片格式正确"}), 400

        plates = recognizer.recognize(image)

        if not plates:
            return jsonify({
                "success": True,
                "plates": [],
                "count": 0,
                "message": "图片中未检测到车牌"
            })

        return jsonify({
            "success": True,
            "plates": plates,
            "count": len(plates)
        })

    except Exception as e:
        return jsonify({"success": False, "error": f"服务器内部错误: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

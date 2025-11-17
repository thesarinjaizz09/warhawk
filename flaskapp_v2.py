import os
import subprocess
from flask import Flask, render_template, Response, jsonify, request, session, send_from_directory, abort
from flask_wtf import FlaskForm
from wtforms import FileField, SubmitField
from wtforms.validators import InputRequired
import cv2
import time
from flask_cors import CORS
from werkzeug.utils import secure_filename
from warhawk_fire import detectVideo
from threading import Event
import numpy as np

ai_processing_event = Event()

app = Flask(__name__, static_folder='build', static_url_path='/')
CORS(app)
app.config['SECRET_KEY'] = 'valkyrie'
app.config['UPLOAD_FOLDER'] = 'static/files'

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])
# Use FlaskForm to get input video file  from user
class UploadFileForm(FlaskForm):
    file = FileField("File", validators=[InputRequired()])
    submit = SubmitField("Run")


def generate_frames(path_x=''):
    if not path_x or not os.path.isfile(path_x):
        print(f'Error: Invalid video path {path_x}')
        return

    cap = cv2.VideoCapture(path_x)
    if not cap.isOpened():
        print(f'Error: Unable to open video file {path_x}')
        return

    ai_processing_event.set()  # Set the event to indicate AI processing is running

    try:
        warhawk_output = detectVideo(path_x)
        if not warhawk_output:
            print('Error: detectVideo returned no output')
            return

        for detection_ in warhawk_output:
            if not ai_processing_event.is_set():
                break  # Exit the loop if AI processing has been stopped

            if detection_ is None or detection_.size == 0:
                print('Error: Detection frame is empty')
                continue

            ref, buffer = cv2.imencode('.jpg', detection_)
            if not ref:
                print('Error: cv2.imencode failed')
                continue

            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    except Exception as e:
        print(f'Error during video processing: {e}')
    finally:
        cap.release()

def generate_frames_web(path_x):
    yolo_output = detectVideo(path_x)
    for detection_ in yolo_output:
        ref, buffer = cv2.imencode('.jpg', detection_)

        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def generate_original_frames(path_x):
    if not path_x or not os.path.isfile(path_x):
        print(f'Error: Invalid video path {path_x}')
        return

    cap = cv2.VideoCapture(path_x)
    if not cap.isOpened():
        print(f'Error: Unable to open video file {path_x}')
        return

    try:
        while True:
            if not ai_processing_event.is_set():
                break  # Exit the loop if AI processing has been stopped

            ret, frame = cap.read()
            if not ret:
                break

            ref, buffer = cv2.imencode('.jpg', frame)
            if not ref:
                print('Error: cv2.imencode failed')
                continue

            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    except Exception as e:
        print(f'Error during video processing: {e}')
    finally:
        cap.release()

@app.route('/original_video', methods=['GET'])
def original_video():
    video_path = session.get('video_path', None)
    if not video_path or not os.path.isfile(video_path):
        print(f'Error: Original video file not found at path {video_path}')
        return Response(
            b'Error: Original video file not found',
            mimetype='text/plain'
        )
    return Response(generate_original_frames(video_path), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video', methods=['GET'])
def video():
    video_path = session.get('video_path', None)
    if not video_path or not os.path.isfile(video_path):
        print(f'Error: Video file not found at path {video_path}')
        return Response(
            b'Error: Video file not found',
            mimetype='text/plain'
        )
    return Response(generate_frames(path_x=video_path), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        print('Got Request')
        form = UploadFileForm()
        if True:
            # print('Got Request2')
            try:
                file = form.file.data
                file_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), app.config['UPLOAD_FOLDER'],
                                         secure_filename(file.filename))
                print(f'Saving file to {file_path}')  # Debugging line
                file.save(file_path)
                session['video_path'] = file_path
                session['video_uploaded'] = True
                print(f'Successfully set video_path to {file_path}')  # Debugging line
            except Exception as e:
                print(f'Error during file handling: {e}')  # Debugging line
                session['video_uploaded'] = False
        else:
            session['video_uploaded'] = False
    return send_from_directory('build', 'index.html')

@app.route('/logs/<log_type>')
def stream_logs(log_type):
    def generate():
        filename = f"{log_type}_detections_{time.time()}.txt"
        try:
            with open(filename, 'r') as file:
                while True:
                    line = file.readline()
                    if not line:
                        time.sleep(0.1)  # Sleep briefly to avoid tight loop
                        continue
                    yield f"data: {line}\n\n"  # Properly format the SSE data
        except FileNotFoundError:
            yield "data: Log file not found\n\n"

    return Response(generate(), mimetype='text/event-stream')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('build', path)

@app.route('/kill', methods=['POST'])
def stop_ai():
    ai_processing_event.clear()  # Clear the event to stop AI processing
    return jsonify({"status": "AI processing stopped"})

def generate_video():
    # Use ffmpeg to receive the RTMP stream and output it as a video file
    process = subprocess.Popen([
        'ffmpeg',
        '-i', 'rtmp://localhost/live/stream',
        '-f', 'image2pipe',
        '-pix_fmt', 'bgr24',
        '-vcodec', 'rawvideo', '-'
    ], stdout=subprocess.PIPE)

    while True:
        # Read frame-by-frame
        in_bytes = process.stdout.read(1280 * 720 * 3)
        if not in_bytes:
            break
        frame = np.frombuffer(in_bytes, np.uint8).reshape([720, 1280, 3])
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
        
def generate_video2():
    print("Starting RTMP stream")
    cap = cv2.VideoCapture('rtmp://localhost/live/stream')
    
    if not cap.isOpened():
        print("Error: Unable to open RTMP stream")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to read frame from RTMP stream")
            break

        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            print("Error: Unable to encode frame to JPEG")
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
    
    cap.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_video(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/view_text/<filename>')
def view_text_file(filename):
    # Path to your text files
    file_path = f'/home/sarin/PycharmProjects/pythonProject/Avatar/logs/spacevision_detections.txt'

    try:
        with open(file_path, 'r') as file:
            file_content = file.read()
        return Response(file_content, content_type='text/plain')
    except FileNotFoundError:
        abort(404, description="File not found")

generate_video2()

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')

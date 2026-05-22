# Python Face Recognition System

A complete beginner-friendly face recognition project using OpenCV and the
`face_recognition` library. It reads training images from `known_faces`, detects
faces from a live webcam feed, and displays each person's name in real time.

## Project Structure

```text
FaceRecognitionProject/
|
+-- main.py
+-- known_faces/
|   +-- Rahul.jpg
|   +-- Aman.jpg
|   +-- Priya.jpg
+-- requirements.txt
+-- README.md
```

The repository includes an empty `known_faces` folder marker. Add your own
images there before running the app.

## Features

- Detects faces from a live webcam feed.
- Recognizes known faces using images stored in `known_faces`.
- Uses the image file name as the person's display name.
- Displays the real name above recognized faces.
- Displays `Unknown` for faces that do not match the known images.
- Draws rectangles around every detected face.
- Resizes frames for better real-time performance.
- Handles missing folders, empty folders, unreadable images, and training images
  where no face is detected.

## Installation

### 1. Install Python

Install Python 3.10 or 3.11 from:

https://www.python.org/downloads/

During installation on Windows, enable:

```text
Add python.exe to PATH
```

Then verify Python is installed:

```bash
python --version
pip --version
```

### 2. Open the Project Folder

```bash
cd FaceRecognitionProject
```

If your terminal is currently in `D:\fd`, use:

```bash
cd D:\fd\FaceRecognitionProject
```

### 3. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

You can also install the packages manually:

```bash
pip install opencv-python==4.10.0.84 face-recognition==1.3.0 numpy==1.26.4
```

## Important Windows Note for `face_recognition`

The `face_recognition` package depends on `dlib`. On some Windows machines,
installing `dlib` directly with pip can fail if build tools are missing.

Recommended options:

1. Use Python 3.10 or 3.11.
2. Install Visual Studio Build Tools with C++ build tools.
3. If pip still fails, install `dlib` from a prebuilt wheel that matches your
   Python version and Windows architecture, then run:

```bash
pip install face-recognition==1.3.0
```

## Add Known Faces

Create or open the `known_faces` folder and add clear front-facing images.
Each image file name becomes the person's name in the webcam window.

Examples:

```text
known_faces/
+-- Rahul.jpg
+-- Aman.jpg
+-- Priya.jpg
```

Tips for best accuracy:

- Use one clear face per image.
- Use front-facing photos with good lighting.
- Avoid sunglasses, heavy blur, and extreme side angles.
- If a person is not recognized reliably, add a clearer image.

## How to Run

From inside the project folder:

```bash
python main.py
```

The webcam window will open. Press `q` to quit.

### Optional Run Commands

Use a different webcam:

```bash
python main.py --camera 1
```

Use stricter recognition:

```bash
python main.py --tolerance 0.45
```

Use faster processing:

```bash
python main.py --scale 0.20 --process-every 3
```

Use the CNN detector, which can be more accurate but is usually slower on CPU:

```bash
python main.py --model cnn
```

## VS Code Setup

1. Open VS Code.
2. Select `File > Open Folder`.
3. Open `FaceRecognitionProject`.
4. Install the official Python extension from Microsoft.
5. Open the terminal in VS Code with `Terminal > New Terminal`.
6. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

7. Select the interpreter:

```text
Ctrl+Shift+P -> Python: Select Interpreter -> .venv
```

8. Install dependencies:

```powershell
pip install -r requirements.txt
```

9. Run the program:

```powershell
python main.py
```

## How It Works

1. The app scans the `known_faces` folder.
2. For each image, it detects the face and creates a face encoding.
3. The webcam starts and each frame is resized for faster processing.
4. Faces are detected in the resized frame.
5. Each detected face is compared with the known encodings.
6. If the best match is close enough, the stored name is displayed.
7. Otherwise, the label is shown as `Unknown`.

## Troubleshooting

### Webcam does not open

- Close other apps using the camera.
- Try another camera index:

```bash
python main.py --camera 1
```

- Check operating system camera permissions.

### Everyone is shown as Unknown

- Try a higher tolerance:

```bash
python main.py --tolerance 0.55
```

- Use clearer training photos.
- Make sure the training image file contains the correct person's face.

### Wrong person is recognized

- Use a lower tolerance:

```bash
python main.py --tolerance 0.45
```

- Use better quality training images.
- Keep only one face in each training image.

### No face detected in training image

- Use a brighter, front-facing image.
- Crop the image so the face is larger.
- Avoid profile photos and heavy shadows.

## Future Upgrade Suggestions

- Attendance system with CSV or Excel export.
- SQLite, PostgreSQL, or MySQL database integration.
- Unknown face alert with screenshot capture.
- Email, SMS, or Telegram notifications for unknown visitors.
- Admin panel for adding and removing known people.
- Multiple images per person for better accuracy.
- Login system for secure access.
- Face recognition logs with timestamps.
- Dashboard showing daily, weekly, and monthly attendance.
- Anti-spoofing checks to reduce photo or video replay attacks.
- Support for IP cameras or CCTV streams.

## requirements.txt Content

```text
opencv-python==4.10.0.84
face-recognition==1.3.0
numpy==1.26.4
```

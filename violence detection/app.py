import cv2
from ultralytics import YOLO
import os
import asyncio
from aiogram import Bot
from aiogram.types import FSInputFile
from datetime import datetime
import sqlite3

# Telegram Bot Setup
TOKEN = "8134112684:AAGuDqmjkVKsoKR9QS6gTzZV8VUyerJp5u8" 
CHAT_ID = "5794827430"

# Load the YOLOv8 model (adjust path to your model)
model = YOLO('C:\\Users\\Lenovo\\Documents\\violence detection\\violence detection\\Yolo_nano_weights.pt')

# SQLite DB setup
db_connection = sqlite3.connect('violence_detection.db', check_same_thread=False)
cursor = db_connection.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS video_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT,
    timestamp TEXT
)
''')
db_connection.commit()

def store_video_metadata(file_path):
    """Store recorded video metadata in SQLite DB."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cursor.execute('INSERT INTO video_records (file_path, timestamp) VALUES (?, ?)', (file_path, timestamp))
    db_connection.commit()

# Async function to send video to Telegram
async def send_video_to_telegram(video_path):
    if os.path.exists(video_path):
        bot = Bot(token=TOKEN)
        try:
            video_file = FSInputFile(video_path)
            await bot.send_video(chat_id=CHAT_ID, video=video_file, caption="📹 Violence Detected! Here is the recorded video.")
            print(f"✅ Video sent: {video_path}")
        except Exception as e:
            print(f"❌ Error sending video: {e}")
        finally:
            await bot.session.close()
    else:
        print(f"❌ Error: Video file {video_path} not found.")

def detect_violence_live():
    """
    Detects violence (class ID 1) in live video feed from the webcam.
    """
    # Open the webcam
    cap = cv2.VideoCapture(0)  # 0 for default webcam

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    is_recording = False
    video_writer = None
    output_video_folder = "violence_event_videos"
    os.makedirs(output_video_folder, exist_ok=True)
    recording_start_time = None
    video_path = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Run YOLOv8 inference on the frame
        results = model(frame)

        # Extract the detection results (bounding boxes)
        for detection in results[0].boxes:
            class_id = int(detection.cls)  # Get the class ID of the detection
            confidence = float(detection.conf)  # Get the confidence score of the detection

            # Check if it's class_id 1 AND confidence > 0.85
            if class_id == 1 and confidence > 0.85:
                x1, y1, x2, y2 = map(int, detection.xyxy[0].tolist())  # Convert tensor to list before unpacking

                # Draw the bounding box and label on the frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red box for class 1
                cv2.putText(frame, f'Violence {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Start recording if not already recording
                if not is_recording:
                    is_recording = True
                    recording_start_time = datetime.now()
                    video_filename = f"violence_{recording_start_time.strftime('%Y%m%d%H%M%S')}.avi"
                    video_path = os.path.join(output_video_folder, video_filename)
                    fourcc = cv2.VideoWriter_fourcc(*'XVID')
                    video_writer = cv2.VideoWriter(video_path, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
                    print("⚠️ Violence detected! Starting video recording...")

                # Write frame to video
                if video_writer is not None:
                    video_writer.write(frame)

        # Stop recording after 10 seconds
        if is_recording and recording_start_time:
            elapsed_time = (datetime.now() - recording_start_time).total_seconds()
            if elapsed_time >= 10:
                is_recording = False
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    print("✅ 10 seconds of recording completed. Stopping recording.")

                    # Store video metadata
                    store_video_metadata(video_path)

                    # Send video to Telegram
                    asyncio.run(send_video_to_telegram(video_path))

        # Display the frame
        cv2.imshow('Violence Detection', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    if video_writer is not None:
        video_writer.release()
    cap.release()
    cv2.destroyAllWindows()
    db_connection.close()
    print("Database connection closed.")

# Execute live detection directly
if __name__ == "__main__":
    detect_violence_live()

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import os
import cv2
import time
import requests
import numpy as np
import hailo
from hailo_apps_infra.hailo_rpi_common import (
    get_caps_from_pad,
    get_numpy_from_video_frame,
    disable_qos
)
from hailo_apps_infra.gstreamer_helper_pipelines import (
    QUEUE,
    SOURCE_PIPELINE,
    INFERENCE_PIPELINE,
    USER_CALLBACK_PIPELINE,
    DISPLAY_PIPELINE,
    GStreamerApp,
    app_callback_class,
)

# ================= KONFIGURASI =================
LAPTOP_IP = "192.168.1.19"  # <--- GANTI IP LAPTOP KAMU
SERVER_API_URL = f"http://{LAPTOP_IP}:5000/api/update-camera"
ROOM_NAME = "Ruang A"
CAMERA_TYPE = "door"
LINE_POS_RATIO = 0.5  # Posisi Garis (0.5 Tengah)

# Variabel Global Counter
entered_ids = set()
exited_ids = set()
track_history = {}
count_in = 0
count_out = 0
last_send_time = 0

# --- CLASS CALLBACK (TEMPAT LOGIKA KITA) ---
class UserAppCallback(app_callback_class):
    def __init__(self):
        super().__init__()

    # Fungsi ini dipanggil setiap frame oleh Hailo
    def app_callback(self, pad, info, user_data):
        global count_in, count_out, last_send_time, track_history
        
        buffer = info.get_buffer()
        if buffer is None:
            return Gst.PadProbeReturn.OK

        # 1. Ambil Frame Gambar & Deteksi AI
        format, width, height = get_caps_from_pad(pad)
        frame = None
        
        # Ambil ROI (Region of Interest) / Hasil Deteksi
        roi = hailo.get_roi_from_buffer(buffer)
        detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

        # Jika butuh menggambar manual (Opsional, berat di Gstreamer callback)
        # frame = get_numpy_from_video_frame(buffer, format, width, height)

        line_pos = int(width * LINE_POS_RATIO)
        
        # 2. Logika Tracking Sederhana (Centroid Tracking)
        # Hailo punya tracker bawaan, tapi untuk simpel kita pakai logika ID mapping
        # Di sini kita asumsikan detection punya ID dari tracker pipeline (lihat bawah)
        
        current_ids = []
        
        for detection in detections:
            label = detection.get_label()
            if label != "person": continue # Hanya orang

            # Koordinat Bounding Box (Normalized 0.0 - 1.0)
            bbox = detection.get_bbox()
            x1 = int(bbox.xmin() * width)
            y1 = int(bbox.ymin() * height)
            x2 = int(bbox.xmax() * width)
            y2 = int(bbox.ymax() * height)
            
            cx = int((x1 + x2) / 2)
            cy = int(y2)
            
            # Kita perlu ID. Jika pipeline tracker aktif, kita bisa ambil ID object
            # Tapi mengakses ID tracker hailo via Python agak rumit.
            # Kita pakai Centroid Tracking Sederhana di sini:
            
            # Cari ID terdekat di history (Simple Distance Matching)
            track_id = -1
            min_dist = 100
            
            for hid, hx in track_history.items():
                dist = abs(cx - hx)
                if dist < min_dist:
                    min_dist = dist
                    track_id = hid
            
            # Jika tidak ada yang dekat, buat ID baru
            if track_id == -1:
                track_id = int(time.time() * 1000) % 10000 
            
            current_ids.append(track_id)
            
            # --- LOGIKA GARIS (Sama seperti sebelumnya) ---
            if track_id in track_history:
                prev_x = track_history[track_id]
                
                # Masuk (Kiri ke Kanan)
                if prev_x < line_pos and cx >= line_pos:
                    if track_id not in entered_ids:
                        entered_ids.add(track_id)
                        count_in += 1
                        print(f"➡️ HAILO DETECT: Masuk ID {track_id}")
                
                # Keluar (Kanan ke Kiri)
                elif prev_x > line_pos and cx <= line_pos:
                    if track_id not in exited_ids:
                        exited_ids.add(track_id)
                        count_out += 1
                        print(f"⬅️ HAILO DETECT: Keluar ID {track_id}")

            track_history[track_id] = cx
            
            # Kita modifikasi label di video agar menampilkan ID
            detection.set_label(f"ID: {track_id}")

        # Bersihkan history lama
        track_history = {k: v for k, v in track_history.items() if k in current_ids}

        # 3. Kirim ke Laptop (API) - Non blocking (Try-Except)
        if time.time() - last_send_time > 1.0:
            try:
                # Kita tidak pakai 'requests' langsung di sini karena bisa bikin lag video
                # Idealnya pakai Thread terpisah, tapi untuk simpel kita timeout cepat
                import threading
                def send_data():
                    try:
                        inside = max(0, count_in - count_out)
                        payload = {
                            "room_name": ROOM_NAME, "type": CAMERA_TYPE,
                            "total_in": count_in, "total_out": count_out, "count": inside
                        }
                        requests.post(SERVER_API_URL, json=payload, timeout=0.1)
                    except: pass
                
                t = threading.Thread(target=send_data)
                t.start()
                last_send_time = time.time()
            except: pass

        return Gst.PadProbeReturn.OK

# --- MAIN APP ---
if __name__ == "__main__":
    # Pipeline GStreamer (Bahasa alien untuk mengatur jalur video)
    # Source -> HailoNet (YOLO) -> Tracker -> Draw -> Display/Stream
    
    # Kita gunakan model yolov8n yang sudah didownload tadi
    hef_path = os.path.join(os.getcwd(), 'resources/yolov8n.hef')

    app = GStreamerApp(
        UserAppCallback,
        user_data=None
    )

    # Setup Pipeline
    # Kita tambahkan 'hailotracker' agar tracking ID lebih stabil
    pipeline = (
        SOURCE_PIPELINE() +
        INFERENCE_PIPELINE(
            hef_path=hef_path,
            post_process_so=os.path.join(os.getcwd(), 'resources/libyolo_hailortpp_post.so'),
            batch_size=1,
            config_json=os.path.join(os.getcwd(), 'resources/yolov8n.json'),
            additional_params=" ! hailotracker name=hailo_tracker keep-past-metadata=true " 
        ) +
        USER_CALLBACK_PIPELINE() +
        DISPLAY_PIPELINE(video_sink="autovideosink") # Tampil di layar HDMI Pi
        # Jika mau stream ke laptop via UDP, ganti 'autovideosink' dengan:
        # " ! videoconvert ! x264enc tune=zerolatency bitrate=500 ! mpegtsmux ! udpsink host=10.10.10.5 port=1234"
    )

    print(f"🚀 Menjalankan Hailo AI Counter...")
    app.run(pipeline)
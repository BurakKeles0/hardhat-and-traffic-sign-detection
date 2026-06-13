import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import os
import uuid
import json
import base64
import subprocess  # Eğitim kodunu çalıştırmak için
import sys
from streamlit_drawable_canvas import st_canvas
import time

# --- AYARLAR ---
API_URL = "http://127.0.0.1:8000"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Proje kök dizini
SAVE_DIR_FIXED = os.path.join(BASE_DIR, "dataset_v2", "fixed")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "src", "train_active.py")

CANVAS_WIDTH = 800
os.makedirs(SAVE_DIR_FIXED, exist_ok=True)

st.set_page_config(page_title="AI Detection Lab v2", layout="wide")

# --- RENKLER ---
LABEL_COLORS = {"Hardhat": "#00FF00", "No-Hardhat": "#FF0000", "Traffic": "#0000FF", "Unknown": "#808080"}


# --- FONKSİYONLAR ---
def draw_boxes(image, predictions):
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    for pred in predictions:
        box, label, score = pred['box'], pred['label'], pred['score']
        color = LABEL_COLORS.get(label, "#FFFF00")
        draw.rectangle(box, outline=color, width=4)
        text = f"{label} ({score:.2f})"
        bbox = draw.textbbox((box[0], box[1]), text, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((box[0], box[1]), text, fill="white", font=font)
    return img_copy


# --- SIDEBAR (EĞİTİM PANELİ) ---
st.sidebar.title("⚙️ Kontrol Paneli")
confidence_threshold = st.sidebar.slider("Güven Eşiği", 0.1, 1.0, 0.60, 0.05)

st.sidebar.markdown("---")
st.sidebar.header("Modeli İyileştir")

# Bekleyen dosya sayısı
pending_files = len([f for f in os.listdir(SAVE_DIR_FIXED) if f.endswith('.jpg')])
st.sidebar.info(f"Düzeltilen Fotoğraflar: {pending_files} adet")

if pending_files > 0:
    if st.sidebar.button("Eğitimi Başlat", type="primary"):
        st.sidebar.warning("Eğitim başlıyor... Lütfen bekleyin.")

        # 1. Eğitim Scriptini Çalıştır
        with st.spinner("Model hatalarınızı öğreniyor..."):
            process = subprocess.Popen(
                [sys.executable, TRAIN_SCRIPT],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # Logları ekrana bas
            logs_expander = st.expander("Eğitim Logları", expanded=True)
            log_text = ""
            active_log = logs_expander.empty()

            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    log_text += line
                    active_log.code(log_text[-1000:])  # Son 1000 karakteri göster

            if process.returncode == 0:
                st.success("✅ Eğitim başarıyla tamamlandı!")

                with st.spinner("Dosya yazılıyor ve API hazırlanıyor... (3sn)"):
                    time.sleep(3)

                should_rerun = False

                # 2. API'yi Yenile
                try:
                    resp = requests.post(f"{API_URL}/reload_model")
                    if resp.status_code == 200:
                        st.toast("API yeni modeli yükledi!", icon="🔥")
                        should_rerun = True
                    else:
                        st.error(f"API Yenileme Hatası: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("API'ye ulaşılamadı!")
                except Exception as e:
                    st.error(f"Beklenmedik Hata: {e}")


            else:
                st.error("❌ Eğitim sırasında hata oluştu.")
                st.error(process.stderr.read())
else:
    st.sidebar.write("Eğitim için önce hatalı tahminleri düzeltip kaydetmelisiniz.")

# --- ANA EKRAN (UPLOAD & PREDICT) ---
st.title("👷 Hardhat & Traffic Detection ")

if 'step' not in st.session_state: st.session_state.step = "upload"
if 'image' not in st.session_state: st.session_state.image = None
if 'prediction' not in st.session_state: st.session_state.prediction = None

uploaded_file = st.file_uploader("Test Görseli", type=["jpg", "png"])
if uploaded_file:
    if st.session_state.image is None:
        st.session_state.image = Image.open(uploaded_file).convert("RGB")
        st.session_state.step = "ready"

if st.session_state.step == "ready" or st.session_state.step == "verify":
    if st.button("Analiz Et", type="primary"):
        img_bytes = io.BytesIO()
        st.session_state.image.save(img_bytes, format='JPEG')

        # Hata yakalamayı özelleştiriyoruz
        try:
            # 1. İsteği Gönder
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": ("image.jpg", img_bytes.getvalue(), "image/jpeg")},
                params={"threshold": confidence_threshold}
            )

            # 2. Cevabı Kontrol Et
            if response.status_code == 200:
                st.session_state.prediction = response.json()
                st.session_state.step = "verify"
                st.rerun()
            else:
                st.error(f"API Hatası: {response.text}")

        except requests.exceptions.ConnectionError:
            # Sadece bağlantı hatası varsa "API Kapalı" de
            st.error("  Bağlantı Hatası: API'ye ulaşılamıyor. 'api_v2.py' çalışıyor mu?")
        except Exception as e:
            # Rerun hatası haricindeki diğer hataları göster
            # Streamlit'in Rerun hatasını görmezden gelmemiz lazım
            if "RerunData" not in str(type(e)):
                st.error(f"Beklenmedik Hata: {e}")

# --- DOĞRULAMA & DÜZELTME ---
if st.session_state.step == "verify":
    col1, col2 = st.columns([3, 1])
    with col1:
        st.image(draw_boxes(st.session_state.image, st.session_state.prediction), use_column_width=True)
        with st.expander("🔍 Modelin Gözünden Gör"):
            st.info("Modelin nereye odaklandığını görmek için butona basın.")
            if st.button("Heatmap Oluştur"):
                with st.spinner("hesaplanıyor..."):
                    img_bytes = io.BytesIO()
                    st.session_state.image.save(img_bytes, format='JPEG')
                    files = {"file": ("image.jpg", img_bytes.getvalue(), "image/jpeg")}
                    params = {"threshold": 0.20}  # Düşük eşik

                    try:
                        resp = requests.post(f"{API_URL}/explain", files=files, params=params)
                        if resp.status_code == 200:
                            data = resp.json()
                            if "heatmap_base64" in data:
                                heatmap_data = base64.b64decode(data["heatmap_base64"])
                                st.image(Image.open(io.BytesIO(heatmap_data)), caption="EigenCAM Heatmap",
                                         use_column_width=True)
                            else:
                                st.warning("Heatmap üretilemedi (Nesne bulunamadı).")
                        else:
                            st.error(f"Hata: {resp.text}")
                    except Exception as e:
                        st.error(f"Bağlantı Hatası: {e}")
    with col2:
        if st.button("✏️ Düzelt / Kaydet"):
            st.session_state.step = "correct"
            st.rerun()

if st.session_state.step == "correct":
    st.info("Kutuları düzenleyip 'Kaydet' butonuna basın.")

    # Canvas Hazırlığı
    orig_w, orig_h = st.session_state.image.size
    scale = CANVAS_WIDTH / orig_w
    resized = st.session_state.image.resize((CANVAS_WIDTH, int(orig_h * scale)))

    # İlk Çizim
    if 'canvas_init' not in st.session_state:
        objs = []
        for p in st.session_state.prediction:
            x1, y1, x2, y2 = p['box']
            label = p['label']
            color = LABEL_COLORS.get(label, "#000000")
            objs.append({
                "type": "rect", "left": x1 * scale, "top": y1 * scale,
                "width": (x2 - x1) * scale, "height": (y2 - y1) * scale,
                "stroke": color, "strokeWidth": 3, "fill": "rgba(0,0,0,0)", "label": label
            })
        st.session_state.canvas_init = {"version": "4.4.0", "objects": objs, "background": ""}

    # Araçlar
    lbl = st.radio("Etiket:", ["Hardhat", "No-Hardhat", "Traffic"], horizontal=True)
    mode = st.radio("Mod:", ["Düzenle", "Yeni Çiz"], horizontal=True)

    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)", stroke_width=3, stroke_color=LABEL_COLORS[lbl],
        background_image=resized, initial_drawing=st.session_state.canvas_init,
        update_streamlit=True, height=int(orig_h * scale), width=CANVAS_WIDTH,
        drawing_mode="transform" if mode == "Düzenle" else "rect",
        key="editor"
    )

    if st.button("Kaydet", type="primary"):
        if canvas.json_data:
            unique_id = uuid.uuid4().hex
            # Resmi Kaydet
            st.session_state.image.save(os.path.join(SAVE_DIR_FIXED, f"{unique_id}.jpg"))

            # JSON Oluştur
            final_data = []
            for o in canvas.json_data["objects"]:
                x1 = int(o["left"] / scale)
                y1 = int(o["top"] / scale)
                x2 = int((o["left"] + o["width"] * o.get("scaleX", 1)) / scale)
                y2 = int((o["top"] + o["height"] * o.get("scaleY", 1)) / scale)

                # Renkten etiket bul
                c = o["stroke"].upper()
                l = "Hardhat" if c == "#00FF00" else (
                    "No-Hardhat" if c == "#FF0000" else ("Traffic" if c == "#0000FF" else lbl))
                final_data.append({"box": [x1, y1, x2, y2], "label": l})

            with open(os.path.join(SAVE_DIR_FIXED, f"{unique_id}.json"), 'w') as f:
                json.dump(final_data, f)

            st.success("Kaydedildi! Yan menüden eğitimi başlatabilirsiniz.")
            del st.session_state.canvas_init
            st.session_state.image = None
            st.session_state.step = "upload"
            st.rerun()
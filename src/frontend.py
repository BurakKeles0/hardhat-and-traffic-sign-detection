import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import os
import uuid
import json
import base64  # <-- Eklendi
from streamlit_drawable_canvas import st_canvas

# --- AYARLAR ---
API_URL = "http://127.0.0.1:8000"
SAVE_DIR_CORRECT = "dataset/correct"
SAVE_DIR_FIXED = "dataset/fixed"
CANVAS_WIDTH = 800

os.makedirs(SAVE_DIR_CORRECT, exist_ok=True)
os.makedirs(SAVE_DIR_FIXED, exist_ok=True)

st.set_page_config(page_title="Hardhat Labelling", layout="wide")
st.title("👷 Hardhat Detection & Data Labelling")


# --- YARDIMCI FONKSİYONLAR ---
def draw_boxes_on_image(image, predictions):
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for pred in predictions:
        box = pred['box']
        label = pred['label']
        score = pred['score']
        color = "#00FF00" if label == "Hardhat" else "#FF0000"

        draw.rectangle(box, outline=color, width=3)
        text = f"{label} ({score:.2f})"
        text_bbox = draw.textbbox((box[0], box[1]), text, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((box[0], box[1]), text, fill="white", font=font)
    return img_copy


def create_initial_drawing(predictions, scale_factor):
    objects = []
    for pred in predictions:
        box = pred['box']
        label = pred['label']
        color = "#00FF00" if label == "Hardhat" else "#FF0000"

        x1 = box[0] * scale_factor
        y1 = box[1] * scale_factor
        w = (box[2] - box[0]) * scale_factor
        h = (box[3] - box[1]) * scale_factor

        obj = {
            "type": "rect", "left": x1, "top": y1, "width": w, "height": h,
            "fill": "rgba(0, 0, 0, 0)", "stroke": color, "strokeWidth": 2,
            "selectable": True, "evented": True, "hasControls": True, "hasBorders": True, "lockRotation": True
        }
        objects.append(obj)
    return {"version": "4.4.0", "objects": objects, "background": ""}


# --- SESSION STATE ---
if 'prediction' not in st.session_state: st.session_state.prediction = None
if 'image' not in st.session_state: st.session_state.image = None
if 'step' not in st.session_state: st.session_state.step = "upload"

# ==============================================================================
# ADIM 1: YÜKLEME VE TAHMİN
# ==============================================================================
uploaded_file = st.file_uploader("Görsel Yükle", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and st.session_state.step == "upload":
    if st.button("Tahmin Et", type="primary"):
        image = Image.open(uploaded_file).convert("RGB")
        st.session_state.image = image
        st.session_state.img_id = uuid.uuid4().hex

        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        files = {"file": ("image.jpg", img_bytes.getvalue(), "image/jpeg")}

        with st.spinner("Model çalışıyor..."):
            try:
                response = requests.post(f"{API_URL}/predict", files=files)
                if response.status_code == 200:
                    st.session_state.prediction = response.json()
                    st.session_state.step = "verify"
                    st.rerun()
                else:
                    st.error(f"Hata: {response.text}")
            except Exception as e:
                st.error(f"Bağlantı hatası: {e}")

# ==============================================================================
# ADIM 2: DOĞRULAMA (VE GRAD-CAM)
# ==============================================================================
if st.session_state.step == "verify":
    col1, col2 = st.columns([3, 1])
    with col1:
        annotated_img = draw_boxes_on_image(st.session_state.image, st.session_state.prediction)
        st.image(annotated_img, caption="Model Tahmini", use_column_width=True)

        # --- YENİ GRAD-CAM BUTONU ---
        if st.button("🔍 Model Nereye Bakıyor? (Grad-CAM)"):
            with st.spinner("Analiz yapılıyor... (Backbone Attention)"):
                img_bytes = io.BytesIO()
                st.session_state.image.save(img_bytes, format='JPEG')
                files = {"file": ("image.jpg", img_bytes.getvalue(), "image/jpeg")}

                try:
                    resp = requests.post(f"{API_URL}/explain", files=files)
                    if resp.status_code == 200:
                        data = resp.json()
                        if "heatmap_base64" in data:
                            heatmap_data = base64.b64decode(data["heatmap_base64"])
                            heatmap_image = Image.open(io.BytesIO(heatmap_data))
                            st.image(heatmap_image, caption="Grad-CAM: Backbone Attention Map", use_column_width=True)
                        else:
                            st.warning(data.get("message", "Heatmap üretilemedi."))
                    else:
                        st.error(f"API Hatası: {resp.text}")
                except Exception as e:
                    st.error(f"Bağlantı hatası: {e}")

    with col2:
        st.write("### Kararın?")
        if st.button("✅ Doğru", use_container_width=True):
            unique_id = uuid.uuid4().hex
            st.session_state.image.save(os.path.join(SAVE_DIR_CORRECT, f"{unique_id}.jpg"))
            with open(os.path.join(SAVE_DIR_CORRECT, f"{unique_id}.json"), 'w') as f:
                json.dump(st.session_state.prediction, f)
            st.toast("Kaydedildi!", icon="✅")
            st.session_state.prediction = None
            st.session_state.image = None
            st.session_state.step = "upload"
            st.rerun()

        if st.button("❌ Yanlış / Eksik", use_container_width=True):
            st.session_state.step = "correct"
            st.rerun()

# ==============================================================================
# ADIM 3: DÜZELTME
# ==============================================================================
if st.session_state.step == "correct":
    if "canvas_initialized" not in st.session_state: st.session_state.canvas_initialized = False

    st.info("Kutuları düzenleyin.")
    orig_w, orig_h = st.session_state.image.size
    target_width = CANVAS_WIDTH if orig_w > CANVAS_WIDTH else orig_w
    scale_factor = target_width / orig_w
    target_height = int(orig_h * scale_factor)
    resized_image = st.session_state.image.resize((target_width, target_height))

    if 'canvas_init' not in st.session_state:
        st.session_state.canvas_init = create_initial_drawing(st.session_state.prediction, scale_factor)

    label_choice = st.radio("Nesne:", ["Hardhat", "No-Hardhat"], horizontal=True)
    stroke_color = "#00FF00" if label_choice == "Hardhat" else "#FF0000"
    mode = st.radio("Mod:", ["Düzenle", "Yeni Kutu"], horizontal=True)

    init_drawing = st.session_state.canvas_init if not st.session_state.canvas_initialized else None

    canvas_result = st_canvas(
        fill_color="rgba(0,0,0,0)", stroke_width=2, stroke_color=stroke_color,
        background_image=resized_image, initial_drawing=init_drawing,
        update_streamlit=True, height=target_height, width=target_width,
        drawing_mode="transform" if mode == "Düzenle" else "rect",
        key=f"canvas_{st.session_state.img_id}",
    )

    if canvas_result.json_data is not None:
        if len(canvas_result.json_data.get("objects", [])) > 0:
            st.session_state.canvas_init = canvas_result.json_data
            if not st.session_state.canvas_initialized: st.session_state.canvas_initialized = True

    if st.button("💾 Düzeltmeyi Kaydet", type="primary"):
        if canvas_result.json_data is not None:
            unique_id = uuid.uuid4().hex
            st.session_state.image.save(os.path.join(SAVE_DIR_FIXED, f"{unique_id}.jpg"))
            final_annotations = []
            for obj in canvas_result.json_data["objects"]:
                real_x1 = int(obj["left"] / scale_factor)
                real_y1 = int(obj["top"] / scale_factor)
                real_x2 = int((obj["left"] + obj["width"] * obj.get("scaleX", 1)) / scale_factor)
                real_y2 = int((obj["top"] + obj["height"] * obj.get("scaleY", 1)) / scale_factor)

                final_label = "Hardhat" if obj["stroke"] == "#00FF00" else "No-Hardhat"
                final_annotations.append({"box": [real_x1, real_y1, real_x2, real_y2], "label": final_label})

            with open(os.path.join(SAVE_DIR_FIXED, f"{unique_id}.json"), 'w') as f:
                json.dump(final_annotations, f)

            st.success(f"Düzeltme kaydedildi! Oran: {1 / scale_factor:.2f}x")
            del st.session_state.canvas_init
            st.session_state.step = "upload"
            st.session_state.prediction = None
            st.session_state.image = None
            st.rerun()
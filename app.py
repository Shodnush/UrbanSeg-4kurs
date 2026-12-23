import io
import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
st.set_page_config(page_title="UrbanSeg", page_icon="🏙️", layout="wide")

@st.cache_resource(show_spinner="Загрузка модели при первом запуске...")
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return processor, model, device

def palette_color(i):
    import colorsys
    return tuple(int(x * 255) for x in colorsys.hsv_to_rgb((i * 0.61803398875) % 1, 0.7, 0.95))

def run_segmentation(image, processor, model, device):
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(
            logits, size=(image.height, image.width),
            mode="bilinear", align_corners=False
        )
        return logits.argmax(dim=1)[0].cpu().numpy()

def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

st.title("🏙️ UrbanSeg")
st.subheader("Семантическая сегментация урбанизированных территорий")
st.write("Загрузите фотографию улицы или городской сцены. Программа выделит распознанные объекты разными цветами.")
alpha = st.sidebar.slider("Прозрачность наложения", 0.1, 0.9, 0.45, 0.05)
st.sidebar.info("Модель: SegFormer-B0, набор классов ADE20K")

upload = st.file_uploader("Загрузить изображение", type=["jpg", "jpeg", "png"])
if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Исходное изображение", use_container_width=True)
    if st.button("Выполнить сегментацию", type="primary"):
        try:
            processor, model, device = load_model()
            with st.spinner("Выполняется анализ изображения..."):
                mask = run_segmentation(image, processor, model, device)
                labels = model.config.id2label
                color_array = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
                for class_id in np.unique(mask):
                    color_array[mask == class_id] = palette_color(int(class_id))
                color_mask = Image.fromarray(color_array)
                overlay = Image.blend(image, color_mask, alpha)

            st.success(f"Готово. Устройство: {device.upper()}")
            left, right = st.columns(2)
            left.image(color_mask, caption="Цветная карта сегментации", use_container_width=True)
            right.image(overlay, caption="Сегментация поверх исходного фото", use_container_width=True)

            unique, counts = np.unique(mask, return_counts=True)
            total = mask.size
            result = [{
                "Класс объекта": labels.get(int(i), f"Класс {int(i)}"),
                "Доля изображения, %": round(int(n) * 100 / total, 2),
                "Пикселей": int(n)
            } for i, n in sorted(zip(unique, counts), key=lambda x: x[1], reverse=True)]
            st.markdown("### Результаты распознавания")
            st.dataframe(result, use_container_width=True, hide_index=True)

            a, b = st.columns(2)
            a.download_button("Скачать цветную маску", png_bytes(color_mask),
                              "urbanseg_mask.png", "image/png", use_container_width=True)
            b.download_button("Скачать итоговое изображение", png_bytes(overlay),
                              "urbanseg_overlay.png", "image/png", use_container_width=True)
        except Exception as error:
            st.error("Ошибка при обработке. Проверьте подключение к интернету и установку библиотек.")
            st.exception(error)
else:
    st.info("Загрузите фотографию городской местности, чтобы начать.")

st.divider()
st.caption("Учебный прототип. Используется предварительно обученная SegFormer-B0: программа выполняет сегментацию, но не обучает модель.")

import base64
import io
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from streamlit.components.v1 import declare_component


class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.flatten(x)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "improvedCNN_finetuned.pth"
CANVAS_COMPONENT = declare_component("digit_canvas_v2", path=str(BASE_DIR / "canvas_component"))


@st.cache_resource
def load_model():
    model = ImprovedCNN()
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess_canvas(data_url: str):
    encoded = data_url.split(",", 1)[1]
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("L")

    # Center digit like MNIST-style inputs.
    bbox = image.getbbox()
    if bbox:
        left, upper, right, lower = bbox
        width = right - left
        height = lower - upper
        margin = int(max(width, height) * 0.2)
        left = max(0, left - margin)
        upper = max(0, upper - margin)
        right = min(image.width, right + margin)
        lower = min(image.height, lower + margin)
        cropped = image.crop((left, upper, right, lower))
        size = max(cropped.width, cropped.height)
        square = Image.new("L", (size, size), 0)
        square.paste(cropped, ((size - cropped.width) // 2, (size - cropped.height) // 2))
        image = square.resize((28, 28), Image.Resampling.LANCZOS)
    else:
        image = image.resize((28, 28), Image.Resampling.LANCZOS)

    arr = np.array(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - 0.1307) / 0.3081
    return image, tensor


def predict(model, tensor):
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    pred = int(torch.argmax(probs).item())
    confidence = float(probs[pred].item() * 100)
    return pred, confidence, probs.cpu().numpy(), elapsed_ms


st.set_page_config(page_title="MNIST Digit AI", layout="wide")
st.title("Распознавание цифры")
st.caption("Нарисуйте цифру пальцем или мышью. Модель: best_model.pth")

if "stats" not in st.session_state:
    st.session_state.stats = {
        "total": 0,
        "correct_like": 0,  # placeholder not used; keep simple counts
        "last_ms": None,
        "counts": {str(i): 0 for i in range(10)},
    }

model = load_model()

st.subheader("Рисование")
canvas_value = CANVAS_COMPONENT(
    key="canvas_v2", default=None,
    image=st.session_state.get("processed_image"),
    result=st.session_state.get("canvas_result"),
)
st.caption("Холст подстраивается под экран телефона. Нарисуйте цифру пальцем и отпустите.")

st.subheader("Результат")
if canvas_value:
    try:
        proc_image, tensor = preprocess_canvas(canvas_value)
        pred, confidence, probs, elapsed_ms = predict(model, tensor)
    except Exception as exc:
        message = f"Не удалось обработать рисунок: {exc}"
        if st.session_state.get("processed_image") != canvas_value:
            st.session_state.processed_image = canvas_value
            st.session_state.canvas_result = message
            st.rerun()
        st.error(message)
    else:
        if st.session_state.get("processed_image") != canvas_value:
            st.session_state.processed_image = canvas_value
            st.session_state.canvas_result = f"Предсказание: {pred} · уверенность {confidence:.1f}%"
            st.rerun()

        prev = st.session_state.get("last_canvas")
        if prev != canvas_value:
            st.session_state.last_canvas = canvas_value
            st.session_state.stats["total"] += 1
            st.session_state.stats["counts"][str(pred)] += 1
            st.session_state.stats["last_ms"] = elapsed_ms

        st.metric("Предсказание", str(pred))
        st.metric("Уверенность", f"{confidence:.2f}%")
        st.image(proc_image, caption="Вход модели (28x28)", width=140)

        prob_df = {
            "Цифра": list(range(10)),
            "Вероятность, %": [float(p * 100) for p in probs],
        }
        st.bar_chart(prob_df, x="Цифра", y="Вероятность, %", height=260)
else:
    st.info("Ожидаю рисунок.")

st.subheader("Статистика")
stats = st.session_state.stats
c1, c2, c3 = st.columns(3)
c1.metric("Всего предсказаний", stats["total"])
c2.metric("Последнее время, мс", f"{stats['last_ms']:.2f}" if stats["last_ms"] is not None else "-")
most_common = max(stats["counts"], key=stats["counts"].get) if stats["total"] else "-"
c3.metric("Чаще всего", most_common)
st.table({"Цифра": list(stats["counts"].keys()), "Количество": list(stats["counts"].values())})

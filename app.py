"""Iris SVM — nhận diện loài hoa Iris từ 4 số đo, kèm ảnh làm hồ sơ mẫu.

Ứng dụng một file của đề tài "Support Vector Machines for Iris Dataset Classification".
Mô hình: Pipeline(StandardScaler + SVC linear, C=100) huấn luyện trên dữ liệu Fisher (1936).

Chạy:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import io
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "svm_iris_linear.joblib"
SAMPLE_DIR = APP_DIR / "samples"
REF_DIR = APP_DIR / "ref_images"

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
KEYS = ["sl", "sw", "pl", "pw"]
LABELS = ["Dài đài hoa", "Rộng đài hoa", "Dài cánh hoa", "Rộng cánh hoa"]
# Ảnh thật từ Wikimedia Commons (giấy phép tự do, ghi nguồn theo yêu cầu của giấy phép)
SPECIES = [
    dict(sci="Iris setosa", vi="Diên vĩ Setosa", color="#2563EB",
         desc="Cánh hoa (phần dựng đứng) rất nhỏ và hẹp; đài hoa ngắn nhưng rộng.",
         photo="setosa.jpg", credit="Ảnh: Денис Анисимов (Denis Anisimov) · Public domain · "
         "[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Irissetosa1.jpg)"),
    dict(sci="Iris versicolor", vi="Diên vĩ Versicolor", color="#16A34A",
         desc="Kích thước trung bình; dễ nhầm với virginica khi số đo nằm gần ranh giới.",
         photo="versicolor.jpg", credit="Ảnh: Danielle Langlois · "
         "[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) · "
         "[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Iris_versicolor_3.jpg)"),
    dict(sci="Iris virginica", vi="Diên vĩ Virginica", color="#DB2777",
         desc="Cánh hoa dài và rộng nhất trong 3 loài.",
         photo="virginica.jpg", credit="Ảnh: C T Johansson · "
         "[CC BY 3.0](https://creativecommons.org/licenses/by/3.0) · "
         "[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:IMG_7911-Iris_virginica.jpg)"),
]
LOW_CONFIDENCE = 0.70
CARD_CM = (8.560, 5.398)  # thẻ ATM / CCCD chuẩn ISO ID-1

st.set_page_config(page_title="Iris SVM", page_icon="🌸", layout="wide")


# =====================================================================
# Dữ liệu & mô hình
# =====================================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    df = load_iris(as_frame=True).frame
    df["species"] = df["target"].map(lambda k: SPECIES[k]["sci"])
    return df


def train_model(df: pd.DataFrame) -> Pipeline:
    """Huấn luyện lại đúng cấu hình đề tài (dùng khi file model không tương thích phiên bản)."""
    idx_train, _ = train_test_split(np.arange(len(df)), test_size=0.30, random_state=42, stratify=df["target"])
    model = Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(kernel="linear", C=100.0, probability=True, random_state=42))])
    return model.fit(df.loc[idx_train, FEATURES], df.loc[idx_train, "target"])


@st.cache_resource
def load_model() -> tuple[Pipeline, str]:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = joblib.load(MODEL_PATH)
        if any("InconsistentVersion" in type(w.message).__name__ for w in caught):
            raise RuntimeError("scikit-learn version mismatch")
        return model, f"Đã tải `{MODEL_PATH.name}`"
    except Exception:
        return train_model(load_data()), "Huấn luyện lại khi khởi động (cùng cấu hình đề tài)"


@st.cache_data
def valid_ranges() -> pd.DataFrame:
    """Khoảng giá trị của dữ liệu Fisher, nới rộng 15% — ngoài khoảng này mẫu không giống Iris."""
    d = load_data()[FEATURES]
    span = d.max() - d.min()
    return pd.DataFrame({"min": d.min() - 0.15 * span, "max": d.max() + 0.15 * span})


# =====================================================================
# Đo giúp từ ảnh (tùy chọn): giấy trắng + thẻ ATM + đài hoa/cánh hoa tách rời
# =====================================================================
@st.cache_data(show_spinner=False)
def auto_measure(rgb: np.ndarray) -> tuple[list[float] | None, np.ndarray, str]:
    h, w = rgb.shape[:2]
    if max(h, w) > 1600:
        s = 1600 / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    dist = np.clip(np.maximum(255 - hsv[:, :, 2], hsv[:, :, 1]), 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(cv2.GaussianBlur(dist, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, max(h, w) // 300 | 1),) * 2)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)

    objs = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area < 0.0002 * h * w or x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        rect = cv2.minAreaRect(c)
        L, W = max(rect[1]), min(rect[1])
        objs.append(dict(box=cv2.boxPoints(rect).astype(np.int32), L=L, W=W, area=area,
                         rectness=area / max(L * W, 1e-6), aspect=L / max(W, 1e-6)))

    out = rgb.copy()
    cards = [o for o in objs if o["rectness"] > 0.85 and abs(o["aspect"] - CARD_CM[0] / CARD_CM[1]) < 0.25]
    if not cards:
        return None, out, "Không tìm thấy thẻ ATM/CCCD trong ảnh."
    card = max(cards, key=lambda o: o["area"])
    ppc = (card["L"] / CARD_CM[0] + card["W"] / CARD_CM[1]) / 2
    rest = sorted([o for o in objs if o is not card], key=lambda o: o["area"], reverse=True)[:2]
    if len(rest) < 2:
        return None, out, "Cần ít nhất 2 vật ngoài thẻ: 1 đài hoa và 1 cánh hoa."
    sepal, petal = sorted(rest, key=lambda o: o["L"], reverse=True)  # đài hoa luôn dài hơn cánh hoa

    for o, name, color in [(card, "The", (37, 99, 235)), (sepal, "Dai hoa", (22, 163, 74)),
                           (petal, "Canh hoa", (219, 39, 119))]:
        cv2.drawContours(out, [o["box"]], -1, color, 3)
        label = name if o is card else f"{name} {o['L'] / ppc:.1f}x{o['W'] / ppc:.1f}cm"
        cx, cy = o["box"].mean(axis=0).astype(int)
        cv2.putText(out, label, (cx - 80, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return [sepal["L"] / ppc, sepal["W"] / ppc, petal["L"] / ppc, petal["W"] / ppc], out, f"Tỉ lệ {ppc:.1f} px/cm"


# =====================================================================
# Trạng thái ô nhập & các callback
# =====================================================================
for k in KEYS:
    st.session_state.setdefault(k, None)
st.session_state.setdefault("unit", "cm")
st.session_state.setdefault("_unit_prev", "cm")
st.session_state.setdefault("history", [])


def factor() -> float:
    return 10.0 if st.session_state.unit == "mm" else 1.0


def set_values_cm(values_cm: list[float]) -> None:
    for k, v in zip(KEYS, values_cm):
        st.session_state[k] = round(v * factor(), 1 if factor() == 10 else 2)


def on_unit_change() -> None:
    ratio = (10.0 if st.session_state.unit == "mm" else 1.0) / (10.0 if st.session_state._unit_prev == "mm" else 1.0)
    for k in KEYS:
        if st.session_state[k] is not None:
            st.session_state[k] = round(st.session_state[k] * ratio, 2)
    st.session_state._unit_prev = st.session_state.unit


def fill_example(target: int) -> None:
    d = load_data()
    row = d[d["target"] == target].sample(1, random_state=np.random.randint(1_000_000)).iloc[0]
    set_values_cm([row[f] for f in FEATURES])


def swap_sepal_petal() -> None:
    s = st.session_state
    s.sl, s.pl = s.pl, s.sl
    s.sw, s.pw = s.pw, s.sw


def clear_values() -> None:
    for k in KEYS:
        st.session_state[k] = None


# =====================================================================
# Thành phần giao diện
# =====================================================================
GUIDE_SVG = """
<svg viewBox="0 0 560 270" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:560px;color:inherit">
  <style>text{font-family:sans-serif;font-size:13px;fill:currentColor}.b{font-weight:700}.s{font-size:11.5px;opacity:.8}</style>
  <defs><marker id="ar" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M0,0L10,5L0,10z" fill="currentColor"/></marker></defs>
  <!-- Bông hoa nhìn nghiêng -->
  <line x1="125" y1="262" x2="125" y2="150" stroke="#16a34a" stroke-width="5"/>
  <ellipse cx="72" cy="168" rx="58" ry="20" transform="rotate(32 72 168)" fill="#7c3aed"/>
  <ellipse cx="178" cy="168" rx="58" ry="20" transform="rotate(-32 178 168)" fill="#7c3aed"/>
  <ellipse cx="125" cy="182" rx="19" ry="48" fill="#6d28d9"/>
  <line x1="125" y1="150" x2="125" y2="196" stroke="#facc15" stroke-width="5" stroke-linecap="round"/>
  <ellipse cx="106" cy="92" rx="15" ry="44" transform="rotate(-14 106 92)" fill="#c4b5fd"/>
  <ellipse cx="144" cy="92" rx="15" ry="44" transform="rotate(14 144 92)" fill="#c4b5fd"/>
  <ellipse cx="125" cy="86" rx="14" ry="47" fill="#ddd6fe"/>
  <line x1="150" y1="58" x2="205" y2="30" stroke="currentColor"/>
  <text x="208" y="28" class="b">Cánh hoa (petal)</text>
  <text x="208" y="44" class="s">3 cánh nhỏ, DỰNG ĐỨNG ở giữa</text>
  <line x1="205" y1="196" x2="232" y2="224" stroke="currentColor"/>
  <text x="200" y="240" class="b">Đài hoa (sepal)</text>
  <text x="200" y="256" class="s">3 cánh TO, RỦ XUỐNG phía ngoài</text>
  <!-- Cách đo -->
  <text x="360" y="72" class="b">Đo đài hoa</text>
  <path d="M370 110 Q430 78 520 110 Q430 142 370 110z" fill="#7c3aed"/>
  <line x1="370" y1="152" x2="520" y2="152" stroke="currentColor" marker-start="url(#ar)" marker-end="url(#ar)"/>
  <text x="425" y="168" class="s">chiều dài</text>
  <line x1="440" y1="88" x2="440" y2="132" stroke="#fff" stroke-width="1.5" marker-start="url(#ar)" marker-end="url(#ar)"/>
  <text x="456" y="98" class="s" style="fill:#fff">rộng nhất</text>
  <text x="360" y="198" class="b">Đo cánh hoa</text>
  <path d="M385 225 Q430 208 495 225 Q430 242 385 225z" fill="#c4b5fd"/>
  <line x1="385" y1="256" x2="495" y2="256" stroke="currentColor" marker-start="url(#ar)" marker-end="url(#ar)"/>
</svg>
"""


def result_card(proba: np.ndarray) -> None:
    k = int(proba.argmax())
    sp = SPECIES[k]
    st.markdown(
        f"""<div style="border-left:6px solid {sp['color']};padding:.8rem 1.1rem;border-radius:10px;
        background:rgba(127,127,127,.08);margin-bottom:.6rem">
        <div style="font-size:.85rem;opacity:.75">Kết quả dự đoán từ số đo</div>
        <div style="font-size:1.7rem;font-weight:700;color:{sp['color']}">{sp['sci']}</div>
        <div>{sp['vi']} — độ tin cậy <b>{proba[k]:.1%}</b></div>
        <div style="font-size:.9rem;opacity:.8;margin-top:.3rem">{sp['desc']}</div></div>""",
        unsafe_allow_html=True,
    )
    fig = go.Figure(go.Bar(x=proba[::-1], y=[s["sci"] for s in SPECIES[::-1]], orientation="h",
                           marker_color=[s["color"] for s in SPECIES[::-1]],
                           text=[f"{p:.1%}" for p in proba[::-1]], textposition="auto"))
    fig.update_layout(height=160, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(range=[0, 1], tickformat=".0%"))
    st.plotly_chart(fig, width="stretch")


def boundary_plot(model: Pipeline, x: list[float], plane: str) -> go.Figure:
    """Lát cắt 2D của biên quyết định SVM: cố định 2 đặc trưng còn lại bằng số đo của người dùng."""
    df = load_data()
    i, j = (2, 3) if plane == "petal" else (0, 1)
    gx = np.linspace(df[FEATURES[i]].min() - 0.5, df[FEATURES[i]].max() + 0.5, 160)
    gy = np.linspace(max(0, df[FEATURES[j]].min() - 0.5), df[FEATURES[j]].max() + 0.5, 120)
    xx, yy = np.meshgrid(gx, gy)
    grid = np.tile(x, (xx.size, 1))
    grid[:, i], grid[:, j] = xx.ravel(), yy.ravel()
    zz = model.predict(pd.DataFrame(grid, columns=FEATURES)).reshape(xx.shape)

    colors = [s["color"] for s in SPECIES]
    fig = go.Figure(go.Heatmap(x=gx, y=gy, z=zz, showscale=False, opacity=0.18, hoverinfo="skip",
                               colorscale=[[0, colors[0]], [0.33, colors[0]], [0.34, colors[1]],
                                           [0.66, colors[1]], [0.67, colors[2]], [1, colors[2]]]))
    for k, sp in enumerate(SPECIES):
        d = df[df["target"] == k]
        fig.add_scatter(x=d[FEATURES[i]], y=d[FEATURES[j]], mode="markers", name=sp["sci"],
                        marker=dict(color=sp["color"], size=7, opacity=0.75))
    fig.add_scatter(x=[x[i]], y=[x[j]], mode="markers", name="Mẫu của bạn",
                    marker=dict(symbol="star", size=20, color="#facc15", line=dict(color="black", width=1.5)))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.18),
                      xaxis_title=LABELS[i] + " (cm)", yaxis_title=LABELS[j] + " (cm)")
    return fig


def nearest_samples(model: Pipeline, x: list[float], n: int = 5) -> pd.DataFrame:
    df = load_data()
    scaler = model.named_steps["scaler"]
    dist = np.linalg.norm(scaler.transform(df[FEATURES]) - scaler.transform(pd.DataFrame([x], columns=FEATURES)), axis=1)
    near = df.assign(dist=dist).nsmallest(n, "dist")
    return pd.DataFrame({"Mẫu #": near.index + 1, "Loài": near["species"],
                         **{LABELS[t]: near[f] for t, f in enumerate(FEATURES)},
                         "Khoảng cách (chuẩn hóa)": near["dist"].round(3)})


def report_html(x: list[float], proba: np.ndarray, warnings_: list[str], photo: bytes | None, note: str) -> str:
    k = int(proba.argmax())
    sp = SPECIES[k]
    img = ""
    if photo:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        im.thumbnail((900, 900))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        img = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
    rows = "".join(f"<tr><td>{LABELS[t]}</td><td>{v:.2f} cm</td></tr>" for t, v in enumerate(x))
    probs = "".join(f"<tr><td>{s['sci']}</td><td>{p:.1%}</td></tr>" for s, p in zip(SPECIES, proba))
    warn = "".join(f"<li>{html.escape(w)}</li>" for w in warnings_)
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Phiếu nhận diện Iris</title>
<style>body{{font-family:Arial,sans-serif;max-width:760px;margin:24px auto;padding:0 16px;color:#111}}
h1{{font-size:22px;margin:0}}.muted{{color:#666;font-size:13px}}img{{max-width:100%;border-radius:8px;margin:12px 0}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}td{{border:1px solid #ddd;padding:6px 10px}}
.res{{border-left:6px solid {sp['color']};padding:10px 14px;background:#f6f6f6;margin:12px 0}}
.res b{{color:{sp['color']};font-size:20px}}</style></head><body>
<h1>🌸 Phiếu nhận diện hoa Iris</h1>
<div class="muted">Thời gian: {datetime.now():%d/%m/%Y %H:%M} · Mô hình: SVM tuyến tính (C=100) trên dữ liệu Fisher (1936)</div>
{img}
<h3>Số đo</h3><table>{rows}</table>
<div class="res">Kết quả: <b>{sp['sci']}</b> ({sp['vi']}) — độ tin cậy {proba[k]:.1%}</div>
<h3>Xác suất từng loài</h3><table>{probs}</table>
{f'<h3>Lưu ý</h3><ul>{warn}</ul>' if warn else ''}
{f'<p><i>Ghi chú: {html.escape(note)}</i></p>' if note else ''}
<p class="muted">Kết quả dựa hoàn toàn trên 4 số đo; ảnh chỉ dùng làm hồ sơ đối chiếu.</p>
</body></html>"""


# =====================================================================
# Trang chính
# =====================================================================
model, model_source = load_model()

with st.sidebar:
    st.header("🌸 Iris SVM")
    st.write("Nhận diện 3 loài *Iris setosa, versicolor, virginica* từ 4 số đo đài hoa và cánh hoa.")
    st.caption(f"**Mô hình:** SVM tuyến tính, C=100 + chuẩn hóa StandardScaler  \n{model_source}")
    st.caption("**Dữ liệu huấn luyện:** 150 mẫu do E. Anderson đo, R. A. Fisher công bố năm 1936 "
               "(bản `sklearn.datasets.load_iris`).")
    st.divider()
    st.caption("⚠️ Kết quả dựa hoàn toàn trên số đo bạn nhập. Ảnh chỉ để lưu hồ sơ và đối chiếu, "
               "mô hình **không** nhìn ảnh. Mô hình chỉ biết 3 loài trên, không nhận diện hoa khác.")

st.title("🌸 Nhận diện hoa Iris bằng SVM")

# ---------- Bước 1: ảnh ----------
st.subheader("① Ảnh mẫu hoa (không bắt buộc)")
src = st.radio("Nguồn ảnh", ["Không dùng ảnh", "Tải ảnh lên", "Ảnh mẫu (thử đo tự động)"],
               horizontal=True, label_visibility="collapsed")
photo: bytes | None = None
if src == "Tải ảnh lên":
    up = st.file_uploader("Ảnh JPG/PNG/WEBP, tối đa 10 MB", type=["jpg", "jpeg", "png", "webp"])
    photo = up.getvalue() if up else None
elif src.startswith("Ảnh mẫu"):
    samples = sorted(SAMPLE_DIR.glob("*.jpg"))
    pick = st.selectbox("Chọn ảnh mẫu", samples, format_func=lambda p: p.name) if samples else None
    photo = pick.read_bytes() if pick else None

if photo:
    try:
        photo_rgb = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB"))
    except Exception:
        st.error("Không đọc được file ảnh.")
        photo, photo_rgb = None, None
if photo:
    c_img, c_auto = st.columns([1, 1])
    c_img.image(photo_rgb, width="stretch", caption="Ảnh hồ sơ mẫu")
    with c_auto:
        with st.expander("📏 Đo giúp từ ảnh này (cần thẻ ATM/CCCD, đài và cánh hoa tách rời trên giấy trắng)"):
            values, annotated, msg = auto_measure(photo_rgb)
            st.image(annotated, width="stretch", caption=msg)
            if values:
                st.write(", ".join(f"{LABELS[t]}: **{v:.2f} cm**" for t, v in enumerate(values)))
                st.button("Điền các số đo này vào bước ②", on_click=set_values_cm, args=(values,))
            else:
                st.info("Không đo tự động được ảnh này. Hãy đo bằng thước và nhập ở bước ②.")

# ---------- Bước 2: số đo ----------
st.subheader("② Nhập 4 số đo")
c_guide, c_input = st.columns([1, 1])
with c_guide:
    st.markdown(GUIDE_SVG, unsafe_allow_html=True)
    st.caption("Lưu ý ở hoa Iris: cánh **to rủ xuống** là *đài hoa*, cánh **nhỏ dựng đứng** mới là *cánh hoa*. "
               "Đo chiều dài từ gốc đến đầu cánh, chiều rộng ở chỗ rộng nhất.")
with c_input:
    st.radio("Đơn vị", ["cm", "mm"], key="unit", horizontal=True, on_change=on_unit_change)
    mx, step = (150.0, 1.0) if st.session_state.unit == "mm" else (15.0, 0.1)
    g = st.columns(2)
    for t, k in enumerate(KEYS):
        g[t % 2].number_input(f"{LABELS[t]} ({st.session_state.unit})", 0.0, mx, step=step, key=k,
                              placeholder="nhập số đo...")
    st.caption("Chưa có hoa thật? Điền thử một mẫu ngẫu nhiên từ dữ liệu Fisher:")
    b = st.columns(4)
    for t, sp in enumerate(SPECIES):
        b[t].button(sp["sci"].split()[1], on_click=fill_example, args=(t,), width="stretch")
    b[3].button("Xóa", on_click=clear_values, width="stretch")

# ---------- Bước 3: kết quả ----------
st.subheader("③ Kết quả")
raw = [st.session_state[k] for k in KEYS]
if any(v is None for v in raw):
    st.info("Nhập đủ 4 số đo để xem kết quả.")
    st.stop()
x = [v / factor() for v in raw]
if any(v <= 0 for v in x):
    st.error("Số đo phải lớn hơn 0.")
    st.stop()

notes: list[str] = []
if x[0] < x[2]:
    notes.append("Đài hoa đang ngắn hơn cánh hoa — điều này không xảy ra ở cả 3 loài Iris. "
                 "Có thể bạn đã nhập đảo đài hoa và cánh hoa.")
    st.warning("⚠️ " + notes[-1])
    st.button("🔄 Đổi chỗ số đo đài hoa ↔ cánh hoa", on_click=swap_sepal_petal)
if st.session_state.unit == "cm" and max(x) > 12:
    notes.append("Có số đo lớn hơn 12 cm — có thể bạn nhập theo mm. Hãy đổi đơn vị sang mm.")
    st.warning("⚠️ " + notes[-1])
rng = valid_ranges()
outside = [LABELS[t] for t, f in enumerate(FEATURES) if not rng.loc[f, "min"] <= x[t] <= rng.loc[f, "max"]]
if outside:
    notes.append(f"{', '.join(outside)} nằm ngoài khoảng của hoa Iris trong dữ liệu Fisher — "
                 "kết quả không đáng tin, mẫu có thể không phải 1 trong 3 loài này.")
    st.error("⛔ " + notes[-1])

proba = model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0]
order = np.argsort(proba)[::-1]
if proba[order[0]] < LOW_CONFIDENCE:
    notes.append(f"Độ tin cậy thấp: mẫu nằm gần ranh giới giữa {SPECIES[order[0]]['sci']} và "
                 f"{SPECIES[order[1]]['sci']}. Nên đo thêm 1–2 bông khác để đối chiếu.")
    st.warning("⚠️ " + notes[-1])

c_res, c_ref = st.columns([1, 1])
with c_res:
    result_card(proba)
with c_ref:
    # Ảnh thật của loài dự đoán (và loài đứng thứ 2 khi độ tin cậy thấp) để người dùng tự đối chiếu
    shown = [order[0], order[1]] if proba[order[0]] < LOW_CONFIDENCE else [order[0]]
    if photo:
        shown = [None] + shown
    cols = st.columns(len(shown))
    for col, k in zip(cols, shown):
        with col:
            if k is None:
                st.image(photo_rgb, width="stretch")
                st.caption("**Ảnh bạn gửi**")
            else:
                st.image(str(REF_DIR / SPECIES[k]["photo"]), width="stretch")
                st.caption(f"**{SPECIES[k]['sci']}** ({proba[k]:.0%}) — ảnh thật để đối chiếu  \n"
                           f"{SPECIES[k]['credit']}")
    if not photo:
        st.caption("Gửi ảnh ở bước ① để đặt cạnh ảnh thật và lưu cùng phiếu nhận diện.")

st.markdown("**Vì sao mô hình chọn loài này?**")
t1, t2, t3 = st.tabs(["Mặt phẳng cánh hoa", "Mặt phẳng đài hoa", "Mẫu gần nhất trong dữ liệu"])
with t1:
    st.plotly_chart(boundary_plot(model, x, "petal"), width="stretch")
    st.caption("Nền màu là vùng quyết định của SVM khi giữ nguyên số đo đài hoa của bạn; "
               "chấm tròn là 150 mẫu Fisher; ngôi sao là mẫu của bạn. Cánh hoa là cặp đặc trưng phân biệt mạnh nhất.")
with t2:
    st.plotly_chart(boundary_plot(model, x, "sepal"), width="stretch")
    st.caption("Cùng cách vẽ nhưng giữ nguyên số đo cánh hoa. Ở mặt phẳng này các loài chồng lấn nhiều hơn.")
with t3:
    st.dataframe(nearest_samples(model, x), width="stretch", hide_index=True)
    st.caption("Khoảng cách Euclid sau chuẩn hóa — đúng không gian mà SVM sử dụng.")

# ---------- Bước 4: phiếu & lịch sử ----------
st.subheader("④ Phiếu nhận diện & lịch sử")
note = st.text_input("Ghi chú cho mẫu (địa điểm, ngày hái...)", "")
c1, c2 = st.columns(2)
c1.download_button("⬇️ Tải phiếu nhận diện (HTML, in ra PDF được)",
                   report_html(x, proba, notes, photo, note).encode("utf-8"),
                   f"phieu_iris_{datetime.now():%Y%m%d_%H%M%S}.html", "text/html", width="stretch")
if c2.button("💾 Thêm vào lịch sử phiên này", width="stretch"):
    k = int(proba.argmax())
    st.session_state.history.append({
        "Thời gian": datetime.now().strftime("%H:%M:%S"), **{LABELS[t]: round(v, 2) for t, v in enumerate(x)},
        "Kết quả": SPECIES[k]["sci"], "Độ tin cậy": f"{proba[k]:.1%}", "Có ảnh": "✓" if photo else "",
        "Cảnh báo": len(notes), "Ghi chú": note,
    })
    st.toast("Đã thêm vào lịch sử")
if st.session_state.history:
    hist = pd.DataFrame(st.session_state.history)
    st.dataframe(hist, width="stretch", hide_index=True)
    st.download_button("⬇️ Tải lịch sử (CSV)", hist.to_csv(index=False).encode("utf-8-sig"),
                       "lich_su_iris.csv", "text/csv")
    st.caption("Lịch sử chỉ lưu trong phiên trình duyệt này, không lưu lên máy chủ. Tải CSV để giữ lại.")

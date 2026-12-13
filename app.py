"""PixelLab Phase 1 Streamlit uygulaması."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from components.sidebar import render_sidebar
from src.morphology import (
    create_comparison_figure,
    figure_to_png_bytes,
    morphology_results,
    closing,
    dilation,
    erosion,
    morphological_gradient,
    opening,
)
from src.transformations import center_crop_percent, crop_image, flip_image, normalize_image, resize_image, to_grayscale
from src.utils import decode_uploaded_image, image_metadata, sample_images

st.set_page_config(page_title="PixelLab", page_icon="▣", layout="wide", initial_sidebar_state="expanded")


def init_state() -> None:
    defaults = {"original_image": None, "processed_image": None, "image_metadata": {}, "selected_operation": "Grayscale (Gri Tonlama)", "processing_time": 0.0, "operation_history": [], "source_name": "", "source_signature": "", "morphology_compare": False}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_image(image: np.ndarray, filename: str) -> None:
    st.session_state.original_image = image.copy()
    st.session_state.processed_image = image.copy()
    st.session_state.image_metadata = image_metadata(image, filename)
    st.session_state.operation_history = []
    st.session_state.processing_time = 0.0
    st.session_state.source_name = filename


def display_image(image: np.ndarray, caption: str) -> None:
    st.image(image, caption=caption, clamp=True, use_container_width=True)


def render_controls(image: np.ndarray) -> tuple[str, dict]:
    operation = st.selectbox("İşlem", ["Grayscale (Gri Tonlama)", "Resize (Yeniden Boyutlandır)", "Crop (Kırpma)", "Flip (Çevirme)", "Normalization (Normalizasyon)"])
    params: dict = {}
    if operation.startswith("Resize"):
        c1, c2 = st.columns(2)
        params["width"] = c1.number_input("Genişlik", min_value=1, max_value=10000, value=int(image.shape[1]))
        params["height"] = c2.number_input("Yükseklik", min_value=1, max_value=10000, value=int(image.shape[0]))
        params["keep_aspect"] = st.checkbox("En-boy oranını koru")
    elif operation.startswith("Crop"):
        mode = st.radio("Kırpma modu", ["Koordinat", "Merkezden yüzde"], horizontal=True)
        if mode == "Koordinat":
            h, w = image.shape[:2]
            c1, c2 = st.columns(2)
            params.update(x_start=c1.number_input("X başlangıç", 0, w - 1, 0), x_end=c1.number_input("X bitiş", 1, w, w), y_start=c2.number_input("Y başlangıç", 0, h - 1, 0), y_end=c2.number_input("Y bitiş", 1, h, h))
        else:
            params["percent"] = st.slider("Merkezde kalacak alan (%)", 1, 99, 80)
    elif operation.startswith("Flip"):
        selected = st.selectbox("Yön", ["Yatay", "Dikey", "Her iki eksen"])
        params["direction"] = {"Yatay": "horizontal", "Dikey": "vertical", "Her iki eksen": "both"}[selected]
    return operation, params


def apply_operation(operation: str, params: dict, image: np.ndarray) -> np.ndarray:
    if operation.startswith("Grayscale"):
        return to_grayscale(image)
    if operation.startswith("Resize"):
        return resize_image(image, params["width"], params["height"], params["keep_aspect"])
    if operation.startswith("Crop"):
        return center_crop_percent(image, params["percent"]) if "percent" in params else crop_image(image, params["x_start"], params["y_start"], params["x_end"], params["y_end"])
    if operation.startswith("Flip"):
        return flip_image(image, params["direction"])
    normalized = normalize_image(image)
    return np.clip(normalized * 255, 0, 255).astype(np.uint8)


def render_morphology_workspace(image: np.ndarray) -> None:
    """Phase 2 morfoloji kontrollerini ve altı sonuçlu karşılaştırmayı gösterir."""
    st.markdown("## Morfolojik İşlemler")
    st.caption("Şekillerin yapısını ve sınırlarını kernel tabanlı işlemlerle inceleyin.")
    operation_names = {
        "Aşınma (Erosion)": erosion,
        "Genişleme (Dilation)": dilation,
        "Açma (Opening)": opening,
        "Kapama (Closing)": closing,
        "Morfolojik Gradyan (Morphological Gradient)": morphological_gradient,
    }
    left, right = st.columns([1, 1], gap="large")
    with left:
        operation_label = st.selectbox("Morfolojik işlem", list(operation_names))
        mode_label = st.radio("İşleme modu", ["Gri tonlu (Grayscale)", "Binary"], horizontal=True)
        mode = "binary" if mode_label == "Binary" else "grayscale"
        kernel_size = st.select_slider("Kernel boyutu", options=[3, 5, 7, 9, 11], value=5)
        iterations = st.slider("Iterations", min_value=1, max_value=10, value=1)
        threshold = 127
        invert = False
        if mode == "binary":
            threshold = st.slider("Binary threshold", 0, 255, 127)
            invert = st.checkbox("Ön planı ters çevir")
        st.markdown("**Seçilen kernel**")
        st.dataframe(np.ones((kernel_size, kernel_size), dtype=np.uint8), hide_index=True, use_container_width=True)
        if st.button("Morfolojik işlemi uygula", type="primary", use_container_width=True):
            start = time.perf_counter()
            try:
                result = operation_names[operation_label](image, kernel_size, iterations, mode, threshold, invert)
                st.session_state.processed_image = result
                st.session_state.selected_operation = operation_label
                st.session_state.processing_time = (time.perf_counter() - start) * 1000
                st.session_state.operation_history.append(operation_label)
                st.session_state.morphology_compare = False
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.button("Karşılaştırmayı oluştur", use_container_width=True):
            st.session_state.morphology_compare = True
            st.rerun()
        if st.button("Görüntüyü sıfırla", use_container_width=True):
            st.session_state.processed_image = st.session_state.original_image.copy()
            st.session_state.operation_history = []
            st.session_state.processing_time = 0.0
            st.session_state.morphology_compare = False
            st.rerun()
    with right:
        st.markdown("### Morfoloji açıklaması")
        explanations = {
            "Aşınma (Erosion)": "Beyaz ön plan nesnelerini küçültür ve ince bağlantıları zayıflatır.",
            "Genişleme (Dilation)": "Beyaz ön plan nesnelerini genişletir ve küçük boşlukları kapatabilir.",
            "Açma (Opening)": "Erosion + dilation sırasıyla çalışır; küçük beyaz gürültüleri azaltır.",
            "Kapama (Closing)": "Dilation + erosion sırasıyla çalışır; küçük siyah boşlukları doldurur.",
            "Morfolojik Gradyan (Morphological Gradient)": "Dilation ile erosion arasındaki farkı alarak nesne sınırlarını gösterir.",
        }
        st.info(explanations[operation_label])
        st.caption(f"Son işlem: {st.session_state.selected_operation} · {st.session_state.processing_time:.2f} ms")

    if st.session_state.get("morphology_compare", False):
        st.divider()
        st.markdown("### Morfoloji karşılaştırması")
        results = morphology_results(image, kernel_size, iterations, mode, threshold, invert)
        figure = create_comparison_figure(results)
        st.pyplot(figure, clear_figure=False)
        comparison_bytes = figure_to_png_bytes(figure)
        st.download_button("Karşılaştırmayı indir (PNG)", comparison_bytes, "morphology_comparison.png", "image/png")

    st.divider()
    original_col, processed_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("### Orijinal görüntü")
        display_image(st.session_state.original_image, st.session_state.source_name)
    with processed_col:
        st.markdown("### İşlenmiş görüntü")
        display_image(st.session_state.processed_image, st.session_state.selected_operation)


def main() -> None:
    init_state()
    section = render_sidebar()
    st.markdown("<div class='brand-kicker'>Interactive Image Processing Studio</div>", unsafe_allow_html=True)
    st.title("PixelLab")
    st.caption("Python, OpenCV ve NumPy ile temel görüntü dönüşümlerini keşfedin.")

    with st.expander("Görüntü seçimi", expanded=st.session_state.original_image is None):
        upload = st.file_uploader("Görüntü yükleyin", type=["jpg", "jpeg", "png", "bmp", "webp"], help="Maksimum 20 MB")
        names = list(sample_images())
        selected = st.selectbox("veya sentetik örnek seçin", ["Seçin..."] + names)
        if upload is not None:
            upload_signature = f"upload:{upload.name}:{upload.size}"
            if st.session_state.source_signature != upload_signature:
                try:
                    set_image(decode_uploaded_image(upload.getvalue(), upload.name), upload.name)
                    st.session_state.source_signature = upload_signature
                    st.success("Görüntü belleğe yüklendi.")
                except ValueError as exc:
                    st.error(str(exc))
        elif selected != "Seçin..." and st.session_state.source_signature != f"sample:{selected}":
            set_image(sample_images()[selected], selected + ".png")
            st.session_state.source_signature = f"sample:{selected}"

    if st.session_state.original_image is None:
        st.info("Başlamak için bir görüntü yükleyin veya sentetik örneklerden birini seçin.")
        return

    image = st.session_state.processed_image
    if section == "Morfolojik İşlemler":
        render_morphology_workspace(image)
        return
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### İşlem parametreleri")
        operation, params = render_controls(image)
        if st.button("İşlemi uygula", type="primary", use_container_width=True):
            start = time.perf_counter()
            try:
                st.session_state.processed_image = apply_operation(operation, params, image)
                st.session_state.selected_operation = operation
                st.session_state.processing_time = (time.perf_counter() - start) * 1000
                st.session_state.operation_history.append(operation)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.button("Görüntüyü sıfırla", use_container_width=True):
            st.session_state.processed_image = st.session_state.original_image.copy()
            st.session_state.operation_history = []
            st.session_state.processing_time = 0.0
            st.rerun()
    with right:
        st.markdown("### Görüntü bilgileri")
        current_metadata = image_metadata(st.session_state.processed_image, st.session_state.source_name)
        for key, value in current_metadata.items():
            st.write(f"**{key}:** {value}")
        st.caption(f"Son işlem: {st.session_state.selected_operation} · {st.session_state.processing_time:.2f} ms")

    st.divider()
    original_col, processed_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("### Orijinal görüntü")
        display_image(st.session_state.original_image, st.session_state.source_name)
    with processed_col:
        st.markdown("### İşlenmiş görüntü")
        display_image(st.session_state.processed_image, st.session_state.selected_operation)
        image = st.session_state.processed_image
        if image.dtype != np.uint8:
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
        ok, encoded = cv2.imencode(".png", bgr)
        if ok:
            st.download_button("Sonucu indir (PNG)", encoded.tobytes(), "pixellab_result.png", "image/png")


if __name__ == "__main__":
    main()

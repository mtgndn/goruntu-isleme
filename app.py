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
from src.noise import add_noise, remove_noise
from src.metrics import image_quality_metrics
from src.color_analysis import color_mask, color_statistics, create_rgb_histogram, figure_to_png_bytes as color_figure_to_png_bytes, replace_color, selective_color
from src.transformations import center_crop_percent, crop_image, flip_image, normalize_image, resize_image, to_grayscale
from src.utils import decode_uploaded_image, image_metadata, sample_images

st.set_page_config(page_title="PixelLab", page_icon="▣", layout="wide", initial_sidebar_state="expanded")


def load_css() -> None:
    """Uygulama için premium görsel katmanı yükler."""
    css_path = Path(__file__).parent / "assets" / "styles.css"
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_state() -> None:
    defaults = {"original_image": None, "processed_image": None, "image_metadata": {}, "selected_operation": "Grayscale (Gri Tonlama)", "processing_time": 0.0, "operation_history": [], "undo_stack": [], "source_name": "", "source_signature": "", "morphology_compare": False, "noise_original": None, "noise_noisy": None, "noise_cleaned": None, "noise_type": "salt_pepper", "color_mask": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_image(image: np.ndarray, filename: str) -> None:
    st.session_state.original_image = image.copy()
    st.session_state.processed_image = image.copy()
    st.session_state.image_metadata = image_metadata(image, filename)
    st.session_state.operation_history = []
    st.session_state.undo_stack = []
    st.session_state.processing_time = 0.0
    st.session_state.source_name = filename
    st.session_state.source_signature = ""
    st.session_state.noise_original = None
    st.session_state.noise_noisy = None
    st.session_state.noise_cleaned = None
    st.session_state.color_mask = None


def save_undo_point(image: np.ndarray) -> None:
    """Son görüntü durumunu sınırlı bir geri alma geçmişine ekler."""
    st.session_state.undo_stack.append(image.copy())
    st.session_state.undo_stack = st.session_state.undo_stack[-10:]


def undo_last_operation() -> bool:
    """Son işlemi geri alır; başarılı olup olmadığını döndürür."""
    if not st.session_state.undo_stack:
        return False
    st.session_state.processed_image = st.session_state.undo_stack.pop()
    if st.session_state.operation_history:
        st.session_state.operation_history.pop()
    st.session_state.selected_operation = "Geri alındı"
    st.session_state.morphology_compare = False
    return True


def reset_workspace() -> None:
    """İşlenmiş görüntüyü ve işlem geçmişini orijinale döndürür."""
    st.session_state.processed_image = st.session_state.original_image.copy()
    st.session_state.operation_history = []
    st.session_state.undo_stack = []
    st.session_state.processing_time = 0.0
    st.session_state.morphology_compare = False
    st.session_state.noise_original = None
    st.session_state.noise_noisy = None
    st.session_state.noise_cleaned = None
    st.session_state.color_mask = None


def display_image(image: np.ndarray, caption: str) -> None:
    st.image(image, caption=caption, clamp=True, use_container_width=True)


def render_result_download(image: np.ndarray, key_prefix: str) -> None:
    """İşlenmiş görüntüyü PNG veya JPEG olarak dışa aktarır."""
    export_format = st.selectbox("Çıktı formatı", ["PNG", "JPEG"], key=f"{key_prefix}_format")
    export_image = image
    if export_image.dtype != np.uint8:
        export_image = np.clip(export_image * 255, 0, 255).astype(np.uint8)
    extension = ".png" if export_format == "PNG" else ".jpg"
    mime = "image/png" if export_format == "PNG" else "image/jpeg"
    bgr = cv2.cvtColor(export_image, cv2.COLOR_RGB2BGR) if export_image.ndim == 3 else export_image
    ok, encoded = cv2.imencode(extension, bgr)
    if ok:
        st.download_button("Sonucu indir", encoded.tobytes(), f"pixellab_result{extension}", mime, key=f"{key_prefix}_download")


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
                save_undo_point(image)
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
            reset_workspace()
            st.rerun()
        if st.button("Son işlemi geri al", use_container_width=True, key="morphology_undo"):
            if undo_last_operation():
                st.rerun()
            st.warning("Geri alınacak işlem yok.")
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
        render_result_download(st.session_state.processed_image, "morphology_result")


def render_noise_workspace(image: np.ndarray) -> None:
    """Gürültü üretme, temizleme ve kalite metrikleri çalışma alanı."""
    st.markdown("## Gürültü Laboratuvarı")
    st.caption("Salt, pepper ve salt-pepper gürültülerini kontrollü olarak üretin ve morfolojik işlemlerle azaltın.")
    labels = {"Beyaz gürültü (Salt)": "salt", "Siyah gürültü (Pepper)": "pepper", "Tuz-biber gürültüsü": "salt_pepper"}
    left, right = st.columns([1, 1], gap="large")
    with left:
        noise_label = st.selectbox("Gürültü türü", list(labels))
        noise_type = labels[noise_label]
        density_percent = st.slider("Gürültü yoğunluğu (%)", 1, 30, 5)
        seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)
        kernel_size = st.select_slider("Temizleme kernel boyutu", options=[3, 5, 7, 9, 11], value=5)
        iterations = st.slider("Temizleme iterations", 1, 10, 1)
        order_label = st.selectbox("İşlem sırası", ["Opening → Closing", "Closing → Opening"])
        order = "opening_closing" if order_label.startswith("Opening") else "closing_opening"
        if st.button("Gürültü ekle", type="primary", use_container_width=True):
            start = time.perf_counter()
            save_undo_point(image)
            noisy = add_noise(image, noise_type, density_percent / 100, int(seed))
            st.session_state.noise_original = image.copy()
            st.session_state.noise_noisy = noisy
            st.session_state.noise_cleaned = None
            st.session_state.noise_type = noise_type
            st.session_state.processed_image = noisy
            st.session_state.selected_operation = noise_label
            st.session_state.processing_time = (time.perf_counter() - start) * 1000
            st.session_state.operation_history.append(noise_label)
            st.rerun()
        if st.button("Gürültüyü temizle", use_container_width=True):
            if st.session_state.noise_noisy is None:
                st.warning("Önce gürültü ekleyin.")
            else:
                start = time.perf_counter()
                save_undo_point(image)
                cleaned = remove_noise(st.session_state.noise_noisy, st.session_state.noise_type, kernel_size, iterations, order)
                st.session_state.noise_cleaned = cleaned
                st.session_state.processed_image = cleaned
                st.session_state.selected_operation = "Gürültü temizleme"
                st.session_state.processing_time = (time.perf_counter() - start) * 1000
                st.session_state.operation_history.append("Gürültü temizleme")
                st.rerun()
        if st.button("Son işlemi geri al", use_container_width=True, key="noise_undo"):
            if undo_last_operation():
                st.rerun()
            st.warning("Geri alınacak işlem yok.")
        if st.button("Görüntüyü sıfırla", use_container_width=True, key="noise_reset"):
            reset_workspace()
            st.rerun()
    with right:
        st.markdown("### Kalite metrikleri")
        if st.session_state.noise_original is not None and st.session_state.noise_noisy is not None:
            noisy_metrics = image_quality_metrics(st.session_state.noise_original, st.session_state.noise_noisy)
            st.write("**Gürültülü görüntü**")
            st.write(f"MSE: `{noisy_metrics['MSE']:.3f}` · PSNR: `{noisy_metrics['PSNR']:.3f}` dB")
            st.write(f"Değişen piksel: `{noisy_metrics['Changed Pixels']}` (%{noisy_metrics['Changed Percentage']:.2f})")
            if st.session_state.noise_cleaned is not None:
                cleaned_metrics = image_quality_metrics(st.session_state.noise_original, st.session_state.noise_cleaned)
                st.write("**Temizlenmiş görüntü**")
                st.write(f"MSE: `{cleaned_metrics['MSE']:.3f}` · PSNR: `{cleaned_metrics['PSNR']:.3f}` dB")
                st.write(f"Değişen piksel: `{cleaned_metrics['Changed Pixels']}` (%{cleaned_metrics['Changed Percentage']:.2f})")
        else:
            st.info("Metrikleri görmek için önce görüntüye gürültü ekleyin.")

    if st.session_state.noise_noisy is not None:
        st.divider()
        panels = st.columns(3)
        with panels[0]:
            st.markdown("### Orijinal")
            display_image(st.session_state.noise_original, "Gürültü öncesi")
        with panels[1]:
            st.markdown("### Gürültülü")
            display_image(st.session_state.noise_noisy, noise_label)
        with panels[2]:
            st.markdown("### Temizlenmiş")
            if st.session_state.noise_cleaned is not None:
                display_image(st.session_state.noise_cleaned, "Morfolojik temizleme")
            else:
                st.info("Temizleme bekleniyor.")
        render_result_download(st.session_state.processed_image, "noise_result")


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Streamlit renk seçicisinin HEX değerini RGB tuple'a çevirir."""
    value = value.lstrip("#")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def render_color_workspace(image: np.ndarray) -> None:
    """RGB renk tespiti, değiştirme, selective color ve histogram alanı."""
    st.markdown("## Renk Analizi")
    st.caption("Exact Match ve toleranslı RGB maskeleme ile pikselleri analiz edin.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        target_hex = st.color_picker("Hedef renk", "#FF0000")
        replacement_hex = st.color_picker("Yeni renk", "#6366F1")
        mode_label = st.radio("Algılama modu", ["Exact Match", "Tolerance Match"], horizontal=True)
        mode = "exact" if mode_label == "Exact Match" else "tolerance"
        tolerance = st.slider("Tolerans", 0, 100, 10) if mode == "tolerance" else 0
        operation = st.selectbox("Renk işlemi", ["Renk algıla", "Renk değiştir", "Selective color"])
        if st.button("Renk analizini uygula", type="primary", use_container_width=True):
            target = hex_to_rgb(target_hex)
            start = time.perf_counter()
            try:
                if operation == "Renk değiştir":
                    result, mask = replace_color(image, target, hex_to_rgb(replacement_hex), mode, tolerance)
                elif operation == "Selective color":
                    result, mask = selective_color(image, target, mode, tolerance)
                else:
                    result, mask = image.copy() if image.ndim == 3 else np.stack([image] * 3, axis=2), color_mask(image, target, mode, tolerance)
                save_undo_point(image)
                st.session_state.processed_image = result
                st.session_state.color_mask = mask
                st.session_state.selected_operation = operation
                st.session_state.processing_time = (time.perf_counter() - start) * 1000
                st.session_state.operation_history.append(operation)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.button("Son işlemi geri al", use_container_width=True, key="color_undo"):
            if undo_last_operation():
                st.rerun()
            st.warning("Geri alınacak işlem yok.")
        if st.button("Görüntüyü sıfırla", use_container_width=True, key="color_reset"):
            reset_workspace()
            st.rerun()
    with right:
        target = hex_to_rgb(target_hex)
        if st.session_state.color_mask is not None:
            stats = color_statistics(image, st.session_state.color_mask, target)
            st.markdown("### Renk istatistikleri")
            st.write(f"Tespit edilen piksel: `{stats['Detected Pixels']}` / `{stats['Total Pixels']}`")
            st.write(f"Kaplanan alan: `%{stats['Coverage Percentage']:.2f}`")
            st.write(f"RGB: `{stats['RGB']}` · HEX: `{stats['HEX']}`")
            st.image(st.session_state.color_mask, caption="Maske önizlemesi", clamp=True, use_container_width=True)
        else:
            st.info("Analiz sonuçlarını görmek için bir işlem uygulayın.")
    st.divider()
    original_col, processed_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("### Orijinal görüntü")
        display_image(st.session_state.original_image, st.session_state.source_name)
    with processed_col:
        st.markdown("### İşlenmiş görüntü")
        display_image(st.session_state.processed_image, st.session_state.selected_operation)
        render_result_download(st.session_state.processed_image, "color_result")
        figure = create_rgb_histogram(image)
        st.pyplot(figure, clear_figure=False)
        histogram_bytes = color_figure_to_png_bytes(figure)
        st.download_button("RGB histogramını indir", histogram_bytes, "rgb_histogram.png", "image/png")


def main() -> None:
    load_css()
    init_state()
    section = render_sidebar()
    st.markdown("<div class='pl-hero'><div class='pl-kicker'>Interactive Image Processing Studio</div><h1>PixelLab</h1><p>Görüntüler üzerinde kontrollü, anlaşılır ve görsel olarak güçlü deneyler yapın.</p></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='pl-toolbar'><span class='pl-status-dot'></span><span>Hazır</span><span class='pl-toolbar-divider'></span><span>{section}</span></div>", unsafe_allow_html=True)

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
    if section == "Gürültü Laboratuvarı":
        render_noise_workspace(image)
        return
    if section == "Renk Analizi":
        render_color_workspace(image)
        return
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### İşlem parametreleri")
        operation, params = render_controls(image)
        if st.button("İşlemi uygula", type="primary", use_container_width=True):
            start = time.perf_counter()
            try:
                save_undo_point(image)
                st.session_state.processed_image = apply_operation(operation, params, image)
                st.session_state.selected_operation = operation
                st.session_state.processing_time = (time.perf_counter() - start) * 1000
                st.session_state.operation_history.append(operation)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.button("Görüntüyü sıfırla", use_container_width=True):
            reset_workspace()
            st.rerun()
        if st.button("Son işlemi geri al", use_container_width=True, key="basic_undo"):
            if undo_last_operation():
                st.rerun()
            st.warning("Geri alınacak işlem yok.")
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
        render_result_download(st.session_state.processed_image, "basic_result")


if __name__ == "__main__":
    main()

"""Phase 1 sidebar bileşeni."""
import streamlit as st


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## PixelLab")
        st.caption("Interactive Image Processing Studio")
        st.divider()
        st.markdown("### Modüller")
        selected = st.radio("Modül seçin", ["Çalışma Alanı", "Temel Dönüşümler", "Morfolojik İşlemler"], label_visibility="collapsed")
        if selected == "Morfolojik İşlemler":
            st.success("Phase 2 aktif")
        st.markdown("<div class='muted-note'>Yakında: Morfoloji · Gürültü · Renk Analizi · Karşılaştırma</div>", unsafe_allow_html=True)
        st.divider()
        st.caption("v0.1.0 · Phase 1")
    return selected

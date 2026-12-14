"""Phase 1 sidebar bileşeni."""
import streamlit as st


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("<div class='pl-brand'><div class='pl-brand-mark'>P</div><div class='pl-brand-name'>PixelLab</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='pl-brand-subtitle'>IMAGE PROCESSING STUDIO</div>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<div class='pl-section-label'>Workspace</div>", unsafe_allow_html=True)
        selected = st.radio("Modül seçin", ["Çalışma Alanı", "Temel Dönüşümler", "Morfolojik İşlemler", "Gürültü Laboratuvarı", "Renk Analizi"], label_visibility="collapsed")
        if selected in {"Morfolojik İşlemler", "Gürültü Laboratuvarı", "Renk Analizi"}:
            st.success("Phase 3 aktif")
        st.markdown("<div class='muted-note'>Yakında: Algoritma Karşılaştırma · Proje Hakkında</div>", unsafe_allow_html=True)
        history = st.session_state.get("operation_history", [])
        if history:
            with st.expander("İşlem geçmişi", expanded=False):
                for index, operation in enumerate(history[-5:], start=1):
                    st.caption(f"{index}. {operation}")
        st.divider()
        st.caption("v0.1.0 · Phase 3")
    return selected

import html
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from tagger import TAG_AR, load_model, tag_text

MODEL_PATH = Path(__file__).resolve().parent / "hmm_pos_model.json"

TAG_COLORS = {
    "NOUN": ("#1d4ed8", "#dbeafe"),
    "VERB": ("#047857", "#d1fae5"),
    "ADJ": ("#7c3aed", "#ede9fe"),
    "ADV": ("#b45309", "#fef3c7"),
    "ADP": ("#be123c", "#ffe4e6"),
    "PRON": ("#0f766e", "#ccfbf1"),
    "DET": ("#4338ca", "#e0e7ff"),
    "CCONJ": ("#c2410c", "#ffedd5"),
    "SCONJ": ("#9a3412", "#fed7aa"),
    "NUM": ("#0369a1", "#e0f2fe"),
    "PUNCT": ("#475569", "#f1f5f9"),
    "PART": ("#a21caf", "#fae8ff"),
    "AUX": ("#15803d", "#dcfce7"),
    "PROPN": ("#1e40af", "#bfdbfe"),
    "X": ("#6b7280", "#e5e7eb"),
    "SYM": ("#52525b", "#f4f4f5"),
    "INTJ": ("#be185d", "#fce7f3"),
}

SAMPLE_SENTENCES = [
    "تعلن الشركة عن نتائج جديدة .",
    "رفضت الحكومة هذا الطلب .",
    "برلين ترفض حصول شركة اميركية على رخصة تصنيع",
    "أعلنت وزارة التعليم عن خطة تطوير المناهج الدراسية في العام القادم .",
]

st.set_page_config(
    page_title="Arabic POS Tagger — HMM + Viterbi",
    page_icon="🏷️",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
    }
    .rtl-box {
        direction: rtl;
        text-align: right;
    }
    .token-flow {
        direction: rtl;
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        padding: 16px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        margin: 12px 0 20px 0;
    }
    .token-card {
        display: inline-flex;
        flex-direction: column;
        align-items: center;
        padding: 8px 12px;
        border-radius: 10px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        min-width: 72px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .token-word {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .token-tag {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .token-ar {
        font-size: 0.78rem;
        opacity: 0.9;
    }
    .token-oov {
        margin-top: 3px;
        font-size: 0.68rem;
        padding: 1px 6px;
        border-radius: 999px;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH))


def render_token_chips(rows):
    cards = []
    for word, tag, ar_label, known in rows:
        fg, bg = TAG_COLORS.get(tag, ("#334155", "#f1f5f9"))
        oov_badge = "" if known else '<span class="token-oov">OOV</span>'
        cards.append(
            f'<div class="token-card" style="background:{bg}; color:{fg};">'
            f'<span class="token-word">{html.escape(word)}</span>'
            f'<span class="token-tag">{html.escape(tag)}</span>'
            f'<span class="token-ar">{html.escape(ar_label)}</span>'
            f"{oov_badge}"
            f"</div>"
        )
    st.markdown(f'<div class="token-flow">{"".join(cards)}</div>', unsafe_allow_html=True)


model = get_model()

with st.sidebar:
    st.header("عن النموذج")
    st.markdown(
        """
        **Arabic POS Tagger** مبني من الصفر باستخدام:
        - **Hidden Markov Model (HMM)**
        - **خوارزمية Viterbi** لاختيار أفضل تسلسل وسوم
        - **Hapax Smoothing (`k=0.01`)** للكلمات غير المعروفة (OOV)
        - بيانات التدريب: **UD Arabic-PADT**
        """
    )
    col_a, col_b = st.columns(2)
    col_a.metric("دقة Dev", "93.74%")
    col_b.metric("دقة Test", "93.74%")

    col_c, col_d = st.columns(2)
    col_c.metric("عدد الوسوم", len(model["tags"]))
    col_d.metric("حجم المفردات", f"{len(model['log_B']):,}")

    st.divider()
    st.subheader("دليل الوسوم (UPOS)")
    legend_rows = [{"الوسم": t, "المعنى": TAG_AR.get(t, "")} for t in model["tags"]]
    st.dataframe(pd.DataFrame(legend_rows), hide_index=True, width="stretch")

st.markdown(
    """
    <div class="rtl-box">
        <h1>🏷️ محلل أقسام الكلام العربي — HMM + Viterbi</h1>
        <p>أداة تعليمية لتحليل الجمل العربية وتحديد نوع كل كلمة (UPOS) باستخدام نموذج ماركوف المخفي وخوارزمية فيتربي المدربة على بيانات <strong>UD Arabic-PADT</strong>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "sentence_input" not in st.session_state:
    st.session_state.sentence_input = SAMPLE_SENTENCES[0]

st.markdown('<div class="rtl-box"><strong>أمثلة جاهزة:</strong></div>', unsafe_allow_html=True)
sample_cols = st.columns(len(SAMPLE_SENTENCES))
for idx, sample in enumerate(SAMPLE_SENTENCES):
    short_label = sample if len(sample) <= 28 else sample[:25] + "..."
    if sample_cols[idx].button(short_label, key=f"sample_{idx}", width="stretch"):
        st.session_state.sentence_input = sample

text = st.text_area(
    "اكتب جملة عربية للتحليل:",
    key="sentence_input",
    height=100,
    placeholder="مثال: تعلن الشركة عن نتائج جديدة .",
)

analyze = st.button("تحليل الجملة", type="primary")

if text.strip() or analyze:
    rows = tag_text(text, model)
    if not rows:
        st.warning("الرجاء إدخال جملة تحتوي على كلمات أو رموز صالحة للتحليل.")
    else:
        known_count = sum(1 for _, _, _, known in rows if known)
        oov_count = len(rows) - known_count

        m1, m2, m3 = st.columns(3)
        m1.metric("إجمالي الوحدات (Tokens)", len(rows))
        m2.metric("معروفة في التدريب", known_count)
        m3.metric("غير معروفة (OOV)", oov_count)

        st.markdown('<div class="rtl-box"><h3>النتيجة البصرية</h3></div>', unsafe_allow_html=True)
        render_token_chips(rows)

        tab_table, tab_stats = st.tabs(["جدول التفاصيل", "توزيع الوسوم"])

        with tab_table:
            df = pd.DataFrame(
                [
                    {
                        "الكلمة": w,
                        "الوسم (UPOS)": t,
                        "بالعربي": ar,
                        "الحالة": "✅ معروفة" if known else "❓ غير معروفة (OOV)",
                    }
                    for w, t, ar, known in rows
                ]
            )
            st.dataframe(df, hide_index=True, width="stretch")

        with tab_stats:
            counts = Counter(t for _, t, _, _ in rows)
            stats_df = pd.DataFrame(
                [
                    {"الوسم": t, "بالعربي": TAG_AR.get(t, ""), "العدد": c}
                    for t, c in counts.most_common()
                ]
            )
            st.dataframe(stats_df, hide_index=True, width="stretch")
            st.bar_chart(stats_df.set_index("الوسم")["العدد"])

st.info(
    "ملاحظة: بيانات التدريب في UD Arabic-PADT مقطّعة للسوابق واللواحق (clitic-segmented)، "
    "بينما مقسم الكلمات هنا يفصل بناءً على المسافات وعلامات الترقيم فقط بعد إزالة التشكيل والتطويل."
)

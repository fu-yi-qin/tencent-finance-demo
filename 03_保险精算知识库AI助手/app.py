from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.answer_generator import DISCLAIMER, generate_answer
from utils.charts import mortality_curve, survival_curve
from utils.life_table_tools import explain_life_table_row, load_life_table, lookup_age
from utils.retriever import KnowledgeRetriever, SearchResult, load_knowledge_base


BASE_DIR = Path(__file__).resolve().parent
KB_PATH = BASE_DIR / "data" / "actuarial_knowledge_base.csv"
LIFE_TABLE_PATH = BASE_DIR / "data" / "life_table_sample.csv"


EVAL_QUESTIONS = [
    "什么是生命表？",
    "lx、dx、qx、px 分别代表什么？",
    "预期寿命 e0 是什么意思？",
    "寿险精算现值怎么理解？",
    "生命年金和寿险有什么区别？",
    "均衡净保费是什么？",
    "责任准备金为什么重要？",
    "赔付率如何用于非寿险经营分析？",
    "VaR 和 ES 有什么区别？",
    "再保险在风险管理中有什么作用？",
]


st.set_page_config(
    page_title="保险精算知识库 AI 助手",
    page_icon="📚",
    layout="wide",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #F5F7FA;
            color: #111827;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .hero {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 18px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
        }
        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            letter-spacing: 0;
        }
        .hero p {
            margin: 0;
            color: #64748B;
            font-size: 0.98rem;
        }
        .info-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.8rem;
        }
        .citation-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .citation-meta {
            color: #64748B;
            font-size: 0.88rem;
            margin-bottom: 0.35rem;
        }
        .risk-warning {
            background: #FFF7ED;
            border: 1px solid #FDBA74;
            border-radius: 16px;
            padding: 1rem;
            color: #9A3412;
            font-weight: 600;
            margin-bottom: 1rem;
        }
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 0.55rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_knowledge_base(_mtime: float) -> pd.DataFrame:
    return load_knowledge_base(str(KB_PATH))


@st.cache_data
def get_life_table(_mtime: float) -> pd.DataFrame:
    return load_life_table(str(LIFE_TABLE_PATH))


@st.cache_resource
def get_retriever(data: pd.DataFrame) -> KnowledgeRetriever:
    return KnowledgeRetriever(data)


def render_citations(results: list[SearchResult]) -> None:
    st.markdown("#### 检索引用")
    for index, item in enumerate(results, start=1):
        st.markdown(
            f"""
            <div class="citation-card">
                <div class="citation-meta">Top {index}｜相似度 {item.score:.3f}｜{item.category}｜来源：{item.source}</div>
                <strong>{item.question}</strong>
                <p>{item.answer}</p>
                <div class="citation-meta">关键词：{item.keywords}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def run_qa(question: str, retriever: KnowledgeRetriever) -> None:
    results = retriever.search(question, top_k=3)
    if not results:
        st.info("请输入一个保险或精算问题。")
        return
    answer, source = generate_answer(question, results)
    st.caption(f"回答生成方式：{source}")
    with st.container(border=True):
        st.markdown(answer)
    render_citations(results)


inject_style()
kb = get_knowledge_base(KB_PATH.stat().st_mtime)
life_table = get_life_table(LIFE_TABLE_PATH.stat().st_mtime)
retriever = get_retriever(kb)

st.markdown(
    """
    <div class="hero">
        <h1>保险精算知识库 AI 助手</h1>
        <p>基于本地知识库检索、引用来源和可解释回答的保险精算 RAG Demo。</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(f'<div class="risk-warning">{DISCLAIMER}</div>', unsafe_allow_html=True)

tab_qa, tab_life, tab_browse, tab_eval = st.tabs(["知识问答", "生命表工具", "知识库浏览", "评测样例"])

with tab_qa:
    st.subheader("知识问答")
    default_question = "什么是责任准备金，为什么它对保险公司很重要？"
    question = st.text_area("请输入保险/精算问题", value=default_question, height=110)
    if st.button("检索并生成回答", type="primary", use_container_width=True):
        run_qa(question, retriever)
    else:
        st.caption("点击按钮后，系统会先检索最相关的 3 条知识，再基于引用内容生成回答。")

with tab_life:
    st.subheader("生命表工具")
    left, right = st.columns([1, 2])
    with left:
        age = st.number_input(
            "输入年龄",
            min_value=int(life_table["age"].min()),
            max_value=int(life_table["age"].max()),
            value=30,
            step=1,
        )
        row = lookup_age(life_table, int(age))
        st.markdown(
            f"""
            <div class="info-card">
                <p><strong>年龄：</strong>{row["age"]}</p>
                <p><strong>lx：</strong>{row["lx"]:,.0f}</p>
                <p><strong>qx：</strong>{row["qx"]:.4%}</p>
                <p><strong>px：</strong>{row["px"]:.4%}</p>
                <p><strong>ex：</strong>{row["ex"]:.2f} 年</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(explain_life_table_row(row))
    with right:
        st.dataframe(life_table, use_container_width=True, hide_index=True)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(survival_curve(life_table), use_container_width=True)
    with chart_right:
        st.plotly_chart(mortality_curve(life_table), use_container_width=True)

with tab_browse:
    st.subheader("知识库浏览")
    overview_cols = st.columns(3)
    with overview_cols[0]:
        st.metric("知识点数量", len(kb))
    with overview_cols[1]:
        st.metric("知识分类", kb["category"].nunique())
    with overview_cols[2]:
        st.metric("模拟来源", kb["source"].nunique())

    category_stats = kb["category"].value_counts().rename_axis("category").reset_index(name="count")
    st.dataframe(category_stats, use_container_width=True, hide_index=True)

    categories = ["全部"] + sorted(kb["category"].unique().tolist())
    col1, col2 = st.columns([1, 2])
    with col1:
        category = st.selectbox("按 category 筛选", categories)
    with col2:
        keyword = st.text_input("关键词搜索", placeholder="例如：生命表、准备金、VaR、再保险")

    filtered = kb.copy()
    if category != "全部":
        filtered = filtered[filtered["category"] == category]
    if keyword.strip():
        text = (
            filtered["question"].astype(str)
            + " "
            + filtered["answer"].astype(str)
            + " "
            + filtered["keywords"].astype(str)
        )
        filtered = filtered[text.str.contains(keyword.strip(), case=False, na=False)]

    st.caption(f"当前展示 {len(filtered)} 条知识点")
    for _, row in filtered.iterrows():
        st.markdown(
            f"""
            <div class="citation-card">
                <div class="citation-meta">{row["id"]}｜{row["category"]}｜来源：{row["source"]}</div>
                <strong>{row["question"]}</strong>
                <p>{row["answer"]}</p>
                <div class="citation-meta">关键词：{row["keywords"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_eval:
    st.subheader("评测样例")
    selected_question = st.selectbox("选择一个测试问题", EVAL_QUESTIONS)
    if st.button("运行评测样例", type="primary", use_container_width=True):
        run_qa(selected_question, retriever)
    else:
        preview = retriever.search(selected_question, top_k=3)
        render_citations(preview)

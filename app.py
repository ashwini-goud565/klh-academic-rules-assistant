import os
import re
import json
from pathlib import Path

import numpy as np
import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

APP_DIR = Path(__file__).parent
PDF_PATH = APP_DIR / "data" / "KLH_Document.pdf"
MODEL_NAME = "gemini-2.5-flash"
TOP_K = 6
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
MIN_RELEVANCE = 0.055

st.set_page_config(
    page_title="KLH Academic Rules Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

TEST_QUESTIONS = [
    "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
    "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
    "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
    "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
    "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
    "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
    "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
    "What is the difference between a Minor degree and a Double Major in additional credits required?",
    "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
    "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
]

PO_TEXT = [
("PO1", "Engineering Knowledge: Apply knowledge of mathematics, natural science, computing, engineering fundamentals and an engineering specialization as specified in WK1 to WK4 respectively to develop to the solution of complex engineering problems."),
("PO2", "Problem Analysis: Identify, formulate, review research literature and analyze complex engineering problems reaching substantiated conclusions with consideration for sustainable development. (WK1 to WK4)"),
("PO3", "Design/Development of Solutions: Design creative solutions for complex engineering problems and design/develop systems/components/processes to meet identified needs with consideration for the public health and safety, whole-life cost, net zero carbon, culture, society and environment as required. (WK5)"),
("PO4", "Conduct Investigations of Complex Problems: Conduct investigations of complex engineering problems using research-based knowledge including design of experiments, modelling, analysis & interpretation of data to provide valid conclusions. (WK8)."),
("PO5", "Engineering Tool Usage: Create, select and apply appropriate techniques, resources and modern engineering & IT tools, including prediction and modelling recognizing their limitations to solve complex engineering problems. (WK2 and WK6)"),
("PO6", "The Engineer and The World: Analyze and evaluate societal and environmental aspects while solving complex engineering problems for its impact on sustainability with reference to economy, health, safety, legal framework, culture and environment. (WK1, WK5, and WK7)."),
("PO7", "Ethics: Apply ethical principles and commit to professional ethics, human values, diversity and inclusion; adhere to national & international laws. (WK9)"),
("PO8", "Individual and Collaborative Team work: Function effectively as an individual, and as a member or leader in diverse/multi-disciplinary teams."),
("PO9", "Communication: Communicate effectively and inclusively within the engineering community and society at large, such as being able to comprehend and write effective reports and design documentation, make effective presentations considering cultural, language, and learning differences."),
("PO10", "Project Management and Finance: Apply knowledge and understanding of engineering management principles and economic decision-making and apply these to ones own work, as a member and leader in a team, and to manage projects and in multidisciplinary environments."),
("PO11", "Life-Long Learning: Recognize the need for, and have the preparation and ability for i) independent and life-long learning ii) adaptability to new and emerging technologies and iii) critical thinking in the broadest context of technological change. (WK8)"),
]
PSO_TEXT = [
("PSO1", "An ability to design and develop Artificial Intelligence technology into innovative products for solving real world problems."),
("PSO2", "An ability to design and develop Data Science methods for analyzing massive datasets to extract insights by applying AI as a tool."),
("PSO3", "An Ability to develop scalable, secure and ethical AI solutions for data-driven decision-making process optimization, and automation across domain."),
]

def clean_text(value):
    value = value or ""
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()

def detect_section(text):
    lines = [clean_text(x) for x in text.splitlines() if clean_text(x)]
    for line in lines[:12]:
        if len(line) <= 110 and not re.fullmatch(r"[\d\W]+", line):
            return line
    return "Section heading not detected"

@st.cache_data(show_spinner=False)
def extract_pdf(pdf_bytes):
    """Extract text and tables page-by-page; preserve original PDF page numbers."""
    import io
    pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            blocks = []
            text = page.extract_text() or ""
            if text.strip():
                blocks.append(text)
            try:
                for table_number, table in enumerate(page.extract_tables() or [], start=1):
                    rows = []
                    for row in table:
                        cells = [clean_text(str(cell)) for cell in row]
                        if any(cells):
                            rows.append(" | ".join(cells))
                    if rows:
                        blocks.append(f"Extracted table {table_number}:\n" + "\n".join(rows))
            except Exception:
                pass
            page_text = clean_text("\n\n".join(blocks))
            if page_text:
                pages.append({
                    "page": page_number,
                    "section": detect_section(page_text),
                    "text": page_text,
                })
    return pages

def split_into_chunks(pages):
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                if boundary > start + int(CHUNK_SIZE * 0.55):
                    end = boundary + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "page": page["page"],
                    "section": page["section"],
                })
            if end >= len(text):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks

@st.cache_resource(show_spinner=False)
def build_search_index(pdf_bytes):
    pages = extract_pdf(pdf_bytes)
    chunks = split_into_chunks(pages)
    if not chunks:
        raise ValueError("No readable text was extracted. The PDF may be scanned; OCR is required.")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        max_features=180000,
    )
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return pages, chunks, vectorizer, matrix

def retrieve(question, chunks, vectorizer, matrix):
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()
    best_ids = np.argsort(scores)[::-1][:min(TOP_K, len(chunks))]
    results = []
    for idx in best_ids:
        item = dict(chunks[int(idx)])
        item["score"] = float(scores[int(idx)])
        results.append(item)
    return results

def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)

def generate_answer(question, passages):
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY in Streamlit App Settings → Secrets.")
    client = genai.Client(api_key=api_key)
    context = "\n\n".join(
        f"[PASSAGE {i}: SECTION={p['section']} | PDF PAGE={p['page']}]\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    )
    prompt = f"""
You are the KLH Y25 B.Tech. Academic Rules Assistant.
Answer the student's question using ONLY the supplied retrieved passages from the
official KLH regulations PDF. Do not use outside knowledge. Do not guess or invent
rules, marks, percentages, exceptions, dates, section names or page numbers.

If the retrieved passages do not support an answer, clearly say:
"The provided KLH regulations document does not contain enough information to answer this part."

For multi-part questions, answer each supported part and explicitly identify any
part not supported by the passages. Be direct, clear and complete.
Cite each factual statement in this exact style:
[Section: exact section label supplied below; PDF page: N]
Do not cite a page that is not present in the passages.

RETRIEVED PASSAGES:
{context}

STUDENT QUESTION:
{question}

GROUNDED ANSWER:
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"temperature": 0.1},
    )
    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("The language model returned an empty response.")
    return answer

def display_po_pso():
    st.header("Y25: B.Tech. – Artificial Intelligence and Data Science")
    st.subheader("Program Outcomes (PO)")
    for code, description in PO_TEXT:
        with st.container(border=True):
            st.markdown(f"**{code}**")
            st.write(description)
    st.subheader("Program Specific Outcomes (PSO)")
    for code, description in PSO_TEXT:
        with st.container(border=True):
            st.markdown(f"**{code}**")
            st.write(description)

# Sidebar: document and system status
with st.sidebar:
    st.title("🎓 KLH Rules Assistant")
    st.caption("Y25 B.Tech. | Artificial Intelligence & Data Science")
    st.markdown("---")
    st.markdown("**Knowledge source**")
    st.write("KLH_Document.pdf")
    st.markdown("**RAG pipeline**")
    st.write("PDF + tables → chunks → TF-IDF index → top passages → Gemini")
    st.markdown("---")
    st.caption("The chatbot answers academic-rule questions only from the indexed regulations PDF.")

st.title("KLH Academic Rules Assistant")
st.markdown(
    "Ask questions about **attendance, examinations, grading, credits, degrees, "
    "malpractice and branch changes**. Answers are generated from retrieved passages "
    "of the Y25 regulations and include source citations."
)

if not PDF_PATH.exists():
    st.error(
        "The official KLH_Document.pdf is not in the repository. "
        "Upload it to the project's data/ folder in GitHub, then redeploy."
    )
    st.info(
        "The hackathon handout is not the regulations PDF. You must obtain and add "
        "the official KLH_Document.pdf before the ten test questions can be answered."
    )
    pdf_bytes = None
else:
    pdf_bytes = PDF_PATH.read_bytes()

if pdf_bytes:
    try:
        with st.spinner("Preparing the searchable index from the regulations PDF..."):
            pages, chunks, vectorizer, matrix = build_search_index(pdf_bytes)
        c1, c2, c3 = st.columns(3)
        c1.metric("PDF pages indexed", len(pages))
        c2.metric("Searchable chunks", len(chunks))
        c3.metric("Retrieval method", "TF-IDF")
        st.success("Regulations document indexed and ready.")
    except Exception as exc:
        st.error(f"Could not process the regulations PDF: {exc}")
        pdf_bytes = None

tab_chat, tab_tests, tab_outcomes, tab_about = st.tabs(
    ["💬 Ask the chatbot", "🧪 10 hackathon test queries", "🎯 PO & PSO", "ℹ️ About the project"]
)

with tab_chat:
    st.subheader("Ask an academic-rules question")
    question = st.text_area(
        "Enter your question",
        placeholder="Example: What is the minimum attendance required to write the semester-end exam?",
        height=100,
        key="main_question",
    )
    if st.button("Find answer", type="primary", use_container_width=True, disabled=not question.strip()):
        if not pdf_bytes:
            st.warning("Add the official KLH_Document.pdf to the data/ folder first.")
        else:
            try:
                with st.spinner("Retrieving evidence and generating an answer..."):
                    hits = retrieve(question, chunks, vectorizer, matrix)
                    if not hits or hits[0]["score"] < MIN_RELEVANCE:
                        answer = "The provided KLH regulations document does not contain enough relevant information to answer this question."
                    else:
                        answer = generate_answer(question, hits)
                st.markdown("### Answer")
                st.write(answer)
                st.markdown("### Sources retrieved from the PDF")
                for n, hit in enumerate(hits, start=1):
                    with st.expander(
                        f"{n}. {hit['section']} | PDF page {hit['page']} | relevance {hit['score']:.3f}"
                    ):
                        st.write(hit["text"])
            except Exception as exc:
                st.error(f"Unable to generate the answer: {exc}")

with tab_tests:
    st.subheader("Hackathon benchmark: all 10 required questions")
    st.write("These are the exact ten benchmark questions from the hackathon handout. Copy each question into the chatbot tab, run it, and verify its cited page against the official PDF.")
    for i, test_question in enumerate(TEST_QUESTIONS, start=1):
        with st.container(border=True):
            st.markdown(f"**Test Query {i}**")
            st.write(test_question)

with tab_outcomes:
    display_po_pso()

with tab_about:
    st.subheader("Project architecture")
    st.markdown("""
**Retrieval-Augmented Generation (RAG) workflow**

1. **Document ingestion:** PDFPlumber reads each page of `KLH_Document.pdf`.
2. **Table extraction:** Tables are extracted and converted into searchable text rows.
3. **Chunking:** Page-aware text chunks are created with overlap; page metadata is retained.
4. **Indexing:** TF-IDF converts chunks into sparse numerical vectors and creates a searchable index.
5. **Retrieval:** Cosine similarity selects the six most relevant chunks for each question.
6. **Generation:** Gemini receives only the retrieved passages and is instructed not to use outside knowledge.
7. **Grounded citations:** The prompt requires section and original PDF page citations.
8. **Out-of-scope handling:** Low-relevance questions are rejected; unsupported parts must be reported as unavailable.

**Important:** PO1–PO11 and PSO1–PSO3 are displayed in the dedicated outcomes tab from the descriptions supplied for this project. They are not silently added to the official regulations corpus.
    """)
    st.markdown("**Technology stack:** Python · Streamlit · PDFPlumber · scikit-learn TF-IDF · cosine similarity · Google Gemini API")
    st.warning("Always verify generated answers and citations against the official regulations PDF before your hackathon demonstration.")

st.divider()
st.caption("Academic Rules Assistant | Y25 B.Tech. – Artificial Intelligence and Data Science")

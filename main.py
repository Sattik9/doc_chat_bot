import streamlit as st
import html
import csv
import json
import re
from io import BytesIO, StringIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pathlib import Path
from dotenv import load_dotenv
import os
import hashlib
from collections.abc import Iterator
from statistics import median
from docx import Document as WordDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

streamlit_directory = Path(__file__).resolve().parent

load_dotenv(streamlit_directory / ".env")

if not os.getenv("OPENAI_API_KEY") and os.getenv("OpenAI_API_Key"):
    os.environ["OPENAI_API_KEY"] = os.environ["OpenAI_API_Key"]

class UploadedDocumentLoader(BaseLoader):
    """Load an uploaded PDF, CSV, text, Markdown, JSON, or DOCX file."""

    def __init__(self, file_name: str, file_bytes: bytes):
        self.file_name = file_name
        self.file_bytes = file_bytes
        self.extension = Path(file_name).suffix.lower()

    def lazy_load(self) -> Iterator[Document]:
        if self.extension == ".pdf":
            reader = PdfReader(BytesIO(self.file_bytes))
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    yield Document(
                        page_content=text,
                        metadata={
                            "source": self.file_name,
                            "file_type": "pdf",
                            "page": page_number,
                        },
                    )
            return

        if self.extension == ".csv":
            text = self.file_bytes.decode("utf-8-sig")
            rows = csv.DictReader(StringIO(text))
            for row_number, row in enumerate(rows, start=1):
                content = "\n".join(f"{key}: {value}" for key, value in row.items())
                if content.strip():
                    yield Document(
                        page_content=content,
                        metadata={
                            "source": self.file_name,
                            "file_type": "csv",
                            "row": row_number,
                        },
                    )
            return

        if self.extension == ".json":
            text = self.file_bytes.decode("utf-8-sig")
            records = json.loads(text)
            if not isinstance(records, list):
                raise ValueError("JSON files must contain a list of records.")
            for record_number, record in enumerate(records, start=1):
                yield Document(
                    page_content=json.dumps(record, ensure_ascii=False, indent=2),
                    metadata={
                        "source": self.file_name,
                        "file_type": "json",
                        "record": record_number,
                    },
                )
            return

        if self.extension in {".txt", ".md"}:
            text = self.file_bytes.decode("utf-8-sig")
            if text.strip():
                yield Document(
                    page_content=text,
                    metadata={"source": self.file_name, "file_type": self.extension[1:]},
                )
            return

        if self.extension == ".docx":
            word_file = WordDocument(BytesIO(self.file_bytes))
            content_lines = [
                paragraph.text.strip()
                for paragraph in word_file.paragraphs
                if paragraph.text.strip()
            ]
            for table_number, table in enumerate(word_file.tables, start=1):
                for row_number, row in enumerate(table.rows, start=1):
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        content_lines.append(
                            f"Table {table_number}, row {row_number}: " + " | ".join(cells)
                        )
            if content_lines:
                yield Document(
                    page_content="\n".join(content_lines),
                    metadata={"source": self.file_name, "file_type": "docx"},
                )
            return

        raise ValueError(f"Unsupported document type: {self.extension}")


def source_label(document: Document) -> str:
    metadata = document.metadata
    source = metadata.get("source", "uploaded document")
    for location in ("page", "row", "record"):
        if location in metadata:
            return f"{source}, {location} {metadata[location]}"
    return source


def extract_pdf_preview_markdown(page) -> str:
    """Use larger PDF text runs as best-effort heading cues in the preview."""
    text_runs = []
    page_text = page.extract_text() or ""

    def collect_text(text, _cm, _tm, font_dictionary, font_size):
        if text and text.strip():
            font_name = ""
            if font_dictionary:
                font_name = str(font_dictionary.get("/BaseFont", ""))
            text_runs.append((text, float(font_size or 0), font_name))

    page.extract_text(visitor_text=collect_text)
    font_sizes = sorted(size for _text, size, _font_name in text_runs if size > 0)
    if not font_sizes:
        return page_text

    body_font_size = median(font_sizes)

    heading_candidates = []
    for text, font_size, font_name in text_runs:
        clean_text = text.strip()
        if not clean_text:
            continue

        # Large, short, bold runs are likely headings. The size thresholds are
        # relative to the page's median text size to fit different documents.
        is_bold = any(token in font_name.lower() for token in ("bold", "semibold", "demi"))
        is_heading = (
            len(clean_text) <= 120
            and font_size >= body_font_size * 1.25
            and (is_bold or font_size >= body_font_size * 1.4)
        )
        if is_heading:
            heading_level = 2 if font_size >= body_font_size * 1.7 else 3
            heading_candidates.append((clean_text, heading_level))

    formatted_text = page_text
    for heading_text, heading_level in heading_candidates:
        flexible_spaces = r"\s+".join(re.escape(word) for word in heading_text.split())
        replacement = f"\n\n{'#' * heading_level} {heading_text}\n\n"
        formatted_text, _replacements = re.subn(
            flexible_spaces,
            lambda _match, replacement=replacement: replacement,
            formatted_text,
            count=1,
        )

    preview_sections = []
    body_lines = []
    for line in formatted_text.splitlines():
        clean_line = line.strip()
        if clean_line.startswith("## ") or clean_line.startswith("### "):
            if body_lines:
                preview_sections.append(" ".join(body_lines))
                body_lines.clear()
            preview_sections.append(clean_line)
        elif clean_line:
            body_lines.append(clean_line)
        elif body_lines:
            preview_sections.append(" ".join(body_lines))
            body_lines.clear()
    if body_lines:
        preview_sections.append(" ".join(body_lines))

    return "\n\n".join(preview_sections)

st.set_page_config(
    page_title = "pdf-chatbot",
    page_icon = "📚",
    layout = "wide"
)

st.title("Welcome to the document chatbot")

st.write("Upload a document and ask questions based on its contents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "file_id" not in st.session_state:
    st.session_state.file_id = None

preview_text = None
preview_title = None
preview_kind = None
preview_data = None
preview_paragraphs = []
preview_tables = []

with st.sidebar:
    st.header("Uploaded document")
    document_types = {
        "PDF": "pdf",
        "CSV": "csv",
        "Text": "txt",
        "Markdown": "md",
        "JSON": "json",
        "Word document (.docx)": "docx",
    }
    type_prompt = "Choose a file type..."
    selected_type = st.selectbox(
        "Document type",
        [type_prompt, *document_types],
    )
    uploadedPdf = None
    if selected_type != type_prompt:
        expected_extension = document_types[selected_type]
        uploadedPdf = st.file_uploader(
            f"Choose a {selected_type} file",
            type=[expected_extension],
        )
        if (
            uploadedPdf is not None
            and Path(uploadedPdf.name).suffix.lower() != f".{expected_extension}"
        ):
            st.error(f"Please upload a {selected_type} file (.{expected_extension}).")
            uploadedPdf = None

    if uploadedPdf is None:
        st.session_state.vector_store = None
        st.session_state.file_id = None
        st.session_state.messages = []
    else:
        file_bytes = uploadedPdf.getvalue()
        f_id = hashlib.sha256(uploadedPdf.name.encode("utf-8") + file_bytes).hexdigest()
        extension = Path(uploadedPdf.name).suffix.lower()

        if f_id != st.session_state.file_id:
            st.session_state.vector_store = None
            st.session_state.messages = []

        st.caption(f"Uploaded: {uploadedPdf.name}")

        try:
            if extension == ".pdf":
                reader = PdfReader(BytesIO(file_bytes))
                selected_page = st.number_input(
                    "PDF page to preview",
                    min_value=1,
                    max_value=max(1, len(reader.pages)),
                    value=1,
                    step=1,
                    key=f"page_{f_id[:12]}",
                )
                preview_text = extract_pdf_preview_markdown(reader.pages[selected_page - 1])
                preview_title = f"{uploadedPdf.name} | page {selected_page}"
                preview_kind = "pdf"
                if not preview_text.strip():
                    preview_text = "No selectable text was found on this page. It may need OCR."
            elif extension == ".csv":
                preview_data = list(
                    csv.DictReader(StringIO(file_bytes.decode("utf-8-sig")))
                )
                preview_title = f"CSV preview | {uploadedPdf.name}"
                preview_kind = "csv"
            elif extension == ".json":
                preview_data = json.loads(file_bytes.decode("utf-8-sig"))
                if not isinstance(preview_data, list):
                    raise ValueError("JSON files must contain a list of records.")
                preview_title = f"JSON preview | {uploadedPdf.name}"
                preview_kind = "json"
            elif extension == ".md":
                preview_text = file_bytes.decode("utf-8-sig")
                preview_title = f"Markdown preview | {uploadedPdf.name}"
                preview_kind = "markdown"
            elif extension == ".txt":
                preview_text = file_bytes.decode("utf-8-sig")
                preview_title = f"Text preview | {uploadedPdf.name}"
                preview_kind = "text"
            else:
                word_file = WordDocument(BytesIO(file_bytes))
                preview_paragraphs = [
                    (paragraph.style.name, paragraph.text.strip())
                    for paragraph in word_file.paragraphs
                    if paragraph.text.strip()
                ]
                preview_tables = [
                    [[cell.text.strip() for cell in row.cells] for row in table.rows]
                    for table in word_file.tables
                ]
                preview_title = f"Word document preview | {uploadedPdf.name}"
                preview_kind = "docx"
                if not preview_paragraphs and not preview_tables:
                    st.warning("No readable text was found in this document.")
        except (ValueError, UnicodeDecodeError, PdfReadError, PackageNotFoundError) as error:
            st.error(f"Could not read this document: {error}")

        if st.button("Index document", type="primary", use_container_width=True):
            if not os.getenv("OPENAI_API_KEY"):
                st.error("API key not found in Streamlit/.env.")
            else:
                try:
                    with st.spinner("Loading and indexing document..."):
                        documents = UploadedDocumentLoader(
                            uploadedPdf.name,
                            file_bytes,
                        ).load()
                        if not documents:
                            raise ValueError("No readable text was found in this document.")

                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=500,
                            chunk_overlap=80,
                        )
                        chunks = splitter.split_documents(documents)
                        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
                        persist_directory = (
                            streamlit_directory / ".runtime" / "retrieval_vector_db"
                        )
                        vector_store = Chroma(
                            collection_name=f"doc_{f_id[:32]}",
                            embedding_function=embedding_model,
                            persist_directory=str(persist_directory),
                        )
                        vector_store.add_documents(
                            chunks,
                            ids=[f"{f_id}_{index}" for index in range(len(chunks))],
                        )

                        st.session_state.vector_store = vector_store
                        st.session_state.file_id = f_id
                        st.session_state.messages = []
                    st.success(f"Indexed {len(chunks)} chunks from {uploadedPdf.name}.")
                except (ValueError, UnicodeDecodeError, PdfReadError, PackageNotFoundError) as error:
                    st.error(f"Could not index this document: {error}")

    if st.session_state.vector_store is not None:
        st.success(f"Ready to chat about the uploaded {selected_type} file.")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only the retrieved document context below. If it does not contain "
            "the answer, say you could not find it. Cite the source and page, row, or record "
            "when available.\n\nRetrieved document context:\n{context}",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)

model = ChatOpenAI(model="gpt-5.4-mini", temperature=0)

chain = prompt | model | StrOutputParser()

chat_column, preview_column = st.columns([1, 1.2], gap="large")

with chat_column:
    st.subheader("Chat")
    submitted = False
    question = ""
    with st.container(height=500, border=True):
        if st.session_state.vector_store is None:
            if selected_type == "Choose a file type...":
                st.info("Choose a file type in the sidebar to continue.")
            elif uploadedPdf is not None:
                st.info(f"Select **Index Document** to begin chatting about the uploaded {selected_type} file.")
            else:
                st.info(f"Upload a {selected_type} file in the sidebar to get started.")
        else:
            with st.form("document_chat_form", clear_on_submit=True):
                question = st.text_input(
                    "Ask a question about the document",
                    placeholder=f"Ask about the indexed {selected_type} document",
                )
                submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

        if submitted and question.strip() and st.session_state.vector_store is not None:
            question = question.strip()
            st.session_state.messages.append({"role": "user", "content": question})

            with st.spinner("Searching the document..."):
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                matching_documents = retriever.invoke(question)
                context = "\n\n".join(
                    f"[Source: {source_label(document)}]\n{document.page_content}"
                    for document in matching_documents
                )
                history = [
                    HumanMessage(content=message["content"])
                    if message["role"] == "user"
                    else AIMessage(content=message["content"])
                    for message in st.session_state.messages[:-1][-6:]
                ]
                answer = chain.invoke(
                    {"context": context, "history": history, "question": question}
                )
                sources = sorted({source_label(document) for document in matching_documents})

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

        with st.container(height=350, border=False):
            if not st.session_state.messages:
                st.info("Your questions and answers will appear here.")
            else:
                conversation = st.session_state.messages
                pairs = [
                    (conversation[index], conversation[index + 1] if index + 1 < len(conversation) else None)
                    for index in range(0, len(conversation), 2)
                ]
                for user_message, assistant_message in reversed(pairs):
                    with st.chat_message("user"):
                        st.markdown(user_message["content"])
                    if assistant_message is not None:
                        with st.chat_message("assistant"):
                            st.markdown(assistant_message["content"])
                            if assistant_message.get("sources"):
                                st.caption("Sources: " + ", ".join(assistant_message["sources"]))

with preview_column:
    st.subheader("Document preview")
    with st.container(height=500, border=True):
        if preview_title is None:
            st.info("Choose and upload a document to preview it here.")
        else:
            st.markdown(f"**{preview_title}**")
            if preview_kind == "csv":
                if preview_data:
                    st.dataframe(preview_data, height=380, hide_index=True, use_container_width=True)
                else:
                    st.info("The CSV has a header but no data rows.")
            elif preview_kind == "json":
                st.json(preview_data)
            elif preview_kind in {"markdown", "pdf"}:
                st.markdown(preview_text)
            elif preview_kind == "docx":
                for style_name, paragraph_text in preview_paragraphs:
                    style_parts = style_name.lower().split()
                    if style_parts and style_parts[0] == "heading" and style_parts[-1].isdigit():
                        heading_level = min(int(style_parts[-1]) + 1, 6)
                        st.markdown(f"{'#' * heading_level} {paragraph_text}")
                    elif style_name.lower() == "title":
                        st.markdown(f"## {paragraph_text}")
                    else:
                        st.markdown(paragraph_text)
                for table_number, table in enumerate(preview_tables, start=1):
                    st.caption(f"Table {table_number}")
                    st.dataframe(table, height=250, hide_index=True, use_container_width=True)
            else:
                st.markdown(
                    "<div style='white-space: pre-wrap; overflow-wrap: anywhere; "
                    "line-height: 1.65; font-size: 1rem;'>"
                    f"{html.escape(preview_text)}"
                    "</div>",
                    unsafe_allow_html=True,
                )

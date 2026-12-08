import os
import shutil
import base64

import fitz  # PyMuPDF
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv
from openai import OpenAI

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from pptx import Presentation
from docx import Document as DocxDocument


# -----------------------------
# CONFIG
# -----------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

UPLOAD_FOLDER = "uploads"
DIAGRAM_FOLDER = "diagrams"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DIAGRAM_FOLDER, exist_ok=True)

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vectorstore = None


# -----------------------------
# DATA MODEL
# -----------------------------

class Question(BaseModel):
    question: str


# -----------------------------
# LOAD PPTX
# -----------------------------

def load_pptx(path):

    docs = []
    prs = Presentation(path)

    for i, slide in enumerate(prs.slides):

        text = ""

        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"

        docs.append(
            Document(
                page_content=text,
                metadata={"page": i + 1, "source": path}
            )
        )

    return docs


# -----------------------------
# LOAD DOCX
# -----------------------------

def load_docx(path):

    doc = DocxDocument(path)

    text = "\n".join([p.text for p in doc.paragraphs])

    return [
        Document(
            page_content=text,
            metadata={"source": path, "page": "DOCX"}
        )
    ]


# -----------------------------
# EXTRACT IMAGES FROM PDF
# -----------------------------

def extract_pdf_images(pdf_path):

    images = []

    pdf = fitz.open(pdf_path)

    for page_index in range(len(pdf)):

        page = pdf[page_index]
        image_list = page.get_images()

        for img_index, img in enumerate(image_list):

            xref = img[0]
            pix = fitz.Pixmap(pdf, xref)

            image_name = f"{DIAGRAM_FOLDER}/page{page_index+1}_{img_index}.png"

            if pix.n < 5:
                pix.save(image_name)
            else:
                pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(image_name)

            images.append(image_name)

    return images


# -----------------------------
# LOAD DOCUMENTS
# -----------------------------

def load_documents(file_path):

    if file_path.endswith(".pdf"):

        loader = PyPDFLoader(file_path)
        docs = loader.load()

        extract_pdf_images(file_path)

        return docs

    if file_path.endswith(".pptx"):
        return load_pptx(file_path)

    if file_path.endswith(".docx"):
        return load_docx(file_path)

    return []


# -----------------------------
# UPLOAD FILE
# -----------------------------

@app.post("/upload")

async def upload_file(file: UploadFile = File(...)):

    filepath = f"{UPLOAD_FOLDER}/{file.filename}"

    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    docs = load_documents(filepath)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    global vectorstore

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return {"message": "Document processed successfully"}


# -----------------------------
# GENERATE AI DIAGRAM
# -----------------------------

def generate_diagram(text):

    prompt = f"""
Create a simple educational diagram explaining this concept.

{text}
"""

    response = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024"
    )

    image_base64 = response.data[0].b64_json
    image_bytes = base64.b64decode(image_base64)

    filename = f"{DIAGRAM_FOLDER}/ai_diagram.png"

    with open(filename, "wb") as f:
        f.write(image_bytes)

    return filename


# -----------------------------
# ASK QUESTION
# -----------------------------

@app.post("/ask")

def ask_question(q: Question):

    if vectorstore is None:
        return {"answer": "Please upload a document first"}

    docs = vectorstore.similarity_search(q.question, k=3)

    context = docs[0].page_content
    page = docs[0].metadata.get("page", "Unknown")

    prompt = f"""
You are an academic study assistant.

Use the document content to answer the question.

Document Content:
{context}

Student Question:
{q.question}

Formatting rules:

1 mark question:
- short definition

3 marks:
- explanation
- bullet points

5 marks:
- definition
- explanation
- steps
- ASCII diagram

Structure answer like:

TITLE

Definition

Explanation

Diagram
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a study assistant."},
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.choices[0].message.content

    diagram = generate_diagram(context)

    return {
        "answer": answer,
        "source": f"Page {page}",
        "diagram": diagram
    }
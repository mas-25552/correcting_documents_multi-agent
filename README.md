# DocAgent — Multi-Agent Intelligent Document Assistant

An AI-powered multi-agent document analysis, correction, and structuring assistant built with **Streamlit**, **LangGraph**, **Groq**, and **Tavily**.

## Features

- **Multi-format Input**: Upload `.pdf`, `.docx`, `.txt`, `.md`, or images (`.png`, `.jpg`, `.jpeg`) with OCR (`pytesseract` + Groq Vision fallback), or paste raw text directly.
- **Smart Document Routing (`Subject Agent`)**:
  - Classifies documents (`CV`, `Motivation Letter`, `Official / Administrative`, `Research / Report`, `General`) and detects language (`FR` / `EN`).
  - **CV & Motivation Letter**: Skips web search and compares against an optional **Reference Context** (e.g., Job Description).
  - **Official / Administrative**: Skips web search and focuses on grammar, formal tone, consistency, and missing fields.
  - **Research / Factual Reports**: Triggers **Tavily Web Search** to fact-check claims against online sources.
- **Correction & Synthesis (`Correction Agent`)**:
  - Uses Groq with Pydantic structured outputs to detect errors (`grammar`, `fact_check`, `coherence`, `missing_info`, `style`), flag contradictions/missing details, and generate a structured synthesis.
- **Human-in-the-Loop Approval (`Modification & Export`)**:
  - Review every proposed change as a visual diff and **Accept** or **Reject** individually (or accept all).
  - Chat in natural language with the assistant for targeted reformulations or Q&A.
  - Export the finalized document to **DOCX**, **PDF**, **Markdown**, or **TXT**.
- **Flexible API Key Management**:
  - Load keys from a local `.env` file **or** enter `GROQ_API_KEY` and `TAVILY_API_KEY` directly in the Streamlit sidebar.

## Architecture

```text
Input (File / Text + Optional Reference Context)
   │
   ▼
[Extractor] ──► PyMuPDF / python-docx / Tesseract OCR / Groq Vision
   │
   ▼
[Subject & Router Agent] ──► Classifies document type & decides pipeline
   │
   ├── (if research/factual & web search enabled) ──► [Search Web Agent (Tavily)]
   │
   ▼
[Correction & Synthesis Agent] ──► Structured diffs + missing info + synthesis
   │
   ▼
[Streamlit Human-in-the-Loop UI] ──► Approve/Reject diffs + Chat + Export
```

## Quickstart

1. **Clone & install dependencies**:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **(Optional) Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Fill in `GROQ_API_KEY` and `TAVILY_API_KEY` (or leave `.env` empty and enter them in the app's sidebar).

3. **(Optional) Tesseract OCR**:
   For local OCR on scanned PDFs/images, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract). If Tesseract is not installed, the app automatically falls back to Groq Vision when an API key is provided.

4. **Run the app**:
   ```bash
   streamlit run app.py
   ```

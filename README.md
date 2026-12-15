# Cervical Cancer Study Extractor (RAG Pipeline)

This project contains a Python-based extraction pipeline designed to process research papers on Cervical Cancer (CaCx) and export structured data into Excel.

## Prerequisites

Before running the script, ensure you have the following installed:

1. **Python 3.14+**
2. **Ollama** (for running the local LLM)
    - [Download Ollama here](https://ollama.com/)
    - After installation, run: `ollama pull qwen2.5:3b`

## Setup Instructions

1. **Install Dependencies**:
   Run the following command in your terminal to install the required Python packages:

   ```bash
   pip install pymupdf4llm langchain-core langchain-text-splitters langchain-huggingface langchain-chroma langchain-ollama sentence-transformers chromadb pycountry rapidfuzz pandas openpyxl pydantic
   ```

2. **Configure File Paths**:
   Open `final_replica_extractor.py` and update the settings at the top of the file to point to your local directories:

   ```python
   # Configuration
   pdf_folder = r"C:\path\to\your\pdfs"
   output_path = r"C:\path\to\your\Final_Extraction_Output.xlsx"
   evidence_path = r"C:\path\to\your\Evidence.csv"
   ```

## How to Use

1. Place your PDF research papers in the configured `pdf_folder`.
2. Ensure you have the `table.xlsx` template file available (this defines the extraction columns).
3. Run the script:
   ```bash
   python final_replica_extractor.py
   ```

## Key Features

- **Automated Extraction**: Processes PDFs to extract study design, findings, country name, and more.
- **Dynamic Country Detection**: Uses `pycountry` and context scanning for accurate country identification.
- **Verification Audit Trail**: Generates an `Evidence.csv` file that traces the source pages and supporting quotes for every extraction.
- **Incremental Processing**: Automatically skips PDFs that have already been processed to save time and resources.
- **Isolated RAG Pipeline**: Each PDF is indexed in its own vector store, preventing information leakage between studies.

## Outputs

- **Final_Extraction_Output.xlsx**: A clean Excel file with structured study data.
- **Evidence.csv**: A detailed log for auditing that includes the PDF name, column, and specific page numbers for every extracted data point.

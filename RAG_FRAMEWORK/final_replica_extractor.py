import os
import re
import glob
import pandas as pd
import pycountry
import pymupdf4llm
from pydantic import BaseModel
from typing import Literal
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

pdf_folder = r"d:\Internship\pdf"
output_path = r"d:\Internship\RAG_FRAMEWORK\Final_Extraction_Output.xlsx"
evidence_path = r"d:\Internship\RAG_FRAMEWORK\Evidence.csv"

COLUMNS = [
    'Title of the study {Cervical cancer or (CaCx)}',
    'Study design',
    'Study Findings',
    'Study Objectives',
    'Country Name',
    'Availability of CaCx screening tests (avialble, but might not included in the mational program)',
    'Type of CaCx screening tests the nation adopted for routine screening',
    'Availability of CaCx screening program',
    'Routine CaCx implementation status',
    'CaCx program implementation year',
    'Postive factors on CaCx screening',
    'Negative factors on CaCx screening',
    'Number of recommended CaCx screening in lifetime',
    'study strengths',
    'Study Limitations',
    'Other Key findings',
    'Age recommended for screening',
    'Conclusion',
    'Decision',
    'Reason'
]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatOllama(model="qwen2.5:3b", temperature=0)

variants = {}
for c in pycountry.countries:
    short = getattr(c, "common_name", c.name)
    for v in [c.name, getattr(c, "common_name", None), getattr(c, "official_name", None)]:
        if v: variants[v.lower()] = short
variant_list = sorted(variants.keys(), key=len, reverse=True)

def extract_country(text):
    text_low = text.lower()
    for v in variant_list:
        if re.search(rf"\b{re.escape(v)}\b", text_low):
            return variants[v]
    return "not specified"

def process_pdf(pdf_path, all_evidence):
    name = os.path.basename(pdf_path)
    pages_data = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs_list = []
    full_text_pages = []

    for page_info in pages_data:
        pno = page_info.get("metadata", {}).get("page", 0) + 1
        page_text = page_info.get("text", "")
        full_text_pages.append((pno, page_text))
        for piece in splitter.split_text(page_text):
            docs_list.append(Document(page_content=piece, metadata={"page": pno}))

    vectorstore = Chroma.from_documents(docs_list, embeddings)
    md_text = "\n".join([p[1] for p in full_text_pages])
    data = {'Source_PDF': name}

    queries = {
        'Title of the study {Cervical cancer or (CaCx)}': 'What is the title of the study?',
        'Study design': 'What is the study design?',
        'Study Findings': 'What are the main findings?',
        'Study Objectives': 'What is the objective?',
        'Country Name': 'What is the country where the study was conducted?',
        'Availability of CaCx screening tests (avialble, but might not included in the mational program)': 'What screening tests are available?',
        'Type of CaCx screening tests the nation adopted for routine screening': 'Which routine screening test is used?',
        'Availability of CaCx screening program': 'Is there a screening program?',
        'Routine CaCx implementation status': 'How is screening implemented?',
        'CaCx program implementation year': 'What year was the program conducted?',
        'Postive factors on CaCx screening': 'What are the positive factors?',
        'Negative factors on CaCx screening': 'What are the barriers or negative factors?',
        'Number of recommended CaCx screening in lifetime': 'How many screenings recommended in lifetime?',
        'study strengths': 'What are the strengths?',
        'Study Limitations': 'What are the limitations?',
        'Other Key findings': 'Any other key findings?',
        'Age recommended for screening': 'What is the recommended age for screening?',
        'Conclusion': 'What is the conclusion?'
    }

    for col, query in queries.items():
        if col == 'Country Name':
            snippet = md_text[:3000]
            answer = extract_country(snippet)
            data[col] = answer
            all_evidence.append({'pdf': name, 'column': col, 'pages': '1'})
        elif col == 'Title of the study {Cervical cancer or (CaCx)}':
            title_prompt = ChatPromptTemplate.from_template(
                "Extract the study title from the following text. Output ONLY the title string.\n\nText: {context}\n\nTitle:"
            )
            res = llm.invoke(title_prompt.format(context=md_text[:500].replace("\n", " ")))
            ans = res.content.strip() if hasattr(res, 'content') else str(res).strip()
            data[col] = ans.split('\n')[0].strip('"\' ')
            all_evidence.append({'pdf': name, 'column': col, 'pages': '1'})
        else:
            docs = vectorstore.similarity_search(query, k=2)
            context = " ".join([d.page_content for d in docs])
            pages_list = sorted(list(set([d.metadata.get("page", 1) for d in docs])))
            res = llm.invoke(f"Answer in one sentence: {query}\n\nContext: {context}")
            data[col] = (res.content if hasattr(res, 'content') else str(res)).strip()
            all_evidence.append({'pdf': name, 'column': col, 'pages': ",".join(map(str, pages_list))})

    neg_factors = str(data.get('Negative factors on CaCx screening', '')).lower()
    data['Decision'] = "should be included" if "barrier" in neg_factors or "lack" in neg_factors else "should be excluded"
    reason_res = llm.invoke(f"Based on: {data.get('Title of the study {Cervical cancer or (CaCx)}', 'N/A')}, {data.get('Study Findings', 'N/A')}, {neg_factors}. Provide a short reason why this is relevant.")
    data['Reason'] = (reason_res.content if hasattr(reason_res, 'content') else str(reason_res)).strip()

    vectorstore.delete_collection()
    return data

def main():
    files = glob.glob(os.path.join(pdf_folder, "*.pdf"))
    all_data = []
    all_evidence = []
    existing_pdfs = set()
    if os.path.exists(output_path):
        try:
            df = pd.read_excel(output_path)
            if 'Source_PDF' in df.columns:
                existing_pdfs = set(df['Source_PDF'].dropna().astype(str).tolist())
                all_data = df.to_dict('records')
        except: pass
    if os.path.exists(evidence_path):
        try:
            all_evidence = pd.read_csv(evidence_path).to_dict('records')
        except: pass

    for f in files:
        fname = os.path.basename(f)
        if fname in existing_pdfs: continue
        try:
            all_data.append(process_pdf(f, all_evidence))
        except Exception as e: print(f"Error {f}: {e}")

    if all_data:
        df = pd.DataFrame(all_data)
        for col in COLUMNS:
            if col not in df.columns: df[col] = None
        df[['Source_PDF'] + COLUMNS].to_excel(output_path, index=False)
        pd.DataFrame(all_evidence).to_csv(evidence_path, index=False)

if __name__ == "__main__":
    main()
import os
import json
import re
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Load environment variables (reaching up to the root if needed)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

def prepare_output_dir(output_dir):
    """Wipes the output directory to ensure a fresh start."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    else:
        for filename in os.listdir(output_dir):
            file_path = os.path.join(output_dir, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
    print(f"Output directory '{output_dir}' cleaned.")

def extract_text_from_pdf(pdf_path):
    """Extracts text chunks from a single PDF file."""
    print(f"Extracting text from {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    return loader.load()

def generate_qa_pairs(documents, num_questions=50):
    """Uses OpenAI to generate Ground Truth Q&A pairs from document chunks."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # We'll use a subset of chunks to avoid blowing up context/time
    # Pick a few representative chunks from throughout the doc
    if len(documents) > num_questions:
        step = len(documents) // num_questions
        selected_docs = [documents[i * step] for i in range(num_questions)]
    else:
        selected_docs = documents

    qa_pairs = []
    
    prompt = ChatPromptTemplate.from_template(
        "You are an expert at creating RAG evaluation datasets.\n"
        "Given the following context from a document, generate exactly ONE high-quality question and its corresponding answer.\n"
        "The answer must be purely based on the provided context.\n\n"
        "Context:\n{context}\n\n"
        "Return the output as a JSON object with keys 'question', 'answer', and 'contexts' (where 'contexts' is a list containing the original context string)."
    )
    
    chain = prompt | llm | JsonOutputParser()

    for i, doc in enumerate(selected_docs):
        print(f"  Generating Q&A pair {i+1}/{len(selected_docs)}...")
        try:
            result = chain.invoke({"context": doc.page_content})
            # Ensure the structure matches what we expect
            if "question" in result and "answer" in result:
                qa_pairs.append({
                    "id": len(qa_pairs) + 1,
                    "question": result["question"],
                    "answer": result["answer"],
                    "contexts": [doc.page_content]
                })
        except Exception as e:
            print(f"  Error generating pair {i+1}: {e}")
            
    return qa_pairs

def save_as_jsonl(all_data, filename):
    """Saves the combined dataset into a single JSON file (as a manifest)."""
    with open(filename, 'w', encoding='utf-8') as f:
        # Saving as a list of objects for easier processing by the splitter logic
        json.dump(all_data, f, indent=4)
    print(f"Master evaluation data saved to {filename}")

def split_dataset(input_file, output_dir):
    """Splits the master JSON file into individual files for the Streamlit App."""
    print(f"Splitting {input_file} into individual files...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    count = 0
    for item in data:
        idx = item.get("id", count + 1)
        filename = os.path.join(output_dir, f"eval_data_{idx}.json")
        with open(filename, 'w', encoding='utf-8') as out_f:
            json.dump(item, out_f, indent=4)
        count += 1
    
    print(f"Success! Created {count} individual evaluation files in '{output_dir}'.")

def main():
    # Configuration
    data_dir = os.path.dirname(__file__)
    output_dir = os.path.join(data_dir, "split_eval_data")
    master_json = os.path.join(data_dir, "evaluationData1.json")
    
    # 1. Clean up
    prepare_output_dir(output_dir)
    
    # 2. Find all PDFs in the data folder
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    if not pdf_files:
        print("No PDF files found in the data directory!")
        return
        
    all_qa_pairs = []
    
    # 3. Process each PDF
    for pdf_path in pdf_files:
        docs = extract_text_from_pdf(pdf_path)
        qa_pairs = generate_qa_pairs(docs, num_questions=50) # Target 50 questions for a robust dataset
        all_qa_pairs.extend(qa_pairs)
        
    if not all_qa_pairs:
        print("No QA pairs were generated.")
        return
        
    # Re-index all pairs sequentially
    for i, pair in enumerate(all_qa_pairs):
        pair["id"] = i + 1
        
    # 4. Save master
    save_as_jsonl(all_qa_pairs, master_json)
    
    # 5. Split for App
    split_dataset(master_json, output_dir)

if __name__ == "__main__":
    main()

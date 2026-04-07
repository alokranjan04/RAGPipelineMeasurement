import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_qdrant import QdrantVectorStore

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import json
import random
import glob
from datasets import Dataset
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.run_config import RunConfig

from langchain_community.retrievers import BM25Retriever
from langchain_cohere import CohereRerank
from langfuse.langchain import CallbackHandler
import time
import os

from prompts import RAG_SYSTEM_PROMPT

# Optional Langfuse Configuration
if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
    langfuse_handler = CallbackHandler()
    callbacks_list = [langfuse_handler]
else:
    langfuse_handler = None
    callbacks_list = []

load_dotenv()

st.set_page_config(page_title="RAG Pipeline App", layout="wide") # Widened for the 4-model arena
st.title("📄 Advanced RAG Observability & Benchmark")

# --- SESSION STATE (Reliability Tracking) ---
if "model_stats" not in st.session_state:
    # Initialize session telemetry for failure rates and citation avg
    st.session_state.model_stats = {
        name: {"attempts": 0, "success": 0, "total_citations": 0} 
        for name in ["Llama 3.2 (Local)", "Mistral 7B (Local)", "Phi-4 Mini (Local)", "GPT-4o Mini (Cloud)"]
    }


# --- GLOBAL CONFIGURATION (Sidebar) ---
with st.sidebar:
    st.header("⚙️ Global Hyperparameters")
    temperature = st.slider("Temperature (Creativity)", 0.0, 1.0, 0.0, 0.05)
    top_p = st.slider("Top P (Nucleus Sampling)", 0.5, 1.0, 0.9, 0.05)
    
    st.markdown("---")
    st.caption("Pricing Model (USD):")
    st.code("gpt-4o-mini: $0.15/$0.60 per 1M\nCohere Rerank: $0.002 per query\nLocal: $0.00 (Free)")

def get_ollama_resources(model_name_query):
    """Parses 'ollama ps' to find VRAM and Hardware usage for a specific local model."""
    import subprocess
    import re
    try:
        # Run command with timeout to prevent hang
        result = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=2)
        if result.returncode != 0:
            return "N/A", "N/A"
        
        # Look for the model in the output table
        lines = result.stdout.strip().split("\n")
        if len(lines) < 2: return "0 GB", "Idle" 
        
        # The user provided schema: NAME ID SIZE PROCESSOR CONTEXT UNTIL
        # We search for the row matching our model name (e.g. llama3.2)
        target_token = model_name_query.split(":")[0] # 'llama3.2' from 'llama3.2:latest'
        for line in lines[1:]:
            if target_token in line:
                # Use regex to find "X.X GB" (Size) and "X% GPU/CPU" (Processor)
                size_match = re.search(r"(\d+(\.\d+)?\s+[KMGT]B)", line)
                proc_match = re.search(r"(\d+%\s+(GPU|CPU))", line)
                
                size = size_match.group(1) if size_match else "N/A"
                proc = proc_match.group(1) if proc_match else "N/A"
                return size, proc
                
        return "0 GB", "Cached"
    except:
        return "N/A", "N/A"

def calculate_cost(model_name, input_tokens, output_tokens):
    """Computes real dollar fees for cloud models + Cohere fixed fee."""
    cohere_fee = 0.002 # Fixed per query reranking
    
    if "GPT" in model_name:
        # GPT-4o-mini: $0.15 / 1M input, $0.60 / 1M output
        prompt_cost = (input_tokens / 1_000_000) * 0.15
        completion_cost = (output_tokens / 1_000_000) * 0.60
        return prompt_cost + completion_cost + cohere_fee
    
    return cohere_fee # Local models only pay the Cohere tax for reranking

def calculate_citation_coverage(text, num_sources=4):
    """Parses text for [Source X] patterns and calculates usage %."""
    import re
    if not text: return 0.0
    # Find all unique digits inside [Source X] brackets
    found_sources = set(re.findall(r"\[Source\s*(\d+)\]", text, re.IGNORECASE))
    unique_cited = len(found_sources)
    coverage = (unique_cited / num_sources) * 100 if num_sources > 0 else 0
    return min(coverage, 100.0) # Cap at 100%

st.write("Upload a PDF document and ask questions about its content.")



# Function to load and process the document
@st.cache_resource(show_spinner=False)
def process_document(file_bytes):
    # Save the uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_file_path = tmp_file.name

    try:
        # Load PDF
        loader = PyPDFLoader(tmp_file_path)
        docs = loader.load()

        # Split documents
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splitted_docs = splitter.split_documents(docs)

        # Embeddings (Switched to a proper semantic embedding model)
        embedding_model = OllamaEmbeddings(model="nomic-embed-text")
        
        # 1. Keyword Store mapped to fast BM25
        bm25_retriever = BM25Retriever.from_documents(splitted_docs)
        
        # 2. Vector store mapped to local Qdrant
        vector_store = QdrantVectorStore.from_documents(
            documents=splitted_docs,
            embedding=embedding_model,
            url="http://localhost:6333",
            collection_name="rag_documents",
            force_recreate=True
        )
        return vector_store, bm25_retriever, splitted_docs
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

# File Uploader
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Processing document embeddings..."):
        vector_store, bm25_retriever, splitted_docs = process_document(uploaded_file.getvalue())
    st.success("Document processed and loaded successfully!")

    # UI to watch chunks and embeddings
    with st.expander("🔍 View Chunks and Embeddings (Under the hood)"):
        st.write(f"Total chunks created: **{len(splitted_docs)}**")
        
        if len(splitted_docs) > 0:
            chunk_idx = st.slider("Select chunk to view", 1, len(splitted_docs), 1) - 1
            selected_chunk = splitted_docs[chunk_idx]
            
            st.markdown("**Chunk Content:**")
            st.info(selected_chunk.page_content)
            
            st.markdown("**Chunk Metadata:**")
            st.json(selected_chunk.metadata)
            
            # Show embedding for the chosen chunk dynamically
            st.markdown("**Embedding Preview:**")
            embedding_model = OllamaEmbeddings(model="nomic-embed-text")
            sample_embedding = embedding_model.embed_query(selected_chunk.page_content)
            
            st.write(f"*Vector Dimensions:* `{len(sample_embedding)}`")
            st.write("*First 10 values:*")
            st.json(sample_embedding[:10])

    # LLM setup (Legacy, kept for eval backward compatibility)
    llm = ChatOllama(model="llama3.2", temperature=0)

    # 1. Multi-Model Matrix Selection
    llm_models = {
        "Llama 3.2 (Local)": ChatOllama(model="llama3.2", temperature=temperature, top_p=top_p),
        "Mistral 7B (Local)": ChatOllama(model="mistral:7b", temperature=temperature, top_p=top_p),
        "Phi-4 Mini (Local)": ChatOllama(model="phi4-mini:latest", temperature=temperature, top_p=top_p),
        "GPT-4o Mini (Cloud)": ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY", ""), temperature=temperature, top_p=top_p)
    }

    # 1. Base Retrievers (Retrieving huge batch: k=15)
    qdrant_retriever = vector_store.as_retriever(search_kwargs={"k": 15})
    bm25_retriever.k = 15

    # 2. Contextual Compression Reranker Configuration
    cohere_api_key = os.getenv("COHERE_API_KEY")
    if not cohere_api_key:
        st.error("COHERE_API_KEY is missing from .env! Cannot perform reranking.")
        st.stop()
        
    compressor = CohereRerank(
        cohere_api_key=cohere_api_key,
        model="rerank-multilingual-v3.0",  # 👈 REQUIRED
        top_n=4
    )    
    # 3. Custom Advanced Retriever (Replaces missing Langchain modules)
    class AdvancedRetriever:
        def invoke(self, query: str, config: dict = None):
            cb = config.get("callbacks") if config else None
            q_docs = qdrant_retriever.invoke(query, config=config)
            b_docs = bm25_retriever.invoke(query, config=config)
            
            # Reciprocal Rank Fusion (RRF) algorithm
            fused_scores = {}
            for doc_list in [q_docs, b_docs]:
                for rank, doc in enumerate(doc_list):
                    doc_hash = doc.page_content
                    if doc_hash not in fused_scores:
                        fused_scores[doc_hash] = {"doc": doc, "score": 0.0}
                    fused_scores[doc_hash]["score"] += 1.0 / (rank + 60.0)
            
            sorted_docs = sorted(fused_scores.values(), key=lambda x: x["score"], reverse=True)
            top_docs = [item["doc"] for item in sorted_docs[:15]]
            
            # Cohere Cross-Encoder Reranking
            return compressor.compress_documents(top_docs, query, callbacks=cb)
            
    retriever = AdvancedRetriever()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    
    def format_docs(docs):
        # Format the fetched text with designated citation blocks for the LLM
        return "\n\n".join([f"[Source {i+1}]:\n{doc.page_content}" for i, doc in enumerate(docs)])

    # Query Input
    st.markdown("---")
    st.subheader("Ask a Question")
    query = st.text_input("Enter your query about the document:")
    
    if query:
        with st.chat_message("user"):
            st.markdown(query)
            
        with st.spinner("Fetching optimal context chunks (Cohere Cross-Encoder + RRF)..."):
            t_retrieval_start = time.time()
            retrieved_docs = retriever.invoke(query, config={"callbacks": callbacks_list})
            formatted_context = format_docs(retrieved_docs)
            t_retrieval_end = time.time()
            
            # Show Debug Context
            with st.expander(f"🛠️ Show Retrieved Context to verify database match (Fetched in {t_retrieval_end - t_retrieval_start:.2f}s)", expanded=False):
                if not retrieved_docs:
                    st.warning("No context was retrieved!")
                else:
                    for i, doc in enumerate(retrieved_docs):
                        st.markdown(f"**Chunk {i+1}**:")
                        st.info(doc.page_content)
                        
        st.markdown("### Model Architectures Combat Arena ⚔️")
        cols = [st.columns(2), st.columns(2)]
        
        # Parallel Execution (drawn sequentially to protect Local GPU VRAM)
        for idx, (model_name, model_instance) in enumerate(llm_models.items()):
            row_idx = idx // 2
            col_idx = idx % 2
            current_col = cols[row_idx][col_idx]
            
            with current_col:
                st.markdown(f"#### {model_name}")
                # Use a specific order of placeholders to prevent UI jumping
                text_placeholder = st.empty()
                expander_placeholder = st.empty()
                telemetry_placeholder = st.empty()
                full_response = ""
                
                # Dynamic LCEL specific to this LLM
                chain = prompt | model_instance | StrOutputParser()
                
                t0 = time.time()
                first_token_time = None
                
                with st.spinner(f"{model_name} thinking..."):
                    try:
                        stream = chain.stream(
                            {"context": formatted_context, "input": query},
                            config={"callbacks": callbacks_list, "run_name": f"Generate_{model_name.replace(' ', '')}"}
                        )
                        
                        for chunk in stream:
                            if first_token_time is None and chunk.strip() != "":
                                first_token_time = time.time()
                            full_response += chunk
                            text_placeholder.markdown(full_response + "▌")
                            
                        # --- PREMIUM CSS-BASED 5-LINE CLAMP ---
                        t_end = time.time()
                        
                        # Reliability: Mark success
                        st.session_state.model_stats[model_name]["attempts"] += 1
                        st.session_state.model_stats[model_name]["success"] += 1
                        
                        citation_cov = calculate_citation_coverage(full_response, num_sources=4)
                        st.session_state.model_stats[model_name]["total_citations"] += citation_cov
                        
                        # Replace the streaming placeholder with the final CLAMPED version

                        text_placeholder.markdown(f"""
                            <div style="
                                display: -webkit-box;
                                -webkit-line-clamp: 5;
                                -webkit-box-orient: vertical;
                                overflow: hidden;
                                text-overflow: ellipsis;
                                line-height: 1.5;
                                height: 7.5em; /* 1.5 line-height * 5 lines */
                                border-bottom: 1px solid #f0f2f6;
                                margin-bottom: 5px;
                            ">
                                {full_response}
                            </div>
                        """, unsafe_allow_html=True)
                        
                        with expander_placeholder.container():
                            with st.expander("🔗 Read More"):
                                st.write(full_response)
                        
                        # --- ADVANCED TELEMETRY ---

                        ttft = first_token_time - t0 if first_token_time else 0
                        total_latency = t_end - t0
                        
                        input_tokens = len(formatted_context + query) / 4.0
                        output_tokens = len(full_response) / 4.0 
                        tps = output_tokens / total_latency if total_latency > 0 else 0
                        
                        cost = calculate_cost(model_name, input_tokens, output_tokens)
                        
                        # Resource footprint (Ollama check)
                        vram, processor = "N/A", "Cloud"
                        if "Local" in model_name:
                            model_id = "llama3.2" if "Llama" in model_name else ("mistral" if "Mistral" in model_name else "phi4-mini")
                            vram, processor = get_ollama_resources(model_id)

                        with telemetry_placeholder.container():
                            st.caption("⚙️ **Advanced Telemetry**")
                            # Row 1: Speed
                            t_col1, t_col2, t_col3 = st.columns(3)
                            t_col1.metric("⏱️ TTFT", f"{ttft:.2f}s")
                            t_col2.metric("⚡ T/sec", f"{tps:.1f}")
                            t_col3.metric("⏳ Total", f"{total_latency:.2f}s")
                            
                            # Row 2: Resources & Cost
                            r_col1, r_col2, r_col3 = st.columns(3)
                            r_col1.metric("🧠 VRAM", vram)
                            r_col2.metric("🔌 Load", processor)
                            r_col3.metric("💵 Cost", f"${cost:.4f}")
                            
                            # Row 3: Reliability & Citations
                            rel_col1, rel_col2, rel_col3 = st.columns(3)
                            stats = st.session_state.model_stats[model_name]
                            success_rate = (stats["success"] / stats["attempts"] * 100) if stats["attempts"] > 0 else 0
                            
                            rel_col1.metric("📏 Citation", f"{citation_cov:.0f}%")
                            rel_col2.metric("📉 Success", f"{success_rate:.0f}%")
                            rel_col3.write("") # Spacer
                            
                    except Exception as e:
                        st.session_state.model_stats[model_name]["attempts"] += 1
                        response_placeholder.error(f"Error executing {model_name}. Do you have OpenAI keys set or the Ollama models correctly pulled locally? Error: {e}")
                        
        st.markdown("---")

    # RAG Evaluation Section
    st.markdown("---")
    with st.expander("📊 RAG Evaluation (Ragas)"):
        st.write("Perform a 'Quality vs Speed' benchmark across selected models.")
        
        eval_models = st.multiselect(
            "Select models to evaluate:", 
            options=list(llm_models.keys()), 
            default=list(llm_models.keys()) # Select all 4 by default
        )
        
        num_questions = st.selectbox("Number of random questions to evaluate:", [5, 10, 20, 50], index=0)
        
        if st.button("Run Benchmark (Quality vs Speed)"):
            eval_dir = os.path.join("data", "split_eval_data")
            if not os.path.exists(eval_dir):
                st.error(f"Evaluation directory not found: {eval_dir}")
            else:
                json_files = glob.glob(os.path.join(eval_dir, "*.json"))
                if not json_files:
                    st.error("No JSON files found in the evaluation directory.")
                else:
                    # Randomly sample files
                    if num_questions < len(json_files):
                        selected_files = random.sample(json_files, num_questions)
                    else:
                        selected_files = json_files
                        
                    # Results mapping for the final visualization
                    benchmark_results = []
                    
                    for model_name_eval in eval_models:
                        st.subheader(f"🔍 Benchmarking {model_name_eval}")
                        model_instance_eval = llm_models[model_name_eval]
                        
                        data_samples = {
                            "question": [],
                            "answer": [],
                            "contexts": [],
                            "ground_truth": []
                        }
                        latencies = []
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for i, file_path in enumerate(selected_files):
                            status_text.text(f"[{model_name_eval}] Q {i+1}/{len(selected_files)} | Fetching context & generating answer...")
                            with open(file_path, 'r', encoding='utf-8') as f:
                                item = json.load(f)
                                
                            question_text = item.get("question", "")
                            ground_truth_text = item.get("answer", "")
                            
                            # 1. Retrieval (one call shared for all models would be more efficient, but let's keep it clean for individual tracing)
                            t_start = time.time()
                            docs = retriever.invoke(question_text, config={"callbacks": callbacks_list})
                            contexts_list = [doc.page_content for doc in docs]
                            formatted_context = format_docs(docs)
                            
                            # 2. Generation
                            raw_prompt = prompt.invoke({"context": formatted_context, "input": question_text})
                            generated_answer = model_instance_eval.invoke(raw_prompt).content
                            t_end = time.time()
                            
                            latencies.append(t_end - t_start)
                            data_samples["question"].append(question_text)
                            data_samples["answer"].append(generated_answer)
                            data_samples["contexts"].append(contexts_list)
                            data_samples["ground_truth"].append(ground_truth_text)
                            
                            progress_bar.progress((i + 1) / len(selected_files))
                        
                        status_text.text(f"Computing Ragas Scores for {model_name_eval}...")
                        dataset = Dataset.from_dict(data_samples)
                        
                        # Use Stability Configuration for Ragas
                        eval_run_config = RunConfig(timeout=300, max_workers=1)
                        
                        try:
                            # Use OpenAI as the evaluator for stability (less parsing errors)
                            evaluator_llm = llm_models["GPT-4o Mini (Cloud)"]
                            
                            result = evaluate(
                                dataset,
                                metrics=[faithfulness, answer_relevancy],
                                llm=evaluator_llm,
                                embeddings=embedding_model,
                                run_config=eval_run_config,
                                raise_exceptions=False # Don't crash on single row failure
                            )
                            
                            avg_latency = sum(latencies) / len(latencies)
                            
                            # Robustly compute mean from dataframe (handles NaNs and missing metrics better than result["name"])
                            result_df = result.to_pandas()
                            f_score = result_df["faithfulness"].mean() if "faithfulness" in result_df.columns else 0.0
                            r_score = result_df["answer_relevancy"].mean() if "answer_relevancy" in result_df.columns else 0.0
                            
                            # Fallback if mean is NaN
                            import numpy as np
                            f_score = 0.0 if np.isnan(f_score) else f_score
                            r_score = 0.0 if np.isnan(r_score) else r_score
                            
                            q_score = (f_score + r_score) / 2
                            
                            
                            # Benchmark-specific citation check
                            total_citations_eval = sum([calculate_citation_coverage(ans) for ans in data_samples["answer"]])
                            avg_citations_eval = total_citations_eval / len(selected_files)

                            benchmark_results.append({
                                "Model": model_name_eval,
                                "Avg Latency (s)": avg_latency,
                                "Quality Score": q_score,
                                "Citation Coverage (%)": avg_citations_eval,
                                "Faithfulness": result["faithfulness"],
                                "Relevancy": result["answer_relevancy"]
                            })

                            
                            st.write(f"✅ {model_name_eval} Results:")
                            # Extract only the aggregate scores and convert to standard floats for serialization
                            clean_scores = {k: float(v) for k, v in dict(result).items() if isinstance(v, (int, float, list)) and k != 'ds'}
                            st.json(clean_scores)
                            
                            
                        except Exception as e:
                            st.error(f"Ragas evaluation failed for {model_name_eval}: {e}")
                            
                        status_text.empty()
                        progress_bar.empty()
                    
                    if benchmark_results:
                        import pandas as pd
                        st.markdown("---")
                        st.header("🚀 Quality vs. Speed Benchmark")
                        bench_df = pd.DataFrame(benchmark_results)
                        
                        col_a, col_b = st.columns([1, 2])
                        with col_a:
                            st.write("### Metrics Summary")
                            st.dataframe(bench_df)
                        
                        with col_b:
                            st.write("### The Tradeoff Matrix")
                            st.scatter_chart(
                                bench_df, 
                                x="Avg Latency (s)", 
                                y="Quality Score", 
                                color="Model",
                                size=50
                            )
                            st.caption("Point further TOP-LEFT = Best Performance (High Quality, Low Latency)")
                        
                        # --- COMPARATIVE BAR CHART ---
                        st.markdown("---")
                        st.write("### 📊 Side-by-Side Efficiency Analysis")
                        st.bar_chart(
                            bench_df,
                            x="Model",
                            y=["Quality Score", "Avg Latency (s)"],
                            color=["#1f77b4", "#ff7f0e"] # Distinguish Quality vs. Speed
                        )
                        st.caption("Lower Latency (Orange) + Higher Quality (Blue) is the goal!")
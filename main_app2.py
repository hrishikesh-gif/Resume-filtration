# gemini_flash_resume_filter_final_optimized_v2.py
import streamlit as st
import pandas as pd
import google.generativeai as genai
import json
import re
import time
import base64
import concurrent.futures
from typing import Dict, List, Any
from datetime import datetime
import io
import os
import pdfplumber
from dotenv import load_dotenv
from threading import Lock

# ==========================================
# 🔑 SETUP
# ==========================================
load_dotenv("key.env")
API_KEY = os.getenv("API_KEY")

if not API_KEY:
    st.error("❌ API key missing. Please check your key.env file.")
    st.stop()

genai.configure(api_key=API_KEY)
write_lock = Lock()

HISTORY_FILE = "analysis_history.json"
MAX_TOKENS = 10000
MAX_THREADS = 4
RATE_LIMIT_DELAY = 2.5  # seconds delay between batches

# ==========================================
# 📦 UTILS
# ==========================================
def safe_json_loads(text: str) -> dict:
    """Parse JSON safely from Gemini response text."""
    text = text.strip()
    text = re.sub(r"^```json|```$", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "Invalid JSON returned from model"}

def read_pdf_text(uploaded_file) -> str:
    """Extract text from PDF safely."""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            text = "\n".join([page.extract_text() or "" for page in pdf.pages])
        if len(text) > MAX_TOKENS:
            text = text[:MAX_TOKENS] + "\n...[Truncated for brevity]"
        return text.strip()
    except Exception as e:
        return f"[Error reading file: {e}]"

def save_history_entry(job_description, results):
    """Thread-safe write to history file."""
    new_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "job_description": job_description,
        "results": results,
    }
    try:
        with write_lock:
            if os.path.exists(HISTORY_FILE):
                with open(HISTORY_FILE, "r") as f:
                    data = json.load(f)
            else:
                data = []
            data.append(new_entry)
            with open(HISTORY_FILE, "w") as f:
                json.dump(data, f, indent=2)
    except Exception as e:
        st.warning(f"⚠️ Could not save history: {e}")

def load_history():
    """Safely load analysis history and fix old-format or corrupted entries."""
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                data = json.load(f)

            fixed = []
            for entry in data:
                if isinstance(entry, str):
                    # Handle stringified JSON
                    try:
                        entry = json.loads(entry)
                    except Exception:
                        continue
                if isinstance(entry, dict):
                    # Ensure required keys exist
                    if "job_description" in entry and "results" in entry:
                        fixed.append(entry)
            return fixed
    except Exception as e:
        st.warning(f"⚠️ Error loading history: {e}")
    return []

# ==========================================
# 🧠 GEMINI ANALYSIS FUNCTION
# ==========================================
def analyze_resume(resume_text: str, job_description: str) -> Dict[str, Any]:
    """Single Gemini call for contact extraction + resume analysis."""
    prompt = f"""
You are an expert HR analyst. Analyze the following resume against the given job description.
Return ONLY a valid JSON (no markdown or explanations).

Job Description:
\"\"\"{job_description}\"\"\"

Resume:
\"\"\"{resume_text}\"\"\"

Expected JSON structure:
{{
  "contact_info": {{
    "name": "",
    "email": "",
    "phone": ""
  }},
  "analysis": {{
    "match_score": 0,
    "interview_priority": "High/Medium/Low",
    "key_skills_matched": [],
    "missing_skills": [],
    "summary": "",
    "recommendation": ""
  }}
}}
    """
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        result = safe_json_loads(response.text)
        if "error" in result:
            raise ValueError(result["error"])
        return result
    except Exception as e:
        return {
            "contact_info": {"name": "Unknown", "email": "", "phone": ""},
            "analysis": {
                "match_score": 0,
                "interview_priority": "Low",
                "key_skills_matched": [],
                "missing_skills": [],
                "summary": f"Error analyzing resume: {e}",
                "recommendation": "Manual review recommended."
            }
        }

# ==========================================
# ⚙️ PROCESSING PIPELINE
# ==========================================
def process_resumes(uploaded_files, job_description):
    """Optimized batch processor with I/O separation and rate limiting."""
    # Step 1: Preload text sequentially
    st.info("📄 Extracting text from PDFs...")
    pdf_texts = []
    for file in uploaded_files:
        text = read_pdf_text(file)
        pdf_texts.append((file.name, text))

    results = []
    progress = st.progress(0)
    total = len(pdf_texts)

    # Step 2: Analyze in parallel batches
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        for i, (file_name, text) in enumerate(pdf_texts, 1):
            future = executor.submit(analyze_resume, text, job_description)
            result = future.result()
            results.append({"file_name": file_name, **result})
            progress.progress(i / total)
            time.sleep(RATE_LIMIT_DELAY / MAX_THREADS)

    progress.progress(1.0)
    return results

# ==========================================
# 🎨 STREAMLIT UI
# ==========================================
st.set_page_config(page_title="Gemini Resume Filter", layout="wide")
st.title("⚡ Gemini Resume Filter (Optimized v2.1)")

tab1, tab2 = st.tabs(["🧠 Analyze Resumes", "📜 Past Analyses"])

# ---- Tab 1 ----
with tab1:
    st.subheader("Step 1: Upload Resumes (PDF only)")
    uploaded_files = st.file_uploader("Upload multiple resumes", type=["pdf"], accept_multiple_files=True)

    st.subheader("Step 2: Enter Job Description")
    job_description = st.text_area("Paste job description here")

    if st.button("🚀 Start Analysis") and uploaded_files and job_description.strip():
        with st.spinner("Analyzing resumes..."):
            results = process_resumes(uploaded_files, job_description)
            save_history_entry(job_description, results)

            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    "File Name": r["file_name"],
                    "Name": r["contact_info"]["name"],
                    "Email": r["contact_info"]["email"],
                    "Phone": r["contact_info"]["phone"],
                    "Match Score": r["analysis"]["match_score"],
                    "Interview Priority": r["analysis"]["interview_priority"],
                    "Matched Skills": ", ".join(r["analysis"]["key_skills_matched"]),
                    "Missing Skills": ", ".join(r["analysis"]["missing_skills"]),
                    "Summary": r["analysis"]["summary"],
                    "Recommendation": r["analysis"]["recommendation"],
                }
                for r in results
            ])

            # Rank candidates
            priority_order = {"High": 1, "Medium": 2, "Low": 3}
            df["Rank"] = df["Interview Priority"].map(priority_order)
            df = df.sort_values(by=["Match Score", "Rank"], ascending=[False, True])

            st.success("✅ Analysis Complete!")
            st.dataframe(df, use_container_width=True)

            # Export CSV
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Results (CSV)", data=csv, file_name="resume_analysis_results.csv")

# ---- Tab 2 ----
# ---- Tab 2 ----
with tab2:
    st.subheader("Previous Analyses History")
    history = load_history()

    if history:
        for i, item in enumerate(reversed(history), 1):
            with st.expander(f"📅 {item.get('timestamp', 'Unknown')} — Job {i}"):
                # ✅ Unique key for each text area (fixes duplicate ID error)
                st.text_area(
                    "Job Description",
                    item.get("job_description", ""),
                    height=100,
                    key=f"job_desc_{i}",
                    disabled=True  # optional: makes it read-only
                )

                df = pd.DataFrame([
                    {
                        "File": r.get("file_name", ""),
                        "Name": r.get("contact_info", {}).get("name", ""),
                        "Match Score": r.get("analysis", {}).get("match_score", 0),
                        "Interview Priority": r.get("analysis", {}).get("interview_priority", ""),
                    }
                    for r in item.get("results", [])
                ])

                # ✅ Removed 'key' argument (unsupported)
                st.dataframe(df, use_container_width=True)
    else:
        st.info("No history found yet.")

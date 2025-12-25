import streamlit as st
import pandas as pd
import google.generativeai as genai
import concurrent.futures
import time
from datetime import datetime
import io
from dotenv import load_dotenv
import os

# ===== Load API Key =====
load_dotenv("key.env")
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

# ===== Gemini model =====
MODEL_NAME = "gemini-2.5-flash"

# ===== Constants =====
RATE_LIMIT_DELAY = 1.5
MAX_THREADS_DEFAULT = 6

# ===== Utility Functions =====
def read_pdf_text(file):
    from PyPDF2 import PdfReader
    reader = PdfReader(file)
    return " ".join(page.extract_text() or "" for page in reader.pages)

def analyze_resume(resume_text, job_description):
    model = genai.GenerativeModel(MODEL_NAME)
    prompt = f"""
    Compare this resume against the job description.
    Return a JSON with:
    {{
      "match_score": 0-100,
      "interview_priority": "High" | "Medium" | "Low",
      "key_skills_matched": [],
      "missing_skills": [],
      "summary": "",
      "recommendation": ""
    }}

    Job Description: {job_description}
    Resume: {resume_text[:5000]}
    """
    response = model.generate_content(prompt)
    try:
        text = response.text.strip("```json").strip("```")
        import json
        return json.loads(text)
    except Exception:
        return {
            "match_score": 0,
            "interview_priority": "Low",
            "key_skills_matched": [],
            "missing_skills": [],
            "summary": "Could not parse response.",
            "recommendation": "Manual review suggested."
        }

def process_resumes(uploaded_files, job_description):
    st.info("📄 Extracting text from PDFs...")
    pdf_texts = [(f.name, read_pdf_text(f)) for f in uploaded_files]

    total = len(pdf_texts)
    MAX_THREADS = min(MAX_THREADS_DEFAULT, max(2, len(uploaded_files)//2 or 1))
    results = []
    progress = st.progress(0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        futures = {
            executor.submit(analyze_resume, text, job_description): name
            for name, text in pdf_texts
        }

        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                result = future.result(timeout=120)
                results.append({"file_name": futures[future], **result})
            except Exception as e:
                results.append({
                    "file_name": futures[future],
                    "match_score": 0,
                    "interview_priority": "Low",
                    "key_skills_matched": [],
                    "missing_skills": [],
                    "summary": f"Error: {e}",
                    "recommendation": "Manual review suggested."
                })
            progress.progress(i / total)
            time.sleep(RATE_LIMIT_DELAY / MAX_THREADS)

    progress.progress(1.0)
    return results

# ===== Streamlit App =====
st.set_page_config(page_title="Resume Filter by Hrishikesh", layout="wide")
st.title("🧠 Resume Filter by Hrishikesh")

# ----- Sidebar -----
st.sidebar.header("⚙️ Job Details")
job_role = st.sidebar.text_input("Job Role")
job_description = st.sidebar.text_area("Paste Job Description Here")
uploaded_files = st.sidebar.file_uploader(
    "Upload Resume PDFs", type=["pdf"], accept_multiple_files=True
)

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_files:
    st.sidebar.success(f"{len(uploaded_files)} resumes uploaded ✅")

if st.sidebar.button("🚀 Analyze Resumes"):
    if not job_description.strip():
        st.warning("Please enter a job description first!")
    elif not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        results = process_resumes(uploaded_files, job_description)

        # Create DataFrame
        df = pd.DataFrame(results)
        df["Match Score"] = df["match_score"]
        df["Interview Priority"] = df["interview_priority"]

        # Dashboard metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("📄 Resumes Analyzed", len(df))
        col2.metric("📊 Avg Match Score", f"{df['Match Score'].mean():.1f}%")
        col3.metric("🔥 High Priority", (df["Interview Priority"] == "High").sum())

        # Priority color coding
        def color_priority(val):
            color = {"High": "#16a34a", "Medium": "#facc15", "Low": "#dc2626"}.get(val, "gray")
            return f"background-color: {color}; color: white;"

        st.dataframe(df.style.applymap(color_priority, subset=["Interview Priority"]),
                     use_container_width=True)

        # Save output file
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        role_name = job_role if job_role.strip() else "job"
        filename = f"{role_name}_analysis_{timestamp}.xlsx"

        output = io.BytesIO()
        df.to_excel(output, index=False)
        st.download_button("📥 Download Results", data=output.getvalue(),
                           file_name=filename, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # Limit history to last 5
        st.session_state.history.append({
            "role": job_role,
            "file": filename,
            "timestamp": timestamp,
            "summary": {
                "avg_score": df["Match Score"].mean(),
                "high_priority": (df["Interview Priority"] == "High").sum(),
                "count": len(df)
            }
        })
        st.session_state.history = st.session_state.history[-5:]

        # Footer buttons
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.info("➕ Add more resumes for the same job (just upload & re-run)")
        with c2:
            st.info("🎯 Start analysis for a new job — clear old job info.")

# ===== Recent History Section =====
if st.session_state.history:
    st.markdown("### 🕓 Recent Analyses (Last 5)")
    for entry in reversed(st.session_state.history):
        st.markdown(f"""
        **🧾 Role:** {entry['role'] or 'Untitled'}  
        **📊 Avg Score:** {entry['summary']['avg_score']:.1f}%  
        **🔥 High Priority:** {entry['summary']['high_priority']}  
        **📁 File:** {entry['file']}  
        **🕒 Time:** {entry['timestamp']}
        """)

st.markdown("---")
st.caption("Made with ❤️ by Hrishikesh —  Resume Filter v3.3.2")

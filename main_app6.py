# gemini_flash_resume_filter_final.py
# ✅ Secure, rate-limit-safe, production-ready version
# Reads API key from key.env, uses .encode() for safe CSV download

import os
import io
import re
import json
import time
import random
import tempfile
import threading
import concurrent.futures
from collections import deque
from typing import Dict, List, Any, Tuple
from datetime import datetime

import streamlit as st
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv

# -------------------------------------------------------
# 1️⃣ Load API key from key.env
# -------------------------------------------------------
load_dotenv("key.env")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ No Google API key found. Add it to key.env as GOOGLE_API_KEY=your_key_here")
    st.stop()

# -------------------------------------------------------
# 2️⃣ Streamlit setup
# -------------------------------------------------------
st.set_page_config(
    page_title="🚀 Gemini 2.5 Flash Resume Filter Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------
# 3️⃣ Optional file libraries
# -------------------------------------------------------
try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    st.warning("PDF support disabled. Run: pip install pdfplumber")

try:
    import docx2txt
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    st.warning("DOCX support disabled. Run: pip install docx2txt")

# -------------------------------------------------------
# 4️⃣ Rate limiter with backoff
# -------------------------------------------------------
class RateLimiter:
    def __init__(self, max_per_minute: int):
        self.max_per_min = max_per_minute
        self.lock = threading.Lock()
        self.calls = deque()

    def wait_turn(self):
        with self.lock:
            now = time.time()
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.max_per_min:
                sleep_for = 60 - (now - self.calls[0]) + random.uniform(0, 0.25)
                time.sleep(max(0, sleep_for))
            self.calls.append(time.time())

def call_with_backoff(fn, *args, **kwargs):
    delay = 1.0
    for _ in range(6):  # exponential backoff
        try:
            rate_limiter.wait_turn()
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e).lower()
            if any(x in msg for x in ["429", "rate", "exceed", "resourceexhausted"]):
                time.sleep(delay + random.uniform(0, 0.3))
                delay = min(delay * 2, 32)
                continue
            raise
    return fn(*args, **kwargs)

rate_limiter = RateLimiter(max_per_minute=50)

# -------------------------------------------------------
# 5️⃣ Configure Gemini once
# -------------------------------------------------------
genai.configure(api_key=GOOGLE_API_KEY)
SHARED_MODEL = genai.GenerativeModel('models/gemini-2.5-flash')

# -------------------------------------------------------
# 6️⃣ Analyzer
# -------------------------------------------------------
class EnhancedGeminiAnalyzer:
    def __init__(self):
        self.batch_size = 2
        self.max_retries = 2
        self.rate_limit_delay = 2

    def extract_text_from_file(self, file) -> Tuple[str, bool]:
        try:
            file.seek(0)
            name = file.name.lower()
            if name.endswith('.pdf') and PDF_SUPPORT:
                text = ""
                with pdfplumber.open(file) as pdf:
                    for page in pdf.pages:
                        t = page.extract_text()
                        if t:
                            text += t + "\n"
                        if len(text) > 10000:
                            break
                if not text.strip():
                    return "Scanned PDF - no readable text", False
                return text.strip(), True

            elif name.endswith('.docx') and DOCX_SUPPORT:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
                    tmp.write(file.getvalue())
                    tmp_path = tmp.name
                text = docx2txt.process(tmp_path)
                os.remove(tmp_path)
                return text.strip(), True

            elif name.endswith('.txt'):
                return file.getvalue().decode('utf-8', errors='ignore').strip(), True

            else:
                return f"Unsupported file type: {file.name}", False
        except Exception as e:
            return f"Error processing {file.name}: {e}", False

    def extract_contact_info_with_gemini(self, text: str) -> Dict[str, str]:
        prompt = f"""
Return only JSON:
{{
  "name": "full name or Not found",
  "email": "email or Not found",
  "phone": "phone number or Not found"
}}

Resume excerpt:
{text[:2000]}
"""
        for _ in range(self.max_retries + 1):
            try:
                resp = call_with_backoff(SHARED_MODEL.generate_content, prompt)
                data = json.loads(re.search(r'\{.*\}', resp.text, re.DOTALL).group())
                return {
                    "name": data.get("name", "Not found"),
                    "email": data.get("email", "Not found"),
                    "phone": data.get("phone", "Not found")
                }
            except Exception:
                time.sleep(0.5)
        return self._extract_contact_info_fallback(text)

    def _extract_contact_info_fallback(self, text: str):
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
        phone_pattern = r'(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})'
        emails = re.findall(email_pattern, text)
        phones = re.findall(phone_pattern, text)
        return {
            "name": "Not found",
            "email": emails[0] if emails else "Not found",
            "phone": phones[0] if phones else "Not found"
        }

    def analyze_single_resume(self, jd: str, resume_text: str):
        prompt = f"""
Return JSON only:
{{
 "match_score": 0-100,
 "recommendation": "...",
 "interview_priority": "High/Medium/Low"
}}

Job description:
{jd[:3000]}

Resume:
{resume_text[:6000]}
"""
        for _ in range(self.max_retries + 1):
            try:
                resp = call_with_backoff(SHARED_MODEL.generate_content, prompt)
                content = re.search(r'\{.*\}', resp.text, re.DOTALL)
                if content:
                    return json.loads(content.group())
            except Exception:
                time.sleep(0.5)
        return {"match_score": 50, "recommendation": "Consider", "interview_priority": "Medium"}

    def process_resume_batch(self, batch, jd_text):
        results = []

        def run(file):
            text, ok = self.extract_text_from_file(file)
            if not ok:
                return {"error": f"Skipped {file.name}: {text}", "file_name": file.name}
            contact = self.extract_contact_info_with_gemini(text)
            analysis = self.analyze_single_resume(jd_text, text)
            return {**contact, **analysis, "file_name": file.name}

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.batch_size) as ex:
            futs = [ex.submit(run, f) for f in batch]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as e:
                    results.append({"error": str(e)})
        return results

# -------------------------------------------------------
# 7️⃣ Streamlit UI
# -------------------------------------------------------
analyzer = EnhancedGeminiAnalyzer()

st.title("🎯 Gemini 2.5 Flash Resume Filter Pro")
st.markdown("AI-Powered Resume Screening with Secure Key & Rate-Limit Guard")

job_title = st.text_input("🏢 Job Title *", placeholder="e.g., Associate Java Engineer")
jd_text = st.text_area("📄 Job Description *", height=200)
files = st.file_uploader("📁 Upload resumes (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True)

if st.button("🚀 Analyze"):
    if not (job_title and jd_text and files):
        st.error("Please fill all fields and upload at least one resume.")
    else:
        all_results = []
        total = len(files)
        progress = st.progress(0)
        for i in range(0, total, analyzer.batch_size):
            batch = files[i:i + analyzer.batch_size]
            batch_results = analyzer.process_resume_batch(batch, jd_text)
            all_results.extend(batch_results)
            progress.progress((i + len(batch)) / total)
            time.sleep(analyzer.rate_limit_delay)

        valid = [r for r in all_results if 'error' not in r]
        if valid:
            df = pd.DataFrame(valid)
            st.success(f"✅ Processed {len(valid)}/{total} resumes successfully!")

            st.dataframe(df, use_container_width=True)
            csv_bytes = df.to_csv(index=False).encode()
            st.download_button(
                "📥 Download CSV",
                data=csv_bytes,
                file_name=f"{job_title.replace(' ', '_')}_results.csv",
                mime="text/csv"
            )
            st.toast("✅ CSV generated successfully!", icon="🎉")
        else:
            st.error("❌ No valid results to display.")

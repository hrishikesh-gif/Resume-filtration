# gemini_flash_resume_filter_final.py
import streamlit as st
import pandas as pd
import google.generativeai as genai
import json
import re
import time
import base64
import concurrent.futures
from typing import Dict, List, Any, Tuple
from datetime import datetime
import io
import os
from dotenv import load_dotenv

# Load environment variables from key.env
load_dotenv("key.env")

# Get the API key
api_key = os.getenv("API_KEY")

# 🔑 EMBEDDED API KEY - Replace with your actual key
DEFAULT_API_KEY = api_key  # ⚠️ REPLACE THIS WITH YOUR REAL KEY



# File processing libraries
try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    st.warning("PDF support disabled: pip install pdfplumber")

try:
    import docx2txt
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    st.warning("DOCX support disabled: pip install docx2txt")

# Page configuration
st.set_page_config(
    page_title="🚀 Gemini 2.5 Flash Resume Filter Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----- Analyzer Class -----
class EnhancedGeminiAnalyzer:
    def __init__(self):
        self.model_name = 'models/gemini-2.5-flash'
        self.rate_limit_delay = 1
        self.max_retries = 2
        self.batch_size = 4

    def extract_text_from_file(self, file) -> Tuple[str, bool]:
        try:
            file_type = file.name.lower()
            if file_type.endswith('.pdf') and PDF_SUPPORT:
                with pdfplumber.open(file) as pdf:
                    text = ""
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                        if len(text) > 10000:
                            break
                return text.strip(), True
            elif file_type.endswith('.docx') and DOCX_SUPPORT:
                text = docx2txt.process(file)
                return text.strip(), True
            elif file_type.endswith('.txt'):
                text = file.getvalue().decode('utf-8')
                return text.strip(), True
            else:
                return f"Unsupported file type: {file.name}", False
        except Exception as e:
            return f"Error processing {file.name}: {str(e)}", False

    def extract_contact_info_with_gemini(self, text: str, api_key: str) -> Dict[str, str]:
        """Use Gemini to extract contact info more accurately"""
        for attempt in range(2):
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(self.model_name)
                
                resume_preview = text[:3000]
                
                prompt = f"""
                Extract ONLY the contact information from this resume text.
                Return a JSON object with exactly these three fields:
                
                RESUME EXCERPT:
                {resume_preview}
                
                Return this JSON structure:
                {{
                    "name": "full name or Not found",
                    "email": "email or Not found", 
                    "phone": "phone number or Not found"
                }}
                
                Rules:
                - Return ONLY valid JSON, no other text
                - Name: The person's full name from the resume
                - Email: Any email address found
                - Phone: Any phone number found (prioritize mobile numbers)
                - Use "Not found" for missing fields
                """
                
                response = model.generate_content(prompt)
                
                if response.text:
                    content = response.text.replace('```json', '').replace('```', '').strip()
                    try:
                        contact_info = json.loads(content)
                        if all(key in contact_info for key in ['name', 'email', 'phone']):
                            return contact_info
                    except json.JSONDecodeError:
                        json_match = re.search(r'\{.*\}', content, re.DOTALL)
                        if json_match:
                            contact_info = json.loads(json_match.group())
                            if all(key in contact_info for key in ['name', 'email', 'phone']):
                                return contact_info
                
                if attempt < 1:
                    time.sleep(0.5)
                    continue
                    
            except Exception as e:
                if attempt < 1:
                    time.sleep(0.5)
                    continue
        
        return self._extract_contact_info_fallback(text)

    def _extract_contact_info_fallback(self, text: str) -> Dict[str, str]:
        """Fallback regex extraction if Gemini fails"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        email = emails[0] if emails else "Not found"

        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        phones = re.findall(phone_pattern, text)
        phone = phones[0] if phones else "Not found"

        lines = [line.strip() for line in text.split('\n') if line.strip()]
        name = "Unknown"
        for line in lines[:5]:
            clean_line = re.sub(email_pattern, '', line).strip()
            clean_line = re.sub(phone_pattern, '', clean_line).strip()
            words = clean_line.split()
            if 2 <= len(words) <= 4 and all(len(word) > 1 for word in words):
                name = clean_line
                break

        return {"name": name, "email": email, "phone": phone}

    def analyze_single_resume(self, jd: str, resume_text: str, file_name: str, api_key: str) -> Dict[str, Any]:
        """Analyze a single resume with retry logic"""
        for attempt in range(self.max_retries):
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(self.model_name)

                processed_text = resume_text[:8000]

                enhanced_prompt = f"""
                Analyze this resume against the job description and provide a comprehensive assessment.

                JOB DESCRIPTION:
                {jd}

                RESUME CONTENT:
                {processed_text}

                Provide a detailed JSON analysis with this exact structure:

                {{
                    "match_score": 0-100,
                    "key_skills_matched": ["skill1", "skill2", "skill3"],
                    "missing_skills": ["skill1", "skill2"],
                    "strengths": ["strength1", "strength2", "strength3"],
                    "weaknesses": ["weakness1", "weakness2"],
                    "experience_relevance": "High/Medium/Low",
                    "summary": "2-3 sentence professional assessment focusing on job fit",
                    "recommendation": "Strongly Recommend/Recommend/Consider/Not Recommended",
                    "interview_priority": "High/Medium/Low",
                    "certifications_achievements": ["cert1", "achievement1", "achievement2"]
                }}

                For certifications_achievements:
                - List any certifications, awards, or notable achievements
                - If none found, use ["No certifications or achievements found"]
                - Be specific about what you find

                Return ONLY valid JSON, no other text.
                """

                response = model.generate_content(enhanced_prompt)
                
                if response.text:
                    content = response.text.replace('```json', '').replace('```', '').strip()
                    
                    # Try direct JSON parse first
                    try:
                        analysis = json.loads(content)
                        required_fields = ['match_score', 'recommendation', 'interview_priority']
                        if all(field in analysis for field in required_fields):
                            return analysis
                    except json.JSONDecodeError:
                        # Try to extract JSON from text
                        json_match = re.search(r'\{.*\}', content, re.DOTALL)
                        if json_match:
                            extracted_json = json_match.group()
                            return json.loads(extracted_json)

                if attempt < self.max_retries - 1:
                    time.sleep(self.rate_limit_delay)
                    continue
                    
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.rate_limit_delay)
                    continue
        
        return self._get_fallback_analysis()

    def process_resume_batch(self, batch_files, jd_text, api_key, progress_callback=None):
        """Process a batch of resumes in parallel"""
        results = []
        
        def process_single_file(file):
            resume_text, success = self.extract_text_from_file(file)
            if not success:
                return {"error": f"Skipped {file.name}: {resume_text}", "file_name": file.name}
            
            # Use Gemini for contact extraction
            contact_info = self.extract_contact_info_with_gemini(resume_text, api_key)
            
            # Then use Gemini for main analysis
            analysis_result = self.analyze_single_resume(jd_text, resume_text, file.name, api_key)
            
            result = {
                **contact_info, 
                "file_name": file.name,
                "match_score": analysis_result["match_score"],
                "key_skills": ", ".join(analysis_result["key_skills_matched"][:5]),
                "missing_skills": ", ".join(analysis_result["missing_skills"][:3]),
                "strengths": " | ".join(analysis_result["strengths"][:3]),
                "weaknesses": " | ".join(analysis_result["weaknesses"][:2]),
                "experience_relevance": analysis_result.get("experience_relevance", "Medium"),
                "interview_priority": analysis_result["interview_priority"],
                "recommendation": analysis_result["recommendation"],
                "summary": analysis_result["summary"],
                "certifications_achievements": " | ".join(analysis_result.get("certifications_achievements", ["Unable to determine"])[:3]),
                "analysis_method": "Gemini 2.5 Flash Pro",
                "analysis_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            if progress_callback:
                progress_callback()
                
            return result

        # Process batch in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            future_to_file = {executor.submit(process_single_file, file): file for file in batch_files}
            for future in concurrent.futures.as_completed(future_to_file):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    file = future_to_file[future]
                    results.append({"error": f"Failed to process {file.name}: {str(exc)}", "file_name": file.name})
        
        return results

    def _get_fallback_analysis(self) -> Dict[str, Any]:
        return {
            "match_score": 50,
            "key_skills_matched": ["Analysis limited - manual review recommended"],
            "missing_skills": ["Unable to determine"],
            "strengths": ["Using Gemini 2.5 Flash for analysis"],
            "weaknesses": ["Complete analysis unavailable"],
            "experience_relevance": "Medium",
            "summary": "Automated analysis encountered limitations. Manual review recommended.",
            "recommendation": "Consider",
            "interview_priority": "Medium",
            "certifications_achievements": ["Unable to determine"]
        }

# ----- Results Manager -----
class ResultsManager:
    @staticmethod
    def create_detailed_dataframe(results: List[Dict]) -> pd.DataFrame:
        valid_results = [r for r in results if 'error' not in r]
        if not valid_results:
            return pd.DataFrame()
            
        df = pd.DataFrame(valid_results)
        required_cols = ['name', 'email', 'match_score', 'recommendation', 'interview_priority']
        for col in required_cols:
            if col not in df.columns:
                df[col] = "Not available"
        df = df.sort_values(['match_score', 'interview_priority'], ascending=[False, True])
        return df

    @staticmethod
    def get_csv_download_link(df: pd.DataFrame, filename: str) -> str:
        # Create a copy to avoid modifying original dataframe
        export_df = df.copy()
        
        # Force all columns to string to prevent auto-formatting
        for col in export_df.columns:
            export_df[col] = export_df[col].astype(str)
        
        # Fix phone numbers - add tab character to force text format
        if 'phone' in export_df.columns:
            export_df['phone'] = export_df['phone'].apply(
                lambda x: "\t" + x if x not in ["Not found", "nan", "None"] else x
            )
        
        # Export with all fields quoted to preserve special characters
        csv = export_df.to_csv(index=False, quoting=1)
        b64 = base64.b64encode(csv.encode()).decode()
        return f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 Download CSV Report</a>'

    @staticmethod
    def clean_filename(job_title: str) -> str:
        """Clean job title for use in filename"""
        cleaned = re.sub(r'[\\/*?:"<>|]', "", job_title)
        cleaned = cleaned.replace(" ", "_")[:50]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        return f"{cleaned}_{timestamp}.csv"

# ----- History Manager -----
class HistoryManager:
    def __init__(self):
        self.max_sessions = 5
        self.history_file = "analysis_history.json"
        self.load_sessions()
    
    def load_sessions(self):
        """Load sessions from file"""
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, 'r') as f:
                    loaded_sessions = json.load(f)
                    migrated_sessions = []
                    for session in loaded_sessions:
                        migrated_session = self.migrate_session_data(session)
                        migrated_sessions.append(migrated_session)
                    st.session_state.analysis_history = migrated_sessions
            else:
                st.session_state.analysis_history = []
        except:
            st.session_state.analysis_history = []
    
    def migrate_session_data(self, session):
        """Migrate old session data to new format"""
        migrated = session.copy()
        
        # Add missing fields with default values
        if 'resume_count' not in migrated:
            migrated['resume_count'] = len(migrated.get('results', []))
        if 'results_count' not in migrated:
            valid_results = [r for r in migrated.get('results', []) if 'error' not in r]
            migrated['results_count'] = len(valid_results)
        if 'average_score' not in migrated:
            valid_results = [r for r in migrated.get('results', []) if 'error' not in r and 'match_score' in r]
            if valid_results:
                migrated['average_score'] = sum(r['match_score'] for r in valid_results) / len(valid_results)
            else:
                migrated['average_score'] = 0.0
        if 'jd_preview' not in migrated:
            migrated['jd_preview'] = "No preview available"
            
        return migrated
    
    def save_sessions(self):
        """Save sessions to file"""
        try:
            if 'analysis_history' in st.session_state:
                with open(self.history_file, 'w') as f:
                    json.dump(st.session_state.analysis_history, f)
        except Exception as e:
            st.warning(f"Could not save history: {e}")
    
    def add_session(self, job_title: str, jd_text: str, results: List[Dict], resume_count: int):
        """Add a new session to history"""
        if 'analysis_history' not in st.session_state:
            st.session_state.analysis_history = []
        
        valid_results = [r for r in results if 'error' not in r]
        
        session_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'job_title': job_title,
            'jd_preview': jd_text[:100] + "..." if len(jd_text) > 100 else jd_text,
            'resume_count': resume_count,
            'results_count': len(valid_results),
            'average_score': self._calculate_average_score(results),
            'results': results
        }
        
        st.session_state.analysis_history.insert(0, session_data)
        st.session_state.analysis_history = st.session_state.analysis_history[:self.max_sessions]
        self.save_sessions()
    
    def _calculate_average_score(self, results: List[Dict]) -> float:
        valid_results = [r for r in results if 'error' not in r and 'match_score' in r]
        if not valid_results:
            return 0.0
        return sum(r['match_score'] for r in valid_results) / len(valid_results)
    
    def get_sessions(self) -> List[Dict]:
        return st.session_state.get('analysis_history', [])
    
    def clear_history(self):
        st.session_state.analysis_history = []
        try:
            if os.path.exists(self.history_file):
                os.remove(self.history_file)
        except:
            pass

# ----- Functions -----
analyzer = EnhancedGeminiAnalyzer()
results_manager = ResultsManager()
history_manager = HistoryManager()

def setup_sidebar():
    with st.sidebar:
        st.header("🚀 Powered by Gemini 2.5 Flash")
        col1, col2 = st.columns([1, 3])
        with col1: st.success("⚡")
        with col2: st.write("**models/gemini-2.5-flash**")
        
        st.markdown("""
        **Enhanced Features:**
        ✅ **4x Parallel Processing**  
        ✅ **Gemini Contact Extraction**  
        ✅ **Certifications & Achievements**  
        ✅ **Session History (Last 5)**  
        ✅ **Professional CSV Export**  
        """)
        
        st.info("🔑 API Key: **Pre-configured**")
        st.success("✅ API Key Ready!")
        
        processing_delay = st.slider("⏱️ Delay between batches (seconds):", 1, 3, 1)
        analyzer.rate_limit_delay = processing_delay
        
        st.info(f"⚡ Processing: **{analyzer.batch_size} resumes simultaneously**")
        st.info(f"🛡️ Safe limit: **Well under 60 RPM API limit**")
        
        # History Section
        st.header("📚 Session History")
        sessions = history_manager.get_sessions()
        if sessions:
            for i, session in enumerate(sessions):
                with st.expander(f"📅 {session.get('timestamp', 'Unknown date')}", expanded=i==0):
                    st.write(f"**Job:** {session.get('job_title', 'N/A')}")
                    st.write(f"**Resumes:** {session.get('resume_count', 'N/A')} analyzed")
                    st.write(f"**Success:** {session.get('results_count', 'N/A')} results")
                    st.write(f"**Avg Score:** {session.get('average_score', 0):.1f}%")
                    st.write(f"**JD Preview:** {session.get('jd_preview', 'N/A')}")
                    
                    if st.button(f"View Details #{i+1}", key=f"view_{i}"):
                        st.session_state.current_results = session.get('results', [])
                        st.session_state.current_job_title = session.get('job_title', 'Previous Analysis')
                        st.rerun()
            
            if st.button("🗑️ Clear History"):
                history_manager.clear_history()
                st.rerun()
        else:
            st.info("No session history yet. Analyses will be stored here.")
        
        return DEFAULT_API_KEY

def display_job_opening_input():
    st.header("📋 Job Opening Details")
    
    job_title = st.text_input(
        "🏢 Job Opening Title *", 
        placeholder="e.g., Senior Python Developer Backend",
        help="This will be used to name the exported CSV file"
    )
    
    st.header("📄 Job Description")
    jd_text = st.text_area(
        "Paste the full job description: *", 
        height=200,
        placeholder="Paste the complete job description here..."
    )
    
    return job_title, jd_text

def display_resume_upload():
    st.header("📁 Upload Resumes")
    supported_types = []
    if PDF_SUPPORT: supported_types.append('pdf')
    if DOCX_SUPPORT: supported_types.append('docx')
    supported_types.append('txt')
    uploaded_files = st.file_uploader(
        f"Select resume files ({', '.join(supported_types).upper()}):", 
        type=supported_types, 
        accept_multiple_files=True
    )
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) selected")
    return uploaded_files

def display_analysis_results(results: List[Dict], successful: int, total: int, job_title: str):
    df = results_manager.create_detailed_dataframe(results)
    
    if df.empty:
        st.error("❌ No valid results to display")
        return
        
    st.session_state.processed_results = df
    st.success(f"✅ Successfully analyzed {successful}/{total} resumes!")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Average Match Score", f"{df['match_score'].mean():.1f}%")
    with col2: st.metric("High Priority", len(df[df['interview_priority'] == 'High']))
    with col3: st.metric("Recommended", len(df[df['recommendation'].str.contains('Recommend')]))
    with col4: st.metric("Success Rate", f"{(successful/total)*100:.1f}%")
    
    st.subheader("🎯 Candidate Rankings")
    display_columns = ['name', 'email', 'match_score', 'recommendation', 'interview_priority', 'key_skills']
    display_df = df[display_columns].copy()
    
    def color_priority(val):
        if val == 'High': return 'color: green; font-weight: bold'
        elif val == 'Medium': return 'color: orange'
        else: return 'color: red'
    
    styled_df = display_df.style.applymap(color_priority, subset=['interview_priority']).format({'match_score': '{:.1f}%'})
    print(type(display_df))

    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.subheader("📋 Detailed Candidate Analysis")
    valid_results = [r for r in results if 'error' not in r]
    for i, result in enumerate(valid_results):
        with st.expander(f"👤 {result['name']} - {result['match_score']}% - {result['recommendation']}", expanded=i==0):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**📧 Email:** {result['email']}")
                st.write(f"**📞 Phone:** {result.get('phone','Not found')}")
                st.write(f"**📁 File:** {result['file_name']}")
                st.write(f"**🎯 Priority:** {result['interview_priority']}")
                st.write(f"**💼 Experience Relevance:** {result['experience_relevance']}")
            with col2:
                st.write(f"**✅ Key Skills:** {result['key_skills']}")
                st.write(f"**❌ Missing Skills:** {result['missing_skills']}")
                st.write(f"**🌟 Strengths:** {result['strengths']}")
                st.write(f"**📉 Weaknesses:** {result['weaknesses']}")
            st.write(f"**📝 Summary:** {result['summary']}")
            if result.get('certifications_achievements'):
                st.write(f"**🏆 Certifications & Achievements:** {result['certifications_achievements']}")

    st.subheader("💾 Export Results")
    if job_title.strip():
        csv_filename = results_manager.clean_filename(job_title)
    else:
        csv_filename = f"resume_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    
    csv_link = results_manager.get_csv_download_link(df, csv_filename)
    st.markdown(csv_link, unsafe_allow_html=True)
    st.caption("📝 Phone numbers preserved exactly as shown above")

def process_resumes_parallel(jd_text: str, uploaded_files: List, api_key: str, job_title: str):
    st.header("📊 Analysis Results")
    
    total_files = len(uploaded_files)
    successful_analysis = 0
    all_results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    batch_size = analyzer.batch_size
    batches = [uploaded_files[i:i + batch_size] for i in range(0, len(uploaded_files), batch_size)]
    
    st.info(f"⚡ Processing {len(batches)} batches with {batch_size} resumes simultaneously")
    
    for batch_num, batch_files in enumerate(batches):
        status_text.text(f"🔍 Processing batch {batch_num + 1}/{len(batches)} ({len(batch_files)} resumes)")
        
        batch_results = analyzer.process_resume_batch(batch_files, jd_text, api_key)
        
        successful_batch = len([r for r in batch_results if 'error' not in r])
        successful_analysis += successful_batch
        all_results.extend(batch_results)
        
        progress = (batch_num + 1) / len(batches)
        progress_bar.progress(progress)
        
        st.info(f"✅ Batch {batch_num + 1} complete: {successful_batch}/{len(batch_files)} successful")
        
        if batch_num < len(batches) - 1:
            time.sleep(analyzer.rate_limit_delay)
    
    progress_bar.empty()
    status_text.empty()
    
    if all_results:
        history_manager.add_session(job_title, jd_text, all_results, total_files)
        display_analysis_results(all_results, successful_analysis, total_files, job_title)
        
        # Next Analysis Options
        st.markdown("---")
        st.header("🎯 What's Next?")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🆕 Analyze for Different Job", use_container_width=True):
                keys_to_keep = ['analysis_history']
                for key in list(st.session_state.keys()):
                    if key not in keys_to_keep:
                        del st.session_state[key]
                st.rerun()
        
        with col2:
            if st.button("📝 Add More Resumes to Current Job", use_container_width=True):
                if 'uploaded_files' in st.session_state:
                    del st.session_state.uploaded_files
                st.rerun()
    else:
        st.error("❌ No resumes could be processed successfully")

# ----- Main -----
def main():
    st.title("🎯 Gemini 2.5 Flash Resume Filter Pro")
    st.markdown("### Enhanced AI-Powered Resume Screening with Gemini Contact Extraction")
    
    api_key = setup_sidebar()
    
    # Check if viewing history results
    if 'current_results' in st.session_state and 'current_job_title' in st.session_state:
        st.header("📚 Viewing Historical Results")
        st.info(f"Viewing analysis from history - {st.session_state.current_job_title}")
        display_analysis_results(
            st.session_state.current_results, 
            len([r for r in st.session_state.current_results if 'error' not in r]),
            len(st.session_state.current_results),
            st.session_state.current_job_title
        )
        if st.button("← Back to New Analysis"):
            del st.session_state.current_results
            del st.session_state.current_job_title
            st.rerun()
        return
    
    # Job opening details
    job_title, jd_text = display_job_opening_input()
    
    # Resume upload
    uploaded_files = display_resume_upload()
    
    # Analysis button
    if st.button("🚀 Analyze Resumes with Gemini Flash", type="primary"):
        if not job_title.strip():
            st.error("❌ Please enter a Job Opening Title")
            return
        if not jd_text.strip(): 
            st.error("❌ Please enter a job description")
            return
        if not uploaded_files: 
            st.error("❌ Please upload at least one resume")
            return
            
        with st.spinner("🚀 Starting parallel analysis with Gemini contact extraction..."):
            process_resumes_parallel(jd_text, uploaded_files, api_key, job_title)

if __name__ == "__main__":
    main()
    
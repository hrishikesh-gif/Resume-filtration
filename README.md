# 🚀  Resume Filter 

An **AI-powered resume filtration and shortlisting tool** built with **Streamlit** and **Google Gemini 2.5 Flash**.
It automates resume screening for HR teams by matching resumes against job descriptions, generating match scores, interview priorities, and downloadable CSV reports.

> ✅ **Stable Version:** `main_app6.py`

---

## 📌 Project Overview

Manual resume screening is time-consuming, inconsistent, and error-prone.
This tool replaces manual review with an **AI-driven, rate-limit-safe, and scalable solution** that processes resumes in batches and delivers structured hiring insights within minutes.

---

## ✨ Features

* AI-based resume analysis using **Gemini 2.5 Flash**
* Supports **PDF, DOCX, and TXT** resumes
* Job-description-based matching
* Match score generation (0–100)
* Interview priority classification (High / Medium / Low)
* Candidate contact information extraction
* Batch processing with concurrency
* Rate-limit handling with exponential backoff
* Secure API key loading via `.env`
* Downloadable CSV results
* Simple and responsive Streamlit UI

---

## 🧠 Tech Stack

* **Language:** Python
* **Frontend:** Streamlit
* **AI Engine:** Google Gemini 2.5 Flash
* **Libraries:**

  * `google-generativeai`
  * `pandas`
  * `streamlit`
  * `pdfplumber`
  * `docx2txt`
  * `python-dotenv`
* **Concurrency:** ThreadPoolExecutor

---

## 📂 Updated Project Structure

```text
├── .gitignore
├── analysis_history.json        # Stores recent analysis/session history
├── key.env                      # API key (excluded from Git)
├── main_app.py                  # Initial version
├── main_app2.py                 # Version 2
├── main_app3.py                 # Version 3
├── main_app4.py                 # Version 4
├── main_app5.py                 # Version 5
├── main_app6.py                 # ✅ Stable production version
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
└── Resume Filter project_report.docx
```

---

## ⚙️ Installation (Step-by-Step)

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/gemini-resume-filter.git
cd gemini-resume-filter
```

### 2️⃣ Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Add Gemini API Key

Create a file named **`key.env`** in the root directory:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## ▶️ Running the Application

Run the **stable Version 6**:

```bash
streamlit run main_app6.py
```

The Streamlit dashboard will open automatically in your browser.

---

## 📘 Usage Instructions

1. Enter the **Job Title**
2. Paste the **Job Description**
3. Upload resumes (PDF / DOCX / TXT)
4. Click **Analyze**
5. View match scores and recommendations
6. Download the **CSV report**

📥 Example output:

```text
Associate_Java_Engineer_results.csv
```

---

## 📊 Output Fields

Each analyzed resume includes:

* Candidate Name
* Email
* Phone Number
* Match Score
* Recommendation
* Interview Priority
* Resume File Name

---

## ⚡ Performance Impact

| Process          | Time                       |
| ---------------- | -------------------------- |
| Manual screening | ~5 minutes per resume      |
| Automated tool   | ~20 resumes in 3–4 minutes |

✔️ **Major reduction in HR workload**

---

## 🔐 Security & Privacy

* API key securely stored in `.env`
* No credentials hardcoded
* Files processed only during runtime
* Built-in rate limiting and retry logic

---

## ⚠️ Limitations

* Resume quality affects AI accuracy
* Scanned PDFs without readable text may be skipped
* Heavy usage may require higher Gemini API limits

---

## 🤝 Contributing (Optional)

Contributions are welcome:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a pull request

---

## 📄 License

This project is intended for **internal organizational use**.
Third-party libraries are governed by their respective licenses.

---

## 👤 Author & Acknowledgements

**Hrishikesh Tayade**

* Design
* Development
* Testing

**HR Team**

* Requirements
* Validation & feedback

---

## 📚 References

* Gemini API Documentation
* Streamlit Documentation
* Pandas Documentation

---



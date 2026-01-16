# 🔍 Agentic Data Quality Manager

An intelligent, agentic data quality management system powered by **LangGraph** and **Streamlit**. This system not only detects data quality issues but also intelligently corrects them using an agent-based workflow.

## ✨ Features

### Data Quality Checks
- ✅ **Null and Missing Value Detection**: Identifies missing, null, and empty values
- ✅ **Schema Validation**: Validates data types and schema compliance
- ✅ **Date Format Validation**: Detects inconsistent date formats
- ✅ **Email Format Validation**: Validates email address formats
- ✅ **Phone Number Validation**: Checks phone number formats
- ✅ **City/Country Mapping Verification**: Detects mismatched city-country pairs

### Data Corrections
- 🔧 **Semantic Data Correction**: Fixes typos and standardizes company names, etc.
- 🔧 **Phone Number Standardization**: Converts phone numbers to E.164 format
- 🔧 **Email Format Correction**: Fixes common email format issues (e.g., "at" → "@")
- 🔧 **City/Country Mapping Correction**: Corrects mismatched city-country pairs
- 🔧 **Date Format Standardization**: Standardizes dates to YYYY-MM-DD format
- 🔧 **Height Measurement Standardization**: Converts height measurements to consistent units (cm)

### Agentic Workflow
- 🤖 **LangGraph-Powered Agent**: Orchestrates the entire data quality workflow
- 🤖 **Intelligent Analysis**: Uses LLM (optional) to analyze and prioritize issues
- 🤖 **Automated Correction Planning**: Creates correction plans based on detected issues
- 🤖 **Verification**: Re-checks data after corrections to verify improvements

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd hackathon_dataQuality
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. **Start the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** to the URL shown in the terminal (typically `http://localhost:8501`)

3. **Upload a CSV file** using the sidebar, or click "Load Sample Data" to use the included `dirty.csv` file

4. **Run quality checks** and **apply corrections** using the tabs in the interface

### Optional: Enable LLM Features

For enhanced analysis and correction planning, you can optionally provide an OpenAI API key:

1. Get an API key from [OpenAI](https://platform.openai.com/api-keys)
2. Enter it in the sidebar when running the app
3. The agent will use LLM-powered analysis for better insights

**Note**: The system works perfectly fine without an API key using rule-based corrections.

## 📁 Project Structure

```
hackathon_dataQuality/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── dirty.csv                   # Sample data file
├── .gitignore                  # Git ignore rules
├── data_quality/               # Data quality modules
│   ├── __init__.py
│   ├── checkers.py            # Data quality checkers
│   └── correctors.py          # Data correction functions
└── agent/                      # LangGraph agent
    ├── __init__.py
    └── data_quality_agent.py   # Agent workflow
```

## 🎯 Usage Guide

### Step 1: Upload Data
- Use the sidebar to upload a CSV file
- Or click "Load Sample Data" to use the example file

### Step 2: Review Overview
- Check the "Overview" tab to see basic statistics
- Review column information and data preview

### Step 3: Run Quality Checks
- Navigate to the "Quality Check" tab
- Click "Run Quality Checks" to analyze your data
- Review the detailed results for each check type

### Step 4: Apply Corrections
- Go to the "Corrections" tab
- Click "Run Agentic Correction" to start the automated correction process
- The agent will:
  1. Analyze all detected issues
  2. Create a correction plan
  3. Apply corrections
  4. Verify the results

### Step 5: Review Results
- Check the "Results" tab to see before/after comparison
- Download the corrected CSV file

## 🔧 Configuration

### Correction Strategies

The system supports various correction strategies that can be configured:

- **Null Handling**: Drop, forward fill, backward fill, or fill with empty strings
- **Date Formats**: Automatic detection and standardization
- **Phone Numbers**: E.164 format standardization
- **Email**: Pattern-based correction
- **City/Country**: Mapping-based correction
- **Semantic Data**: Dictionary-based corrections

### Customization

You can extend the system by:

1. **Adding custom checkers** in `data_quality/checkers.py`
2. **Adding custom correctors** in `data_quality/correctors.py`
3. **Modifying the agent workflow** in `agent/data_quality_agent.py`

## 📊 Example Data Issues Handled

The included `dirty.csv` file contains various data quality issues:

- Missing names and values
- Inconsistent date formats ("May 1st, 1985", "1980-05-20")
- Height in different units (cm, ft/in)
- Email format issues ("john.doe at netflix dot com")
- City/Country mismatches (Paris, Japan)
- Company name typos ("Amazn" → "Amazon")
- Schema inconsistencies

## 🛠️ Dependencies

- **streamlit**: Web UI framework
- **langgraph**: Agent workflow orchestration
- **langchain**: LLM integration
- **pandas**: Data manipulation
- **phonenumbers**: Phone number parsing and formatting
- **pycountry**: Country data
- **python-dateutil**: Date parsing

See `requirements.txt` for complete list with versions.

## 🤝 Contributing

This is a hackathon project. Feel free to:
- Report issues
- Suggest improvements
- Submit pull requests

## 📝 License

This project is provided as-is for hackathon purposes.

## 🙏 Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph)
- UI powered by [Streamlit](https://streamlit.io/)
- LLM integration via [LangChain](https://www.langchain.com/)

## 📧 Support

For questions or issues, please check the code comments or create an issue in the repository.

---

**Happy Data Cleaning! 🧹✨**

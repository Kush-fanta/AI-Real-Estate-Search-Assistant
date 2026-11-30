# AI Real Estate Search Assistant

This project is an intelligent, conversational AI chatbot designed to help users find real estate properties using natural language queries instead of traditional filters. The application is built with Streamlit and powered by Baidu's ERNIE model (via OpenRouter), orchestrated through a LangGraph workflow.

## Features

* **Conversational Interface:** A simple, ChatGPT-like UI for intuitive user interaction.
* **Natural Language Understanding:** Parses complex queries like "3BHK ready-to-move in Pune under 1.2 crore" into structured search filters.
* **Intelligent Fallback Search:** If an exact match isn't found, the system automatically relaxes less critical filters (e.g., furnishing, possession status) to provide the next-best results.
* **Dynamic AI Summaries:** Generates concise, helpful summaries of the search results, grounded strictly in the provided data to prevent hallucinations.
* **Secure API Key Management:** Reads the OpenRouter API key from Streamlit secrets / environment variables, or lets users enter their own key via a secure sidebar input for the session.

---

## Tech Stack

* **Frontend:** Streamlit
* **Backend & Orchestration:** LangGraph
* **Language Model (LLM):** `baidu/ernie-5.5-flash-preview:free` via [OpenRouter](https://openrouter.ai) (OpenAI-compatible API through `langchain-openai`); override with `OPENROUTER_MODEL`
* **Core Libraries:** LangChain (`langchain-core`, `langchain-openai`), Pydantic, Pandas
* **Language:** Python

---

## The Approach

The AI Real Estate Search Assistant is divided into two main parts: a one-time offline data preparation stage and the live chatbot application.

### 1. Data Preparation

The foundation of the chatbot is a clean, unified dataset. The initial data was spread across four relational CSV files.

1.  **Merging:** The four raw CSVs were merged into a single master Pandas DataFrame, bringing all details for each property variant into a single row.
2.  **Cleaning & Feature Engineering:**
    * Relevant columns were selected, and others were dropped.
    * Columns were renamed for clarity (e.g., `type` to `BHK`).
    * New, clean columns were created (`BHK_Numeric`, `PossessionStatus`) to make filtering precise.
    * A key decision was made to keep the `fullAddress` column intact and delegate location-based searching (City, Locality) to the LLM and Pandas' string matching, simplifying the data pipeline.
3.  **Final Output:** This process results in a single `cleaned_properties_simplified.csv` file, which acts as the sole source of truth for the live application, making it fast and efficient.

### 2. Live Chatbot Application (LangGraph Workflow)

The chatbot's logic is orchestrated by LangGraph, which manages the flow of information through a series of nodes.

1.  **Node 1: Extract Features**
    * The user's query is sent to the LLM with a carefully engineered prompt.
    * This prompt instructs the LLM to act as an expert filter extraction system, converting the natural language query into a structured **JSON object** (requested as structured output against a Pydantic schema, with a fallback that parses JSON from the plain-text reply, including ```json fenced blocks).

2.  **Node 2: Retrieve Properties**
    * This node acts as the core search engine, receiving the JSON filters.
    * **Strict Search:** It first attempts to find properties that match all extracted filters exactly.
    * **Intelligent Fallback:** If the strict search yields no results, it begins a progressive relaxation process, removing the least important filters one by one (e.g., `Balconies`, `Furnishing`) and re-running the search until results are found.

3.  **Node 3: Generate Summary**
    * The final list of properties (and any notes about relaxed filters) is passed to the LLM.
    * A second, distinct prompt instructs it to generate a short, conversational summary based *only* on the provided data, preventing the AI from inventing information.

---

##  Setup and Installation

Follow these steps to run the project locally.

### 1. Prerequisites

* Python 3.11+
* An OpenRouter API key (https://openrouter.ai/keys).

### 2. Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Kush-fanta/AI-Real-Estate-Search-Assistant.git
    cd AI-Real-Estate-Search-Assistant
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    The repository's `requirements.txt` contains:
    ```
    streamlit>=1.40,<2
    pandas>=2.2,<4
    langgraph>=1.2,<2
    langchain-core>=1.0,<2
    langchain-openai>=1.8,<2
    python-dotenv>=1.0,<2
    ```
    Then, install the packages:
    ```bash
    pip install -r requirements.txt
    ```

### 3. Secrets

The app reads these keys, first from Streamlit secrets and then from environment variables (a local `.env` file is loaded too):

| Key | Required | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes (or enter it in the sidebar) | OpenRouter API key |
| `OPENROUTER_MODEL` | No | OpenRouter model ID; defaults to `baidu/ernie-5.5-flash-preview:free` |

* **Locally:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your key (or copy `.env.example` to `.env`). Both files are git-ignored.
* **Streamlit Community Cloud:** open your app's **App settings → Secrets** and paste the same `KEY = "value"` lines.

### 4. Running the Application

1.  **Run the Streamlit app from your terminal:**
    ```bash
    streamlit run main.py
    ```

2.  **Use the Chatbot:**
    * Your browser will open the application.
    * If `OPENROUTER_API_KEY` is not configured as a secret, enter your OpenRouter API key in the sidebar on the left.
    * Start chatting! Try queries like:
        * `3BHK ready-to-move in Pune under 1.2 crore`
        * `Furnished apartment in Mumbai with 2 bathrooms under 80 lakhs`
        * `Spacious 2BHK with a lift`
### Try the application now - https://ai-real-estate-search-assistant-l5iqcnauvuu4grfxkwthmf.streamlit.app/

# AI Real Estate Search Assistant

This project is an intelligent, conversational AI chatbot designed to help users find real estate properties using natural language queries instead of traditional filters. The application is built with Streamlit and powered by Google's Gemini model, orchestrated through a LangGraph workflow.

## ✨ Features

* **Conversational Interface:** A simple, ChatGPT-like UI for intuitive user interaction.
* **Natural Language Understanding:** Parses complex queries like "3BHK ready-to-move in Pune under 1.2 crore" into structured search filters.
* **Intelligent Fallback Search:** If an exact match isn't found, the system automatically relaxes less critical filters (e.g., furnishing, possession status) to provide the next-best results.
* **Dynamic AI Summaries:** Generates concise, helpful summaries of the search results, grounded strictly in the provided data to prevent hallucinations.
* **Secure API Key Management:** Allows users to input their own Google API key via a secure sidebar input for the session.

---

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **Backend & Orchestration:** LangGraph
* **Language Model (LLM):** Google Gemini Pro / Gemini 2.5 Flash
* **Core Libraries:** LangChain, Pandas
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
3.  **Final Output:** This process results in a single `cleaned_properties.csv` file, which acts as the sole source of truth for the live application, making it fast and efficient.

### 2. Live Chatbot Application (LangGraph Workflow)

The chatbot's logic is orchestrated by LangGraph, which manages the flow of information through a series of nodes.

1.  **Node 1: Extract Features**
    * The user's query is sent to the Gemini LLM with a carefully engineered prompt.
    * This prompt instructs the LLM to act as an expert filter extraction system, converting the natural language query into a structured **JSON object**.

2.  **Node 2: Retrieve Properties**
    * This node acts as the core search engine, receiving the JSON filters.
    * **Strict Search:** It first attempts to find properties that match all extracted filters exactly.
    * **Intelligent Fallback:** If the strict search yields no results, it begins a progressive relaxation process, removing the least important filters one by one (e.g., `Balconies`, `Furnishing`) and re-running the search until results are found.

3.  **Node 3: Generate Summary**
    * The final list of properties (and any notes about relaxed filters) is passed to the Gemini LLM.
    * A second, distinct prompt instructs it to generate a short, conversational summary based *only* on the provided data, preventing the AI from inventing information.

---

##  Setup and Installation

Follow these steps to run the project locally.

### 1. Prerequisites

* Python 3.9+
* An active Google API Key from Google AI Studio.

### 2. Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    Create a `requirements.txt` file with the following content:
    ```
    streamlit
    pandas
    langchain-google-genai
    langgraph
    ```
    Then, install the packages:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Prepare the Data:**
    * Place your four original CSV files (e.g., `project.csv`) in the project directory.
    * Run the data preparation script (e.g., `prepare_data.py`) to generate the `cleaned_properties.csv` file.
    * Ensure the final `cleaned_properties.csv` is in the root directory.

### 3. Running the Application

1.  **Run the Streamlit app from your terminal:**
    ```bash
    streamlit run app.py
    ```

2.  **Use the Chatbot:**
    * Your browser will open the application.
    * Enter your Google API Key in the sidebar on the left.
    * Start chatting! Try queries like:
        * `3BHK ready-to-move in Pune under 1.2 crore`
        * `Furnished apartment in Mumbai with 2 bathrooms under 80 lakhs`
        * `Spacious 2BHK with a lift`

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing import List, Literal, Optional, TypedDict, Dict, Any, Union
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
import pandas as pd
import json
import os
import re
import traceback

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "baidu/ernie-5.5-flash-preview:free"


def get_secret(name):
    """Read a setting from Streamlit secrets, falling back to environment variables / .env."""
    try:
        value = st.secrets.get(name)
    except Exception:  # st.secrets raises when no secrets.toml exists
        value = None
    return value or os.getenv(name)


def describe_api_error(exc: Exception, _depth: int = 0) -> str | None:
    """Plain-language message for common OpenRouter/API failures, or None if it's something else.

    Also checks the wrapped cause (__cause__ / __context__), since LangGraph or the agent may
    re-raise the original API error inside another exception.
    """
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    name = " ".join(cls.__name__ for cls in type(exc).__mro__)  # class name plus base classes
    if status == 429 or "RateLimit" in name:
        return ("The AI service is busy right now: the shared free quota has been used up. "
                "Please try again in a few minutes, or paste your own OpenRouter API key in the sidebar.")
    if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return "The OpenRouter API key was rejected. Check the key in the sidebar or the app's secrets."
    if status == 402 or "InsufficientCredits" in name:
        return "The OpenRouter account is out of credits for this model. Try again later or use your own key."
    if status in (502, 503) or "APIConnection" in name or "APITimeout" in name or "InternalServer" in name:
        return "The AI service didn't respond. Please try again in a moment."
    inner = exc.__cause__ or exc.__context__
    if _depth < 2 and inner is not None and inner is not exc:
        return describe_api_error(inner, _depth + 1)
    return None


def show_api_error(exc: Exception) -> None:
    """Show a failed AI request in the page instead of Streamlit's uncaught-exception box."""
    message = describe_api_error(exc)
    if message:
        print(f"AI request failed: {exc!r}")
        st.warning(message)
    else:
        traceback.print_exception(exc)
        st.error("Sorry, something went wrong while answering. Please try again.")
        with st.expander("Technical details"):
            st.code("".join(traceback.format_exception(exc)), language=None)


def strip_think(text):
    """Remove any <think>...</think> reasoning block a reasoning model may put in its reply."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_json_filters(text):
    """Parse a JSON object from an LLM reply, tolerating think blocks, ```json fences and extra prose."""
    content = strip_think(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced.group(1)
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        content = content[start:end + 1]
    filters = json.loads(content.strip())
    if not isinstance(filters, dict):
        raise ValueError("Expected a JSON object")
    return filters


class Range(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None


class PropertyFilters(BaseModel):
    """Search filters extracted from the user's query. Leave a field null unless the query mentions it."""
    City: Optional[str] = None
    BHK_Numeric: Optional[Union[int, List[int]]] = None
    Price: Optional[Range] = Field(None, description="Price range in rupees")
    PossessionStatus: Optional[Literal["Ready-to-move", "Under Construction"]] = None
    Bathrooms: Optional[int] = Field(None, description="Minimum bathrooms")
    Balconies: Optional[int] = Field(None, description="Minimum balconies")
    Furnishing: Optional[Literal["Furnished", "Semi-Furnished", "Unfurnished"]] = None
    Lift: Optional[bool] = Field(None, description="True if a lift is required")
    CarpetArea: Optional[Range] = Field(None, description="Carpet area range in sq.ft")
    Pincode: Optional[Union[str, List[str]]] = None


LLM_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL

st.set_page_config(page_title="Real Estate AI Search", page_icon="🏡")
st.title("🏡 AI Property Search Assistant")
with st.sidebar:
    st.header("Configuration")
    # The app's own key (Streamlit secrets / env) is used by default.
    # Visitors may optionally paste their own key, which then takes priority.
    default_api_key = get_secret("OPENROUTER_API_KEY")
    user_api_key = st.text_input(
        "OpenRouter API Key (optional)" if default_api_key else "OpenRouter API Key",
        type="password",
        help="Optional: use your own key from https://openrouter.ai/keys. "
             "Leave empty to use the app's built-in key." if default_api_key
             else "Get your key from https://openrouter.ai/keys.",
    ).strip()
    openrouter_api_key = user_api_key or default_api_key
    if user_api_key:
        st.caption("Using your OpenRouter API key.")
    elif default_api_key:
        st.caption("Using the app's built-in OpenRouter key.")


if openrouter_api_key:
    model = ChatOpenAI(model=LLM_MODEL, api_key=openrouter_api_key, base_url=OPENROUTER_BASE_URL, temperature=0.2)
    
    class MessageState(TypedDict):
        user_query: str
        extracted_filters: Optional[Dict[str, Any]]
        search_results: Optional[List[Dict[str, Any]]]
        final_summary: Optional[str]
        note: Optional[str]
        relaxed_filters: Optional[List[str]]
    
    @st.cache_data
    def load_data():
        return pd.read_csv("cleaned_properties_simplified.csv")
    
    property_df = load_data()
    
    
    def extract_features_from_user_query(state: MessageState) -> MessageState:
        """Extract structured filters from user query using LLM"""
        print("---NODE: EXTRACT FEATURES---")
        
        template_string = """
    You are an expert real estate filter extraction system. Extract search filters from the user's query and return them as a JSON object.
    
    Available filters and their formats:
    - City: string (e.g., "Pune", "Mumbai")
    - BHK_Numeric: integer or list of integers (e.g., 2, 3, [2,3])
    - Price: object with "min" and/or "max" in rupees (e.g., {{"max": 12000000}})
    - PossessionStatus: "Ready-to-move" or "Under Construction"
    - Bathrooms: integer (minimum bathrooms)
    - Balconies: integer (minimum balconies)
    - Furnishing: "Furnished", "Semi-Furnished", or "Unfurnished"
    - Lift: boolean (true if lift required)
    - CarpetArea: object with "min" and/or "max" in sq.ft (e.g., {{"min": 1000}})
    - Pincode: string or list of strings
    
    Rules:
    1. Only include filters explicitly mentioned in the query
    2. Convert budget to exact rupee amounts (1 Cr = 10000000, 1 Lakh = 100000)
    3. Extract BHK as numbers only (e.g., "3BHK" → 3)
    4. Return ONLY a valid JSON object, no additional text
    5. Do NOT include filters not mentioned in the query 
    6. If no filters are found, return an empty JSON object
    
    User Query: {user_query}
    
    Return JSON only:
    """
        
        prompt = PromptTemplate(
            input_variables=["user_query"],
            template=template_string,
        )
        
        prompt_value = prompt.invoke({"user_query": state['user_query']})
        
        # Prefer structured output (JSON schema from PropertyFilters); fall back to parsing the plain-text reply.
        # The schema is passed as a dict so a malformed reply becomes a parsing_error instead of an exception.
        raw_text = ""
        try:
            result = model.with_structured_output(
                PropertyFilters.model_json_schema(), method="json_schema", include_raw=True
            ).invoke(prompt_value)
            raw_text = result["raw"].text
            if isinstance(result["parsed"], dict):
                filters = {key: value for key, value in result["parsed"].items() if value is not None}
                print(f"Extracted filters: {filters}")
                return {"extracted_filters": filters}
        except Exception as e:
            if describe_api_error(e):
                raise  # rate limit / bad key / outage: a plain-text retry would fail the same way
            print(f"Structured output failed, falling back to plain JSON: {e}")
        
        try:
            if not raw_text:
                raw_text = model.invoke(prompt_value).text
            filters = parse_json_filters(raw_text)
            print(f"Extracted filters: {filters}")
            return {"extracted_filters": filters}
        except Exception as e:
            if describe_api_error(e):
                raise
            print(f"Error parsing JSON: {e}")
            print(f"Raw response: {raw_text}")
            return {"extracted_filters": {}}
    
    def apply_filters(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
        """Apply filters to the properties DataFrame with robust handling"""
        filtered_df = df.copy()
        
        # Ensure we're working with a copy and handle data types
        filtered_df = filtered_df.copy()
        
        # City filter - more flexible matching
        if filters.get('City'):
            city = filters['City']
            # Create a more flexible city matching pattern
            city_pattern = re.compile(f'.*{re.escape(city)}.*', re.IGNORECASE)
            filtered_df = filtered_df[filtered_df['Address'].apply(
                lambda x: bool(city_pattern.search(str(x))) if pd.notna(x) else False
            )]
        
        # BHK filter - exact match
        if filters.get('BHK_Numeric'):
            bhk = filters['BHK_Numeric']
            if isinstance(bhk, list):
                filtered_df = filtered_df[filtered_df['BHK_Numeric'].isin(bhk)]
            else:
                filtered_df = filtered_df[filtered_df['BHK_Numeric'] == bhk]
        
        # Price filter - handle both dict and direct values
        if filters.get('Price'):
            price_filter = filters['Price']
            if isinstance(price_filter, dict):
                if 'min' in price_filter and price_filter['min'] is not None:
                    filtered_df = filtered_df[filtered_df['Price'] >= price_filter['min']]
                if 'max' in price_filter and price_filter['max'] is not None:
                    filtered_df = filtered_df[filtered_df['Price'] <= price_filter['max']]
            elif isinstance(price_filter, (int, float)):
                # If it's a single value, treat as maximum price
                filtered_df = filtered_df[filtered_df['Price'] <= price_filter]
        
        # Other filters with exact matching
        if filters.get('PossessionStatus'):
            possession = filters['PossessionStatus']
            filtered_df = filtered_df[filtered_df['PossessionStatus'] == possession]
        
        if filters.get('Bathrooms'):
            bathrooms = filters['Bathrooms']
            filtered_df = filtered_df[filtered_df['Bathrooms'] >= bathrooms]
        
        if filters.get('Balconies'):
            balconies = filters['Balconies']
            filtered_df = filtered_df[filtered_df['Balconies'] >= balconies]
            
        if filters.get('Furnishing'):
            furnishing = filters['Furnishing']
            filtered_df = filtered_df[filtered_df['Furnishing'] == furnishing]
            
        if filters.get('Lift') is True:
            # Handle both boolean and string representations
            filtered_df = filtered_df[
                (filtered_df['Lift'] == True) | 
                (filtered_df['Lift'] == 'Yes') |
                (filtered_df['Lift'].astype(str).str.lower() == 'true')
            ]
            
        if filters.get('CarpetArea'):
            area_filter = filters['CarpetArea']
            if isinstance(area_filter, dict):
                if 'min' in area_filter and area_filter['min'] is not None:
                    filtered_df = filtered_df[filtered_df['CarpetArea'] >= area_filter['min']]
                if 'max' in area_filter and area_filter['max'] is not None:
                    filtered_df = filtered_df[filtered_df['CarpetArea'] <= area_filter['max']]
        
        print(f"Applied filters: {filters}")
        print(f"Results after filtering: {len(filtered_df)}")
        return filtered_df
    
    def retrieve_properties(state: MessageState) -> MessageState:
        """Retrieve properties with intelligent fallback strategy"""
        print("---NODE: RETRIEVE PROPERTIES---")
        
        filters = state.get("extracted_filters", {})
        if not filters:
            print("No filters extracted. Returning sample properties.")
            return {
                "search_results": property_df.head(10).to_dict(orient='records'),
                "note": "No specific filters provided. Showing sample properties."
            }
        
        print(f"Applying filters: {filters}")
        strict_results = apply_filters(property_df, filters)
        
        if not strict_results.empty:
            print(f"Found {len(strict_results)} properties with strict search.")
            return {
                "search_results": strict_results.head(20).to_dict(orient='records'),
                "relaxed_filters": []
            }
        
        print("No strict matches. Starting progressive filter relaxation...")
        relaxation_order = ['Balconies', 'Lift', 'Furnishing', 'Bathrooms', 'PossessionStatus', 'CarpetArea']
        
        relaxed_filters_list = []
        working_filters = filters.copy()
        
        for filter_key in relaxation_order:
            if filter_key in working_filters:
                print(f"Relaxing filter: '{filter_key}'")
                relaxed_filters_list.append(filter_key)
                del working_filters[filter_key]
                
                relaxed_results = apply_filters(property_df, working_filters)
                
                if not relaxed_results.empty:
                    print(f"Found {len(relaxed_results)} properties after relaxing {len(relaxed_filters_list)} filter(s).")
                    return {
                        "search_results": relaxed_results.to_dict(orient='records'),
                        "note": f"Exact match not found. Relaxed filters: {', '.join(relaxed_filters_list)}",
                        "relaxed_filters": relaxed_filters_list
                    }
        
        print("No properties found even after all relaxations.")
        return {
            "search_results": [],
            "note": "No properties match your criteria. Please try adjusting your requirements."
        }
    
    def generate_final_summary(state: MessageState) -> MessageState:
        """Generate a human-readable summary of search results"""
        print("---NODE: GENERATE SUMMARY---")
        
        template_string = """
    You are a professional real estate assistant. Generate a concise, helpful summary of the property search results.
    
    User Query: {user_query}
    Number of Properties Found: {num_results}
    Note from Search System: {note}
    Sample Results:
    {sample_results}
    
    Instructions:
    1. Start with a brief statement about the search (e.g., "I found X properties...")
    2. If filters were relaxed, mention what was adjusted (e.g., "To find more options, I expanded the search criteria.")
    3. Highlight key patterns from the sample (e.g., "The prices for these options range from...")
    4. Keep it to 2-4 conversational sentences.
    5. DO NOT make up information.
    6. Use term expanded instead of relaxed.
    
    Generate summary:
    """
        
        results = state.get('search_results', [])
        sample_results = []
        
        for prop in results[:5]:
            sample_results.append(
                f"- {prop.get('ProjectName', 'N/A')}: "
                f"₹{prop.get('Price', 0) / 1_00_00_000:.2f} Cr, "
                f"{prop.get('BHK_Numeric', 'N/A')} BHK, "
                f"{prop.get('PossessionStatus', 'N/A')}"
            )
        
        prompt = PromptTemplate(
            input_variables=["user_query", "num_results", "note", "sample_results"],
            template=template_string,
        )
        
        chain = prompt | model
        response = chain.invoke({
            "user_query": state['user_query'],
            "num_results": len(results),
            "note": state.get('note', 'All filters applied successfully'),
            "sample_results": '\n'.join(sample_results) if sample_results else 'No properties found'
        })
        
        return {"final_summary": strip_think(response.text)}
    
    # Build the workflow
    workflow = StateGraph(MessageState)
    workflow.add_node("extract_features", extract_features_from_user_query)
    workflow.add_node("retrieve_properties", retrieve_properties)
    workflow.add_node("generate_summary", generate_final_summary)
    
    workflow.add_edge(START, "extract_features")
    workflow.add_edge("extract_features", "retrieve_properties")
    workflow.add_edge("retrieve_properties", "generate_summary")
    workflow.add_edge("generate_summary", END)
    
    app = workflow.compile()
    
    # --- Streamlit UI ---
    
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I help you find a property today?"}]
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("e.g., 3BHK in Pune under 1.2 Cr"):
    
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
    
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching for properties..."):
                    initial_state = {"user_query": prompt}
                    final_state = app.invoke(initial_state)
            except Exception as e:
                # Rate limit, bad key, outage...: show a message, keep the chat usable, save nothing to history
                st.session_state.messages.pop()
                show_api_error(e)
            else:
                summary = final_state.get('final_summary', 'Sorry, I couldn\'t process that request.')

                st.markdown(summary)
                st.session_state.messages.append({"role": "assistant", "content": summary})
else:
    st.info("Please enter your OpenRouter API Key in the sidebar to begin.")
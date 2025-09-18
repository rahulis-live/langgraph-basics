import os
import streamlit as st
from typing import TypedDict, List, Dict
import trafilatura
from trafilatura.metadata import extract_metadata
import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# Load API keys
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Setup MemorySaver
memory = MemorySaver()


# Setting up Agent State
class AgentState(TypedDict):
    query: str
    articles: List[Dict[str, str]]
    summaries: List[str]
    final_summary: str
    

# Initialize LLM
llm = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai",
    temperature=0.7
)


# Tools and Functions
search_tool = TavilySearchResults(max_results=5, days=3)

def search_news(query: str) -> list[dict]:
    return search_tool.invoke(query)

def fetch_article(url: str) -> dict:
    """Fetch article text + metadata (date if available)."""
    try:
        downloaded = requests.get(url, timeout=10).text # 1. Download raw HTML from the URL
        content = trafilatura.extract(downloaded)  # 2. Extract main article text using Trafilatura
        
        # Try to extract metadata (date, title, etc.)
        metadata = extract_metadata(downloaded)
        pub_date = metadata.date if metadata and metadata.date else "Date not available"
        
        return {
            "url": url,
            "content": content if content else "Failed to extract content.",
            "published_date": pub_date,
        }
    except Exception as e:
        return {
            "url": url,
            "content": f"Error fetching: {e}",
            "published_date": "Date not available",
        }

def summarize_text(text: str) -> str:
    response = llm.invoke(f"Summarize this article in 5 sentences:\n\n{text}")
    return response.content

def aggregate_summaries(summaries: list[str]) -> str:
    joined = "\n\n".join([f"- {s}" for s in summaries])
    response = llm.invoke(
        f"Combine these summaries into a single paragraph overall summary:\n\n{joined}"
    )
    return response.content



# Graph Nodes Functions
def node_interpret_query(state: AgentState):
    """
    For follow-ups like 'What did you say about X?', 
    memory is automatically loaded via thread_id.
    """
    return state 

def node_search_news(state: AgentState):
    state["articles"] = search_news(state["query"])
    return state

def node_fetch_articles(state: AgentState):
    edited_articles = []
    for article in state["articles"]:
        edited_articles.append(fetch_article(article["url"]))
    state["articles"] = edited_articles
    return state

def node_summarize_articles(state: AgentState):
    state["summaries"] = [summarize_text(a["content"]) for a in state["articles"]]
    return state

def node_aggregate_summaries(state: AgentState):
    state["final_summary"] = aggregate_summaries(state["summaries"])
    return state



# Build Graph
graph = StateGraph(AgentState)
graph.add_node("Search in Memory", node_interpret_query)
graph.add_node("Search News", node_search_news)
graph.add_node("Fetch Articles", node_fetch_articles)
graph.add_node("Summarize Articles", node_summarize_articles)
graph.add_node("Aggregate Summaries", node_aggregate_summaries)

graph.add_edge(START, "Search in Memory")
graph.add_edge("Search in Memory", "Search News")
graph.add_edge("Search News", "Fetch Articles")
graph.add_edge("Fetch Articles", "Summarize Articles")
graph.add_edge("Summarize Articles", "Aggregate Summaries")
graph.add_edge("Aggregate Summaries", END)

graph_out = graph.compile(checkpointer=memory)



# Streamlit Interface
st.title("LangGraph Web Search & Summarizer")

query = st.text_input("Enter your query:")

if st.button("Search & Summarize"):
    if query:
        st.info("Processing... This may take a while depending on web content length.")
        
        # history will be auto-managed by checkpointer
        state = AgentState(query=query, articles=[], summaries=[], final_summary="", history=[])

        # Assign each user/session a thread_id
        config = {"configurable": {"thread_id": "user1"}}

        final_state = graph_out.invoke(state, config=config)

        # Correct memory retrieval
        checkpoint = memory.get(config)
        if checkpoint and "values" in checkpoint:
            last_summary = checkpoint["values"].get("final_summary")
        else:
            last_summary = None

        # Detect follow-up
        if last_summary and "what did you say" in query.lower():
            st.info("✅ Retrieved from memory")
            print("Retrieved from memory!")
        else:
            st.info("🌐 Fetched new articles from the web")
            print("Fetched from the web")


        # Show results
        st.subheader("Final Aggregated Summary")
        st.write(final_state["final_summary"])


        st.subheader("Individual Summaries")
        for i, summary in enumerate(final_state["summaries"], 1):
            with st.expander(f"Summary {i}"):
                st.write(summary)

        st.subheader("Articles Retrieved")
        for i, article in enumerate(final_state["articles"], 1):
            with st.expander(f"Article {i} - {article.get('url')}"):
                st.write(f"**Published Date:** {article.get('published_date')}")
                st.write(
                    article.get("content")[:1000] + "..."
                    if article.get("content")
                    else "No content"
                )
        st.success("Memory saved using LangGraph checkpointer (thread_id=user1)")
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


# Load API keys
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


# Setting up Agent State
class AgentState(TypedDict):
    query: str
    articles: List[Dict[str, str]]
    summaries: List[str]
    final_summary: str
    history: List[Dict[str, str]] 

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
        f"Combine these summaries into a cohesive overall summary:\n\n{joined}"
    )
    return response.content

# 🔹 Memory-aware summarization
def summarize_with_memory(query: str, memory: List[Dict[str, str]]) -> str:
    """
    Uses memory (past queries + summaries) to improve the answer to the current query.
    """
    history_text = "\n".join(
        [f"Query: {h['query']}\nSummary: {h['summary']}" for h in memory]
    )
    prompt = f"""
    You are an assistant with memory.

    Past history of user queries and summaries:
    {history_text}

    Now the user is asking:
    {query}

    Based on the past history + this query, provide a useful and contextual answer.
    """
    response = llm.invoke(prompt)
    return response.content

# Graph Nodes Functions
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
graph.add_node("Search News", node_search_news)
graph.add_node("Fetch Articles", node_fetch_articles)
graph.add_node("Summarize Articles", node_summarize_articles)
graph.add_node("Aggregate Summaries", node_aggregate_summaries)

graph.add_edge(START, "Search News")
graph.add_edge("Search News", "Fetch Articles")
graph.add_edge("Fetch Articles", "Summarize Articles")
graph.add_edge("Summarize Articles", "Aggregate Summaries")
graph.add_edge("Aggregate Summaries", END)

graph_out = graph.compile()



# Streamlit Interface
st.title("LangGraph Web Search & Summarizer")


if "memory" not in st.session_state:
    st.session_state.memory = []

query = st.text_input("Enter your query:")

if st.button("Search & Summarize"):
    if query:
        st.info("Processing... This may take a while depending on web content length.")
        
        state = AgentState(query=query, articles=[], summaries=[], final_summary="",history=st.session_state.memory )
        final_state = graph_out.invoke(state)

        # Save this interaction into memory
        st.session_state.memory.append({
            "query": query,
            "summary": final_state["final_summary"]
        })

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
        st.subheader("Search History (Memory)")
        for i, h in enumerate(st.session_state.memory, 1):
            st.write(f"{i}. Query: {h['query']}")
            st.write(f"   Summary: {h['summary'][:200]}...")        


if st.button("Ask with Memory"):
    if query:
        response = summarize_with_memory(query, st.session_state.memory)
        st.subheader("Answer with Memory Context")
        st.write(response)    
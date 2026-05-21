from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool
import os

@tool
def web_search(query: str) -> str:
    """Searches the internet for information about the query and returns results. 
    Use this to gather facts, news, and research data."""
    try:
        search = DuckDuckGoSearchResults(num_results=8)
        return search.invoke(query)
    except Exception as e:
        return f"Search failed: {str(e)}"

@tool
def save_document(content: str, filename: str) -> str:
    """Saves the finalized report content to a local markdown file. 
    Always use this when the Reviewer approves the report."""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Document successfully saved to {os.path.abspath(filename)}"
    except Exception as e:
        return f"Failed to save document: {str(e)}"

# List of tools to pass to agents
search_tools = [web_search]
file_tools = [save_document]

from langchain_core.messages import HumanMessage
from workflow import app
import sys

def main():
    print("====================================================")
    print(" Welcome to the Autonomous Research & Reporting Team")
    print("        Powered by LangGraph and Local Ollama        ")
    print("====================================================\n")
    
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        topic = input("Please enter a research topic: ")
        
    print(f"\n[System] Commencing workflow for topic: '{topic}'\n")

    # Initialize the LangGraph state
    # The graph will enter at the Supervisor node.
    initial_state = {
        "messages": [HumanMessage(content=topic)],
        "sender": "User",
        "next": ""
    }

    # We stream the events to see exactly what each agent is doing
    for s in app.stream(initial_state, stream_mode="values"):
        # The state is updated at each step
        if "messages" in s and len(s["messages"]) > 0:
            # We get the most recent message
            last_message = s["messages"][-1]
            
            # Print the output from our specific agents
            agent_name = last_message.name if last_message.name else s.get("sender", "System")
            
            if agent_name in ["Searcher", "Writer", "Reviewer", "Supervisor"]:
                # Truncate content for readability in stdout
                content_preview = last_message.content[:500] + "..." if len(last_message.content) > 500 else last_message.content
                print(f"--- {agent_name.upper()} ---\n{content_preview}\n")
                
    print("\n[System] Workflow has concluded! If successful, 'final_report.md' has been generated.")

if __name__ == "__main__":
    main()

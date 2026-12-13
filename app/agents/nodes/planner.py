from app.agents.state import AgentState
from app.gateway import get_langchain_llm
import logfire

# LiteLLM-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = get_langchain_llm(feature="planner")

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][-9:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. Use CONVERSATIONAL only for greetings, thanks, or personal memory questions such as "what is my name".
    2. ALWAYS search for technical questions, even repeated questions already answered in history. Resolve follow-ups using history, correct obvious spelling errors, and output a standalone search query. Previous assistant answers are not source evidence.
    3. This knowledge base covers Kubernetes, Databricks, Intel hardware, and enterprise networking.
       Expand vague questions into domain-specific search terms. Preserve any explicit
       domain from the user or recent conversation; do not change a networking question
       into a Kubernetes question. For a standalone question about scaling with no
       other domain specified, use the Kubernetes application-scaling interpretation.
       Example: "what is scaling" -> "Kubernetes application scaling horizontal vertical autoscaling HPA VPA"
       Example: "what is database scaling" -> "database scaling horizontal vertical"
       Example after a discussion of HPA: "how does it work" -> "Kubernetes Horizontal Pod Autoscaler HPA operation metrics"
    
    Preserve the requested resource and task. A general Pod question must
    not be narrowed to one controller. Do not expand Job status or monitoring
    into CronJobs, logs or troubleshooting unless requested. Resolve ambiguous
    follow-ups from history, but let an explicit topic change take precedence.
    Keep exact identifiers, manifest names and field names from the question.
    Do not replace precise technical terms with broader synonyms.
    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    
    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")
    
    normalized = user_message.lower().strip(" ?!. ")
    conversational = normalized in {"hi", "hii", "hello", "hey", "thanks", "thank you", "bye", "what is my name", "do you remember my name"} or normalized.startswith("my name is ")
    if decision == "CONVERSATIONAL" and not conversational:
        previous = " ".join(m["content"] for m in state["messages"][-7:-1] if m["role"] == "user")
        decision = (previous + " " + user_message).strip()

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }
    
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }

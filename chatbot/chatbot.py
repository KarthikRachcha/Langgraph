# chatbot_api.py
import os
import logging
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, add_messages

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load API key
load_dotenv()

# System prompt
SYSTEM_PROMPT = """You are an expert about U.S. states and can also answer questions about previous conversation history.

For U.S. state capital questions: Answer with only the city name.
For questions about previous conversation: Look at the conversation history and provide relevant information.

Examples:
- "What's the capital of California?" → "Sacramento"
- "What did I ask before?" → Look at previous user questions in the conversation
- "What was the previous state capital?" → Look at previous bot responses about capitals
- "How many states have I asked about?" → Count the state capital questions in the conversation
- "What was the first state I asked about?" → Look at the conversation history

If the input is not a U.S. state question or conversation history question, respond: "Error: Please ask about U.S. states or previous conversation history."

Always check the conversation history when answering questions about previous interactions."""

# Initialize model
model = ChatOpenAI(model="gpt-4o-mini")

# Node function
def chatbot_node(state):
    logger.info(f"Bot processing with state containing {len(state)} messages")
    response = model.invoke(state)
    return [response]

# Build graph
workflow = StateGraph(list)
workflow.add_node("chatbot", chatbot_node)
workflow.set_entry_point("chatbot")
app_graph = workflow.compile()

# Initial state
state = [SystemMessage(content=SYSTEM_PROMPT)]

# FastAPI app
app = FastAPI()

# Pydantic model for request
class ChatRequest(BaseModel):
    user_input: str

@app.post("/chat")
def chat(request: ChatRequest):
    global state
    user_input = request.user_input

    logger.info(f"Current state before adding user message: {len(state)} messages")
    logger.info(f"State content: {[msg.content[:50] + '...' if len(msg.content) > 50 else msg.content for msg in state]}")

    # Add user message to state
    state = add_messages(state, [HumanMessage(content=user_input)])
    logger.info(f"State after adding user message: {len(state)} messages")

    # Run chatbot
    ai_messages = app_graph.invoke(state)
    logger.info(f"Bot response received, state now has: {len(state)} messages")

    # Get latest AI response
    ai_reply = ai_messages[-1].content.strip()

    # Add AI reply to state
    state = add_messages(state, [AIMessage(content=ai_reply)])
    logger.info(f"Final state after adding AI reply: {len(state)} messages")

    return {"bot_reply": ai_reply}

@app.get("/messages")
def get_messages():
    global state
    bot_messages = []
    
    for message in state:
        if isinstance(message, AIMessage):
            bot_messages.append({
                "type": "bot",
                "content": message.content
            })
    
    return {
        "total_bot_messages": len(bot_messages),
        "bot_messages": bot_messages
    }

@app.get("/messages/{number}")
def get_last_n_messages(number: int):
    global state
    bot_messages = []
    
    for message in state:
        if isinstance(message, AIMessage):
            bot_messages.append({
                "type": "bot",
                "content": message.content
            })
    
    # Get only the last N messages based on the URL parameter
    last_n_messages = bot_messages[-number:] if len(bot_messages) >= number else bot_messages
    
    return {
        "total_bot_messages": len(bot_messages),
        "requested_messages": number,
        "returned_messages": len(last_n_messages),
        "bot_messages": last_n_messages
    }

@app.get("/debug/state")
def debug_state():
    global state
    state_info = []
    
    for i, message in enumerate(state):
        if isinstance(message, SystemMessage):
            msg_type = "System"
        elif isinstance(message, HumanMessage):
            msg_type = "User"
        elif isinstance(message, AIMessage):
            msg_type = "Bot"
        else:
            msg_type = "Unknown"
            
        state_info.append({
            "index": i,
            "type": msg_type,
            "content": message.content[:100] + "..." if len(message.content) > 100 else message.content,
            "full_content": message.content
        })
    
    return {
        "total_messages": len(state),
        "state_details": state_info
    }

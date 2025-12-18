import os
import uuid
import requests
import yfinance as yf
from typing import Literal, Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

STOCK_API_KEY = os.getenv("STOCK_API_KEY")

class AgentState(TypedDict):
	messages: Annotated[Sequence[BaseMessage], add_messages]
	research_done: bool
	draft_ready: bool

@tool("web_search", description="Searches news about the stock")
def web_search(stock: str) -> str:
	url = f"https://gnews.io/api/v4/search?q={stock}&lang=en&max=1&apikey={STOCK_API_KEY}"
	response = requests.get(url)

	if response.status_code == 200:
		data = response.json()
		articles = data.get("articles", [])
		if articles:
			article = articles[0]
			return f"Title: {article.get('title')}\nDescription: {article.get('description')}"


	return f"No recent news for {stock}"

@tool("get_stock_price", description="Gets the price of the stock")
def get_stock_price(ticker: str):
	stock = yf.Ticker(ticker)
	try:
		current_price = stock.info.get("currentPrice")
		todays_data = stock.history(period="1d")

		if len(todays_data) == 0:
			return f"Current price: ${current_price:.2f} (No trading data for today)"

		open_price = todays_data['Open'].iloc[0]
		close_price = todays_data['Close'].iloc[0]
		change_percent = ((close_price - open_price) / open_price) * 100

		return f"Current: ${current_price:.2f}, Open: ${open_price:.2f}, Close: ${close_price:.2f}, Change: {change_percent:.2f}%"
	except Exception as e:
		return f"Error fetching {stock} data: {str(e)}"


tools = [web_search, get_stock_price]
tool_node = ToolNode(tools=tools)

model = ChatOpenAI(model='gpt-4.1-mini', temperature=0).bind_tools(tools)

def researcher(state: AgentState):
	response = model.invoke(state['messages'])
	response.name = "Researcher"

	if not response.tool_calls:
		return {"messages": [response], "research_done": True}
	else:
		return {"messages": [response]}

def writer(state: AgentState):
	prompt = [
			SystemMessage(content="You are an expert financial writer. Write a short, punchy newsletter section based on the research so far.")
		] + state['messages']
	response = model.invoke(prompt)
	response.name = "Writer"
	return {"messages": [response], "draft_ready": True}

def reviewer(state: AgentState) -> Literal["reviewer", END]:
	prompt = [
			SystemMessage(content="You are a strict editor. Review the draft. You must ONLY output one of two things: 'APPROVED' if the draft is perfect, or a detailed explanation of why it is not perfect and what needs to change. Do NOT output a revised draft yourself.")
		] + state['messages']
	response = model.invoke(prompt)
	response.name = "Reviewer"
	return {"messages": [response]}

def should_review(state: AgentState):
	last_msg = state['messages'][-1].content.lower()
	if "approved" in last_msg:
		return END
	return "reviewer"

def router(state: AgentState) -> str:
	"""A router to decide the next step."""
	if "tool_calls" in state["messages"][-1].additional_kwargs:
		return "tools"
	else:
		return "writer"

memory = MemorySaver()

graph = StateGraph(AgentState)

graph.add_node("researcher", researcher)
graph.add_node("tools", tool_node)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)

graph.add_edge(START, "researcher")
graph.add_edge("tools", "researcher")
graph.add_conditional_edges(
	"researcher",
	lambda x: "tools" if x["messages"][-1].tool_calls else "writer",
)
graph.add_edge("writer", "reviewer")
graph.add_conditional_edges("reviewer", should_review)

app = graph.compile(checkpointer=memory)

print("Multi-Agent Research Team ready!\n")
thread_id = str(uuid.uuid4())
print(f"Thread ID: {thread_id}\n")
user_input = input("AI: How may I assist you: ")

config = {"configurable": {"thread_id": thread_id}}

for chunk in app.stream(
	{"messages": [HumanMessage(content=user_input)],
		"research_done": False,
		"draft_ready": False
	},
	config,
	stream_mode="values"
):
	if messages := chunk.get("messages"):
		last = messages[-1]
		if isinstance(last, ToolMessage):
			print(f"Tool [{last.name or 'tool'}]: {last.content}\n")
			continue
		if isinstance(last, AIMessage) and last.content:
			print(f"{last.name or 'Assistant'}: {last.content}\n")

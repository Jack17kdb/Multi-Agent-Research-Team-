# Multi-Agent Financial Research System

A sophisticated multi-agent system built with LangGraph that collaboratively researches stock information and generates financial newsletter content through specialized AI agents.

## 🚀 Features

- **Multi-Agent Architecture**: Three specialized agents (Researcher, Writer, Reviewer) working in sequence
- **Real-time Stock Data**: Fetch current stock prices and market data using Yahoo Finance
- **News Integration**: Search for recent news articles about stocks using GNews API
- **Tool Integration**: Seamless integration of external tools for data gathering
- **Conversation Memory**: Persistent conversation memory using LangGraph's MemorySaver
- **Quality Control**: Review system with approval workflow for content generation

## 🏗️ System Architecture

The system implements a state machine with the following nodes:

1. **Researcher Agent**: Uses LLM to determine what information to gather
2. **Tool Node**: Executes web search and stock price lookup tools
3. **Writer Agent**: Generates financial newsletter content based on research
4. **Reviewer Agent**: Evaluates content quality and provides feedback

## 📋 Prerequisites

- Python 3.8+
- OpenAI API key
- GNews API key (free tier available)

## Example Interactions
```
AI: How may I assist you: Research NVIDIA stock and write a newsletter summary

Researcher: I'll help you research NVIDIA stock. Let me gather current price information and recent news.

Tool [get_stock_price]: Current: $132.45, Open: $130.20, Close: $132.45, Change: 1.73%

Tool [web_search]: Title: NVIDIA Announces Breakthrough in AI Chip Technology
Description: NVIDIA unveils new AI processor promising 50% performance improvement...

Writer: **NVIDIA Shows Strong Momentum** 
NVIDIA (NVDA) closed at $132.45 today, up 1.73% from its opening price of $130.20...

Reviewer: The draft covers key points but needs more context about market implications...
```

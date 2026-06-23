# P9-App-Ideas-Researcher-Agent

An AI-powered research agent that discovers promising app ideas by combining web search, Wikipedia, and a multi-step LangGraph workflow. The system breaks a broad user request into niches, researches each niche with tool-using agents, and produces a polished list of app ideas.

## Overview

P9-App-Ideas-Researcher-Agent is a prototype for building an app-idea discovery assistant. It demonstrates how an LLM can be orchestrated with multiple tools and reasoning steps to research market trends, uncover pain points, and generate innovative product concepts.

The workflow consists of:

- a manager node that identifies relevant niches,
- multiple worker agents that research each niche,
- and a finalizer that turns the findings into a polished output.

## Key Features

- Multi-step research workflow with LangGraph
- Tool-augmented reasoning using Tavily, DuckDuckGo, and Wikipedia
- Automatic niche decomposition for broad prompts
- Structured generation of app ideas
- Modular design for adding more research tools or data sources

## Tech Stack

- Python
- LangChain
- LangGraph
- OpenAI GPT-4o
- Tavily
- DuckDuckGo Search
- Wikipedia
- Pydantic Settings

## Project Structure

```text
.
├── app/
│   ├── agent/
│   │   └── graph.py
│   ├── core/
│   │   └── config.py
│   └── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Prerequisites

Before running the project, make sure you have:

- Python 3.12 or higher
- pip or uv installed
- OpenAI API key
- Tavily API key

## Installation

1. Clone the repository

```bash
git clone https://github.com/pushphans/P9-App-Ideas-Researcher-Agent.git
cd P9-App-Ideas-Researcher-Agent
```

2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Configure environment variables

Create a `.env` file and add:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

## How It Works

The workflow inside `app/agent/graph.py` follows this flow:

1. Manager node
   - Breaks the user’s broad request into 3 niches/topics.

2. Worker nodes
   - Research each niche using Tavily, DuckDuckGo, and Wikipedia.

3. Finalizer
   - Combines the research output into a polished list of app ideas.

## Example Usage

The repository includes an example workflow run for prompts such as:

```text
What are the best app ideas?
```

The agent researches the topic and produces a final list of app ideas.

## Notes

This project is a great example of:

- building tool-using agents with LangGraph,
- orchestrating multi-step research tasks,
- and generating structured product ideas from search data.

## Contributing

Contributions and improvements are welcome. Feel free to open an issue or submit a pull request.

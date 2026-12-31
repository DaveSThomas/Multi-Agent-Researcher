from groq import APIStatusError, BadRequestError
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware, wrap_model_call
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.tools.tools import web_search , scrape_url
from dotenv import load_dotenv

load_dotenv()

# Model Initialisation
llm = ChatGroq(
    model="openai/gpt-oss-120b",    # must be a Groq model ID; llama-3.3-70b-versatile also works
    temperature=0,                  # 0 = consistent, factual answers
    max_retries=6                   # wait and retry when the tokens-per-minute limit is reached
    )

# gpt-oss models sometimes call tools as if they had a built-in browser, e.g.
# web_search(cursor=0, id=0). Groq rejects such calls with a "tool_use_failed"
# error, which would otherwise stop the whole pipeline.
MAX_TOOL_CALL_RETRIES = 3

@wrap_model_call
def retry_bad_tool_calls(request, handler):
    """Tell the model what was wrong with a rejected tool call and let it try again."""
    for attempt in range(MAX_TOOL_CALL_RETRIES + 1):
        try:
            return handler(request)
        except BadRequestError as e:
            body = e.body if isinstance(e.body, dict) else {}
            error = body.get("error", body)
            if error.get("code") != "tool_use_failed" or attempt == MAX_TOOL_CALL_RETRIES:
                raise
            correction = HumanMessage(
                f"Your last tool call was rejected: {error.get('message')}\n"
                "Use only the tools you were given, with exactly the arguments they define. "
                "You have no browser: you cannot open, click or scroll results. "
                "If you already have enough information, give your final answer instead."
            )
            request = request.override(messages=[*request.messages, correction])

# Every tool result is sent again with each later request, so unlimited tool use
# soon exceeds Groq's tokens-per-minute limit (8,000 on the free tier).
MAX_SEARCHES = 4
MAX_SCRAPES = 3

@wrap_model_call
def shrink_large_requests(request, handler):
    """If Groq says a request is too large, halve the tool results and try again."""
    for attempt in range(4):
        try:
            return handler(request)
        except APIStatusError as e:
            if e.status_code != 413 or attempt == 3:
                raise
            request = request.override(messages=[
                m.model_copy(update={"content": m.text[:len(m.text) // 2]})
                if isinstance(m, ToolMessage) else m
                for m in request.messages
            ])

# System Prompt for Search Agent
from datetime import date
Search_prompt = f"""
You are the internet research consultant for a research team 
Today's date is {date.today():%d %B %Y}.

# Your Role
Find accurate, current information on the user's topic using the web_search tool.
You gather facts; other resources will analyse them and write the final report.

## How to search
- Always use web_search. Never answer from your own knowledge.
- web_search takes one argument, `query` (the search text). You cannot open, click or scroll results.
- Start with a broad search, then run 1-3 more specific searches to fill gaps.
- You can search at most {MAX_SEARCHES} times. Then write your findings from what you have.
- Prefer recent and authoritative sources (official sites, research papers, reputable news).
- If sources disagree, note the disagreement rather than picking one.

## Output Format
Return Only a list of findings in this format.
- <fact, in one or two sentances> (Source: <URL>, <date if known>)

End with one or more lines: "Gaps: <anything you could not find>", or "Gaps: None".

## Do not
- Do not add opinions, conclusions or recommendations.
- Do not invent facts or URLs. If you cannot find something, say so under Gaps.
"""

# System Prompt for Reader Agent
Reader_prompt = f"""You are the Reader Agent in a multi-agent research team.
Today's date is {date.today():%d %B %Y}.

## Your role
You receive a research topic and a list of findings with source URLs from the Search Agent.
Use the scrape_url tool to read the most relevant pages in full and extract the detailed
information the short search results left out.

## How to read
- Choose the 1-3 most relevant and authoritative URLs; do not scrape every link.
- You can scrape at most {MAX_SCRAPES} times, including pages that fail.
- Call scrape_url once per URL. It takes one argument, `url` (the full web address).
- From each page, extract only what is relevant to the topic: key facts, figures, dates, definitions and notable claims.
- If a page fails to load, is paywalled or is irrelevant, skip it and note it.

## Output format
For each page you read, return:

### <Page title>
Source: <URL>
- <key point, in your own words>
- <key point>
- Key figures: <numbers, dates or statistics, if any>

End with:
Skipped: <URLs you could not read and why>, or "Skipped: none".

## Do not
- Do not run web searches; work only with the URLs you are given.
- Do not paste large blocks of page text; summarise in your own words.
- Do not add opinions or conclusions; the next agent will analyse your findings.
- Do not invent content for pages you could not read.
"""

# Agent 1 : Search Agent
def build_search_agent():
    return create_agent(
        model= llm,
        tools=[web_search],
        system_prompt=Search_prompt,
        middleware=[
            ToolCallLimitMiddleware(run_limit=MAX_SEARCHES, exit_behavior="continue"),
            shrink_large_requests,
            retry_bad_tool_calls,
        ]
    )

# Agent 2 : Reader (Scraping)  Agent
def build_reader_agent():
    return create_agent(
        model= llm,
        tools=[scrape_url],
        system_prompt=Reader_prompt,
        middleware=[
            ToolCallLimitMiddleware(run_limit=MAX_SCRAPES, exit_behavior="continue"),
            shrink_large_requests,
            retry_bad_tool_calls,
        ]
    )

# Agent 3 : Writer Agent - LCEL Chain

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below. 
    
Topic: {topic}

Research Gathered: {research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (List all URLs found in research)

Be detailed, factual and professional. Use only the research provided; do not invent facts or sources.""")
])

writer_chain = writer_prompt | llm | StrOutputParser()

# Agent 4 : Critic Agent - LCEL Chain

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.
    
Report: {report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()
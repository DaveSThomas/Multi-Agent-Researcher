from src.agents.agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

# How much of the search output the reader agent sees. Too small and it loses
# most of the URLs; too large and it can hit Groq's tokens-per-minute limit.
READER_CONTEXT_CHARS = 6000


def run_research_pipeline(topic: str, on_step=None) -> dict:
    """Run all four steps and return their outputs.

    on_step, if given, is called as on_step(number, label) when a step starts
    and on_step(number, label, output) when it finishes.
    """

    def notify(*args):
        if on_step:
            on_step(*args)

    state = {}

    #Step 1 - Search Agent working
    print("\n"+" ="*50)
    print("step 1 - search agent is working...")
    print("="*50)

    notify(1, "Searching the web")
    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"find recent, reliable and detailed information about: {topic}")]
    })
    state["search_results"] = search_result['messages'][-1].content

    print("\n search result ", state['search_results'])
    notify(1, "Searching the web", state["search_results"])

    # Step 2 - Reader Agent working
    print("\n"+"="*50)
    print("step 2 - reader agent is working...")
    print("="*50)

    notify(2, "Reading the best sources")
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URLs and scrape them for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:READER_CONTEXT_CHARS]}"
        )]
    })

    state['scraped_content'] = reader_result['messages'][-1].content

    print("\nscraped content: \n", state["scraped_content"])
    notify(2, "Reading the best sources", state["scraped_content"])

    # Step 3 - Writer Agent LCEL Chain

    print("\n"+"="*50)
    print("step 3 - Writer is drafing a report...")
    print("="*50)

    research_combined = (
        f"SEARCH RESULTS : \n {state['search_results']} \n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )

    notify(3, "Drafting the report")
    state["report"] = writer_chain.invoke({
        "topic" : topic,
        "research" : research_combined
    })

    print("\n Final Report\n",state['report'])
    notify(3, "Drafting the report", state["report"])

    # Step 4 - Critic Agent - LCEL Chain

    print("\n"+"="*50)
    print("step 4 - critic is reviewing the report. ")
    print("="*50)

    notify(4, "Reviewing the report")
    state["feedback"] = critic_chain.invoke({
        "report":state['report']
    })

    print("\n critic report \n", state['feedback'])
    notify(4, "Reviewing the report", state["feedback"])

    return state
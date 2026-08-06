from agents import build_reader_agent, build_search_agent, extract_text, get_writer_chain, get_critic_chain

def run_research_pipeline(topic: str, citation_style: str = "APA") -> dict:

    state = {}

    # Step 1 - Search Agent
    print("\n" + " =" * 50)
    print("Step 1 - Search agent is working...")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_results"] = extract_text(search_result['messages'][-1].content)
    print("\nSearch results:\n", state['search_results'])

    # Step 2 - Reader Agent
    print("\n" + " =" * 50)
    print("Step 2 - Reader agent is scraping top resources...")
    print("=" * 50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state.get('search_results', '')[:800]}"
        )]
    })
    state['scraped_content'] = extract_text(reader_result['messages'][-1].content)
    print("\nScraped content:\n", state['scraped_content'])

    # Step 3 - Writer Chain
    print("\n" + " =" * 50)
    print("Step 3 - Writer is drafting the report...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state.get('search_results', '')}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state.get('scraped_content', '')}"
    )

    state["report"] = extract_text(get_writer_chain().invoke({
        "topic": topic,
        "research": research_combined,
        "citation_style": citation_style
    }))
    print("\nFinal Report:\n", state['report'])

    # Step 4 - Critic Chain
    print("\n" + " =" * 50)
    print("Step 4 - Critic is reviewing the report...")
    print("=" * 50)

    state["feedback"] = extract_text(get_critic_chain().invoke({
        "report": state.get('report', '')
    }))
    print("\nCritic Feedback:\n", state['feedback'])

    return state


import sys

if __name__ == "__main__":
    topic = "Quantum Computing"
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    
    print(f"\nStarting research pipeline for topic: {topic}")
    run_research_pipeline(topic, citation_style="APA")
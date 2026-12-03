
# Zadanie 2
# Agent AI korzystający z Wikipedii

def run():
    import os
    import wikipedia
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    wikipedia.set_lang("en")

    @tool("wiki-search")
    def wiki_search(topic: str) -> str:
        """Search Wikipedia and return a short summary of a topic."""

        try:
            return wikipedia.summary(topic, sentences=3)
        except wikipedia.exceptions.DisambiguationError as e:
            return f"Possible topics: {e.options[:5]}"
        except wikipedia.exceptions.PageError:
            return "Topic not found in Wikipedia."

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[wiki_search],
        system_prompt=(
            "You are a helpful AI assistant. "
            "Use Wikipedia if you do not know the answer "
            "or if the user asks you to search Wikipedia. "
            "Do not pretend to create reminders."
        )
    )

    user_inputs = [
        "Remind me to buy milk",
        "Tell me about Python programming",
        "Tell me about the Eiffel Tower"
    ]

    for question in user_inputs:
        response = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        print("\n" + "=" * 60)
        print("Pytanie:", question)

        for message in response["messages"]:
            if message.type == "tool":
                print("Tool used:", message.name)
                print("Result:", message.text)

        print("\nAnswer:")
        print(response["messages"][-1].text)

    print("\n" + "=" * 60)


# Zadanie 1
# Agent AI z pamięcią konwersacji

def run():
    import os
    from dotenv import load_dotenv

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt="You are a helpful AI bot. Remember the conversation."
    )

    messages = [
        "My name is John",
        "I live in Berlin",
        "Where do I live and what is my name?"
    ]

    history = []

    for message in messages:

        history.append(HumanMessage(content=message))

        response = agent.invoke({
            "messages": history
        })

        history = response["messages"]

        print("User:", message)
        print("AI:", history[-1].text)
        print()


def run():
    import os
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    load_dotenv()

    @tool("task-tool")
    def add_task():
        """Add a new task to the user's task list."""
        return "Task creation simulated successfully."

    @tool("call-tool")
    def call_someone():
        """Call a contact from the user's contact list."""
        return "Call simulated successfully."

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[add_task, call_someone],
        system_prompt="You are a helpful AI bot. Your name is Bob."
    )

    question = "Call my mom"

    print("\nQuestion:", question)

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    for message in response["messages"]:
        for call in getattr(message, "tool_calls", []):
            print("\nSelected Tool:", call["name"])

        if message.type == "tool":
            print("Tool Result:", message.text)

    print("\nAgent Answer:")
    print(response["messages"][-1].text)

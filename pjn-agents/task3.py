
def run():
    import os
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    load_dotenv()

    @tool("task-tool")
    def add_task(task: str):
        """Add a new task to the user's task list."""
        return f"Task creation simulated: {task}"

    @tool("call-tool")
    def call_someone(contact: str):
        """Call a contact from the user's contact list."""
        return f"Simulated call to: {contact}"

    @tool("play-music")
    def play_music(song: str):
        """Try to play a song from the user's library."""
        return f"Cannot play {song}. Music player is out of reach."

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[add_task, call_someone, play_music],
        system_prompt="You are a helpful AI bot. Your name is Bob."
    )

    tests = [
        ("Call my mom", "call-tool"),
        ("Add task to buy grandma flowers", "task-tool"),
        ("Play Despacito", "play-music")
    ]


    for i, (question, expected) in enumerate(tests, 1):

        print(f"\nTEST {i}")
        print("-" * 60)
        print("Question:", question)

        response = agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        for message in response["messages"]:
            for call in getattr(message, "tool_calls", []):
                print("Tool:", call["name"])
                print("Reason:", call["args"])

            if message.type == "tool":
                print("Result:", message.text)

        print("Answer:", response["messages"][-1].text)


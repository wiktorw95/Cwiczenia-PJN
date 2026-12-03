
def run():
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from pypdf import PdfReader
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    load_dotenv()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3
    )

    pdf_loaded = False

    @tool("load-pdf")
    def load_pdf(filename: str):
        """Load a PDF file and return its extracted text."""

        nonlocal pdf_loaded

        path = Path(__file__).parent / Path(filename).name

        print("\nStage 1 - PDF Reading")
        print("-" * 60)
        print("File:", filename)

        if not path.exists():
            return "PDF file not found."

        reader = PdfReader(path)

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        print("Number of Pages:", len(reader.pages))
        print("Number of read words:", len(text))

        if not text.strip():
            return "No readable text found in the PDF."

        pdf_loaded = True
        print("[OK] File read.")

        return text

    @tool("summarize-text")
    def summarize_text(text: str):
        """Generate a concise summary of the extracted PDF text."""


        print("\nStage 2 - Summary")
        print("-" * 60)

        response = llm.invoke(
            "Summarize this document in Polish. "
            "Present the most important information clearly "
            "in a few bullet points:\n\n" + text
        )

        summary = response.text

        if summary.strip() and pdf_loaded:
            print("[OK] Summary Generated.")

        return summary

    agent = create_agent(
        model=llm,
        tools=[load_pdf, summarize_text],
        system_prompt=(
            "You are a PDF assistant. "
            "First use load-pdf to extract text. "
            "If successful, pass the extracted text to summarize-text. "
            "Return the summary in Polish. "
            "If loading fails, report the error."
        )
    )

    user_request = "Please load and summarize the PDF file: example.pdf"

    print("\nTask:", user_request)

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": user_request}
        ]
    })

    print("\nStage 3 - Answer")
    print("-" * 60)
    print(response["messages"][-1].text)
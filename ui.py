import requests
import gradio as gr

API_URL = "http://localhost:8000/api/chat"


def chat(question: str, history: list) -> str:
    try:
        response = requests.post(API_URL, json={"question": question}, timeout=120)
        response.raise_for_status()
        data = response.json()

        answer = data["answer"]
        sources = data.get("sources", [])

        if sources:
            sources_block = "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)
            return answer + sources_block

        return answer

    except requests.exceptions.ConnectionError:
        return "Cannot connect to the server. Make sure `uvicorn server:app --port 8000` is running."
    except Exception as e:
        return f"Error: {e}"


demo = gr.ChatInterface(
    fn=chat,
    title="10-K Financial Research Assistant",
    description=(
        "Ask questions about **Apple (AAPL)**, **Microsoft (MSFT)**, and **Alphabet (GOOGL)** "
        "based on their 10-K filings and financial data for FY2023–2025. "
        "The assistant routes each question to the financial database, the PDF filings, or both."
    ),
    examples=[
        "What was Apple's total net revenue in fiscal year 2025?",
        "What were the primary risk factors Apple disclosed related to its supply chain in FY2025?",
        "Which company had the fastest revenue growth between their two most recent fiscal years?",
        "How did Apple's Greater China revenue change between FY2024 and FY2025, and why?",
        "What percentage of Microsoft's total revenue came from the United States in FY2025?",
        "Which company has the highest current ratio in their most recent fiscal year?",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch(server_port=7860, show_error=True)
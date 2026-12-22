import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import execute_tool, gemini_schemas

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # use a model name from the current docs if this errors
MAX_STEPS = 6
SYSTEM = (
    "You are a helpful assistant. Use tools when they help; otherwise answer directly. "
    "Before creating a ticket, make sure you have a title and a priority; ask the user if missing."
)

# Built once. Tool schemas come from tools.py.
CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=[types.Tool(function_declarations=gemini_schemas())],
    # Turn off automatic tool running, so OUR loop does it.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def run_agent(user_input: str) -> str:
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
    ]

    for step in range(MAX_STEPS):
        res = client.models.generate_content(
            model=MODEL, contents=contents, config=CONFIG
        )

        # No tool requested: the model is done.
        if not res.function_calls:
            return res.text or ""

        # Keep the model's full turn (the function calls) in the history.
        contents.append(res.candidates[0].content)

        parts: list[types.Part] = []
        for call in res.function_calls:
            args = dict(call.args or {})
            print(f"  [step {step}] tool: {call.name}({args})")
            try:
                raw = execute_tool(call.name, args)  # validates, then runs
                payload = raw if isinstance(raw, dict) else {"result": raw}
            except Exception as exc:
                # Send the error back so the model can fix its mistake.
                payload = {"error": str(exc)}
            parts.append(
                types.Part.from_function_response(name=call.name, response=payload)
            )

        contents.append(types.Content(role="user", parts=parts))

    return "Stopped: reached max steps."


if __name__ == "__main__":
    while True:
        q = input("you> ").strip()
        if q in {"", "exit", "quit"}:
            break
        print("agent>", run_agent(q))

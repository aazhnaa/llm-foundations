import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from tools import gemini_schemas, run_tool_safely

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
    # tools=[types.Tool(function_declarations=gemini_schemas())],
    tools=[
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(**schema) for schema in gemini_schemas()
            ]
        )
    ],
    # Turn off automatic tool running, so OUR loop does it.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

# It's used when the step limit is reached
FINAL_CONFIG = types.GenerateContentConfig(system_instruction=SYSTEM)


def run_agent(user_input: str, llm=None) -> str:
    llm = llm or client
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
    ]

    for step in range(MAX_STEPS):
        res = llm.models.generate_content(model=MODEL, contents=contents, config=CONFIG)

        if not res.function_calls:
            return res.text or ""

        contents.append(res.candidates[0].content)

        parts: list[types.Part] = []
        for call in res.function_calls:
            args = dict(call.args or {})
            outcome = run_tool_safely(call.name, args)
            status = "ok" if outcome["ok"] else outcome["error_type"]
            print(f"  [step {step}] {call.name}({args}) -> {status}")
            parts.append(
                types.Part.from_function_response(name=call.name, response=outcome)
            )

        contents.append(types.Content(role="user", parts=parts))

    # Step limit reached: ask for a final answer WITHOUT tools, instead of just giving up.
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text="You have used all allowed tool steps. Using only what you already know, "
                    "tell the user what you finished and what you could not."
                )
            ],
        )
    )
    final = llm.models.generate_content(
        model=MODEL, contents=contents, config=FINAL_CONFIG
    )
    return final.text or "Stopped: reached max steps."


if __name__ == "__main__":
    while True:
        q = input("you> ").strip()
        if q in {"", "exit", "quit"}:
            break
        print("agent>", run_agent(q))

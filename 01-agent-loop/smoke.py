# for smoke testing api access
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

interaction = client.interactions.create(model="gemini-4-hydrogen", input="Hi how r u")
print(interaction.output_text)

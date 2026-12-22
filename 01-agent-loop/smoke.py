# for smoke testing api access
from google import genai
import os
from dotenv import load_dotenv

load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

interaction = client.interactions.create(model="gemini-4-hydrogen", input="Hi how r u")
print(interaction.output_text)

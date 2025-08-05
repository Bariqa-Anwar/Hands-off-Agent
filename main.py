from agents import Agent, handoff, Runner, OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import load_dotenv, find_dotenv
from openai import AsyncOpenAI
import asyncio
import os

load_dotenv(find_dotenv())
set_tracing_disabled(True)

gemini_api_key=os.getenv("GEMINI_API_KEY")
BASE_URL='https://generativelanguage.googleapis.com/v1beta/openai/'
MODEL="gemini-2.0-flash"

if not gemini_api_key:
    raise ValueError("GEMINI API Key is not set. Please ensure it is defined in your .env file properly.")

external_client = AsyncOpenAI(
    base_url=BASE_URL,
    api_key= gemini_api_key
)

model = OpenAIChatCompletionsModel(
    model = MODEL,
    openai_client = external_client
)

async def main():

    guide_agent = Agent(
        name = "Guide Agent",
        instructions= "You are an efficient guiding agent who will guide the user breifly about the best food available at different tourists points in Pakistan.",
        model= model
    )

    tourist_agent = Agent(
        name="Tourist Agent",
        instructions="You are a smart tourist who will answer breifly about minimum 4 the beautiful tourists points in Pakistan.",
        model= model,
    )

    main_agent = Agent(
        name="Main agent",
        instructions="You determine which agent should handle the user's request based on the nature of the prompt.",
        model = model,
        handoffs=[guide_agent, tourist_agent]
    )

    result = await Runner.run(
        main_agent, 
        "Tell me about beautiful places of Pakistan."
    )
    
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
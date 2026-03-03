import os
import json
import dspy
from crawl4ai import AsyncWebCrawler
import asyncio

# Configure DSPy with OpenAI model
lm = dspy.LM(model="gpt-4o-mini")
dspy.settings.configure(lm=lm)

# Define structured extraction schema
class WebsiteInfo(dspy.Signature):
    content = dspy.InputField(desc="Website content in markdown format")
    title = dspy.OutputField(desc="Title of the website")
    summary = dspy.OutputField(desc="Short summary of the website")
    main_products_or_services = dspy.OutputField(desc="Main products or services offered")

extractor = dspy.Predict(WebsiteInfo)

async def extract_from_url(url):
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url)
        content = result.markdown[:4000]

        structured = extractor(content=content)

        return {
            "title": structured.title,
            "summary": structured.summary,
            "main_products_or_services": structured.main_products_or_services
        }

if __name__ == "__main__":
    try:
        url = input("Enter website URL: ")
        data = asyncio.run(extract_from_url(url))

        print("\nExtracted JSON:\n")
        print(json.dumps(data, indent=4))

        # Save output to file
        with open("output.json", "w") as f:
            json.dump(data, f, indent=4)

        print("\nSaved to output.json")

    except Exception as e:
        print("Error:", e)
import pandas as pd
from langchain_core.tools import tool

# Load dataset once
houses_df = pd.read_csv("data/houses.csv")

@tool
def property_lookup(query: str) -> str:
    """
    Simple property search based on query.
    Searches 'description' and 'location'.
    """
    results = houses_df[
        houses_df.apply(
            lambda row: query.lower() in row['description'].lower() or query.lower() in row['location'].lower(),
            axis=1
        )
    ]
    if results.empty:
        return "No matching properties found."
    
    response = []
    for _, row in results.iterrows():
        response.append(f"{row['title'] if 'title' in row else 'Property'} in {row['location']}: "
                        f"{row['bedrooms']} beds, {row['bathrooms']} baths, ${row['price']} ({row['type']})")
    return "\n".join(response)

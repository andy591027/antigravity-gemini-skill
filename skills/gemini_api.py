import os

try:
    from google import genai
except ImportError:
    genai = None

def call_gemini_api(prompt: str, model_name: str = "gemini-2.5-flash") -> str:
    """
    Calls the Gemini API to generate content based on the provided text prompt.
    This skill can be used whenever you need to ask a Gemini model a question or process text.
    
    Args:
        prompt: The text prompt to send to the Gemini model.
        model_name: The name of the Gemini model to use (default: gemini-2.5-flash).
        
    Returns:
        The generated text response from the model, or an error message if the call fails.
    """
    if genai is None:
        return "Error: the 'google-genai' package is not installed. Please install it with 'pip install google-genai'."
        
    # Attempt to get the API key from environment variables
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "Error: GEMINI_API_KEY environment variable is not set. Please set it before calling this skill."
    
    try:
        # The new SDK automatically picks up GEMINI_API_KEY from the environment
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Error calling Gemini API: {str(e)}"

from huggingface_hub import InferenceClient

HF_TOKEN = "https://huggingface.co/models?pipeline_tag=summarization"

MODELS = {
    "pegasus": "google/pegasus-xsum",
    "bart": "facebook/bart-large-cnn",
}

def get_model(choice: str) -> str:
    choice = (choice or "").lower()
    return MODELS.get(choice, MODELS["pegasus"])   # default pegasus

def get_lengths(style: str):
    style = (style or "").lower()
    if style == "enhanced":
        return 80, 200
    return 50, 150

def summarize(text, model_id, min_len, max_len):
    client = InferenceClient(token=HF_TOKEN)

    result = client.summarization(
        text,
        model=model_id,
        # length controls go inside generate_parameters
        generate_parameters={
            "min_length": min_len,
            "max_length": max_len
        },
    )
    return result["summary_text"]

def main():
    text = input("Enter text to summarize:\n").strip()
    if not text:
        print("Error: text cannot be empty.")
        return

    model_choice = input("Choose model (pegasus/bart, default pegasus): ")
    style_choice = input("Summary style (standard/enhanced, default standard): ")

    model_id = get_model(model_choice)
    min_len, max_len = get_lengths(style_choice)

    try:
        summary = summarize(text, model_id, min_len, max_len)
        print("\n--- Summary ---\n")
        print(summary)
        print("\nModel:", model_id)
        print("Length range:", min_len, "-", max_len, "tokens")
    except Exception as e:
        print("Something went wrong while calling the API:")
        print(e)

if __name__ == "__main__":
    main()
